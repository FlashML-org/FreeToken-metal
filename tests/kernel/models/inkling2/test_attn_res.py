"""attn_res against the op chain it fuses: RMS-normalized sources, scored against each query,
mixed under the softmax, with and without the weighted RMS norm of the result.

Inkling 2's shapes (hidden 2304; one query on a window layer, three on a global one, four
message queries; up to four blocks), a row narrower than a simdgroup's reads and one that fills
no whole simdgroup, bf16 and fp32 sources, and the partial row given as two addends.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import pytest

from ftmetal.kernel.models.inkling2.attn_res import MAX_BLOCKS, attn_res

EPS = 1e-6
BF16 = mx.bfloat16
F32 = mx.float32
TOLERANCE = {F32: 2e-5, BF16: 1e-2}


@dataclass(frozen=True)
class Case:
    tokens: int
    hidden: int
    blocks: int
    queries: int
    dtype: mx.Dtype = BF16
    out_dtype: mx.Dtype = F32
    is_normed: bool = False
    has_partial2: bool = False


CASES = [
    Case(1, 2304, 0, 1, out_dtype=BF16, is_normed=True),  # the first layers: the state alone
    Case(1, 2304, 4, 3, out_dtype=BF16, is_normed=True),  # a decode token on a global layer
    Case(5, 2304, 2, 1),  # a later pass: mixed in fp32 for the gate
    Case(3, 2304, 1, 4, dtype=F32),  # the four messages of a loop layer
    Case(7, 2304, 3, 1, out_dtype=BF16, is_normed=True, has_partial2=True),  # the MLP input
    Case(4, 128, 4, 3, dtype=F32, is_normed=True, has_partial2=True),
    Case(9, 36, MAX_BLOCKS, 3),  # nine reading threads
    Case(2, 200, 5, 4, dtype=F32, out_dtype=BF16),
]


def attn_res_ref(
    sources: list[mx.array], queries: mx.array, norm_weight: mx.array | None
) -> mx.array:
    """The op chain: fp32 [NQ, T, H]."""
    keys = mx.fast.rms_norm(mx.stack(sources, axis=-2).astype(F32), None, EPS)
    hidden = keys.shape[-1]
    scores = (keys @ queries.astype(F32).T) * hidden**-0.5
    mixed = (mx.softmax(scores, axis=-2).swapaxes(-1, -2) @ keys).swapaxes(0, 1)
    if norm_weight is not None:
        mixed = mx.fast.rms_norm(mixed, None, EPS) * norm_weight.astype(F32)[:, None, :]
    return mixed


@pytest.mark.parametrize("case", CASES, ids=str)
def test_attn_res(case: Case) -> None:
    mx.random.seed(case.tokens * 31 + case.hidden + case.blocks)
    shape = (case.tokens, case.hidden)
    # Sources of unequal scale: the norm, not the scale, decides a source's weight.
    blocks = [((i + 0.5) * mx.random.normal(shape)).astype(case.dtype) for i in range(case.blocks)]
    partial = mx.random.normal(shape).astype(case.dtype)
    partial2 = (3 * mx.random.normal(shape)).astype(case.dtype) if case.has_partial2 else None
    # Queries as long as a normalized source, so the softmax is neither flat nor one-hot.
    queries = 2 * mx.random.normal((case.queries, case.hidden))
    norm_weight = None
    if case.is_normed:
        norm_weight = (1 + 0.2 * mx.random.normal(queries.shape)).astype(case.dtype)
    got = attn_res(
        blocks,
        partial,
        queries,
        partial2=partial2,
        eps=EPS,
        norm_weight=norm_weight,
        norm_eps=EPS,
        out_dtype=case.out_dtype,
    )
    tail = partial.astype(F32)
    if partial2 is not None:
        tail = tail + partial2.astype(F32)
    expected = attn_res_ref([*blocks, tail], queries, norm_weight)
    assert got.shape == expected.shape and got.dtype == case.out_dtype
    error = mx.abs(got.astype(F32) - expected).max().item()
    scale = mx.abs(expected).max().item()
    assert error <= TOLERANCE[case.out_dtype] * scale, (error, scale)
