"""Exact greedy LM head through a quantized recall pass and exact verification.

For greedy decoding the argmax of x @ W.T only needs the logits of a few candidates: a
quantized shadow of W proposes the top-K candidates with a fast GEMV (qmv_rows), then the
same head (BF16 GEMV for an unquantized table, or the quantized GEMV over just the K candidate
rows for an affine table) scores those rows bit-equal to the full head's logits, and the
verified argmax is returned as a full logits row with -inf everywhere else, so the greedy
sampler picks it unchanged. Non-greedy sampling needs the true full logits and must use the
unmodified head (FTMETAL_FAST_LM_HEAD=0 or a non-greedy request, which the engine runs eagerly
with the full head).
"""

from __future__ import annotations

import mlx.core as mx

from ftmetal.kernel.gemm.affine.affine_qmv_rows import (
    QMV_FAST_OUTPUT_TILE,
    qmv_rows,
    supports_qmv_rows,
)

DEFAULT_GROUP_SIZE = 64
DEFAULT_BITS = 4
DEFAULT_CANDIDATES = 32


def quantize_shadow(
    weight: mx.array, *, group_size: int = DEFAULT_GROUP_SIZE, bits: int = DEFAULT_BITS
) -> tuple[mx.array, mx.array, mx.array]:
    """Affine quantize a [V, H] table to a shadow for recall (never used for exact values)."""
    w_q, scales, biases = mx.quantize(weight, group_size=group_size, bits=bits, mode="affine")
    mx.eval(w_q, scales, biases)
    return w_q, scales, biases


def quantize_affine_shadow(
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    base_bits: int,
    base_group_size: int,
    bits: int,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> tuple[mx.array, mx.array, mx.array]:
    """Build a recall shadow from an already affine-quantized [V, H] table: dequantize the
    rows and quantize them at the shadow width. The base table stays untouched for exact
    verification."""

    def deq() -> mx.array:
        return mx.dequantize(
            weight,
            scales,
            biases,
            group_size=base_group_size,
            bits=base_bits,
            mode="affine",
        )

    w_q, s_q, b_q = mx.quantize(deq(), group_size=group_size, bits=bits, mode="affine")
    mx.eval(w_q, s_q, b_q)
    return w_q, s_q, b_q


def _verified_argmax_logits(x: mx.array, exact: mx.array, ids: mx.array, vocab: int) -> mx.array:
    """exact: [1, k] candidate logits in ascending ids; returns [1, vocab] with -inf except
    the argmax, keeping ties on the lowest vocab id like the full head."""
    best_pos = mx.argmax(exact, axis=-1)  # [1]
    best_ids = mx.take_along_axis(ids, best_pos[:, None], axis=-1)  # [1, 1]
    best_val = mx.take_along_axis(exact, best_pos[:, None], axis=-1)  # [1, 1]
    out = mx.full((1, vocab), -mx.inf, dtype=x.dtype)
    return mx.put_along_axis(out, best_ids, best_val, axis=-1)


def _recall_ids(
    x: mx.array,
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int,
    bits: int,
    candidates: int,
) -> mx.array:
    assert supports_qmv_rows(x, w_q, scales, group_size, bits), (x.shape, w_q.shape, bits)
    vocab = w_q.shape[0]
    k = min(candidates, vocab)
    assert k % QMV_FAST_OUTPUT_TILE == 0 and k >= QMV_FAST_OUTPUT_TILE, k
    recall = qmv_rows(x, w_q, scales, biases, group_size=group_size, bits=bits)
    ids = mx.argpartition(-recall.astype(mx.float32), kth=k - 1, axis=-1)[:, :k]  # [1, k]
    # Ascending vocab ids make argmax tie-breaking (lowest index) match the full head.
    return mx.sort(ids.astype(mx.int32), axis=-1)


def exact_top1_logits(
    x: mx.array,
    weight: mx.array,
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    bits: int = DEFAULT_BITS,
    candidates: int = DEFAULT_CANDIDATES,
) -> mx.array:
    """x [1, H] -> [1, V] logits that are -inf except the verified BF16 argmax (bf16 value).

    Requires supports_qmv_rows(x, w_q, scales, group_size, bits). The top-K candidates come
    from the quantized shadow; each candidate logit is then computed by the same BF16 GEMV
    as the full head and the argmax is taken over ascending vocab ids, so the returned
    argmax is the full head's whenever the candidate set contains it.
    """
    vocab, hidden = weight.shape
    assert x.ndim == 2 and x.shape == (1, hidden), (x.shape, weight.shape)
    ids = _recall_ids(
        x, w_q, scales, biases, group_size=group_size, bits=bits, candidates=candidates
    )
    # The candidate rows through the same BF16 GEMV as the full head: bit-equal entries.
    exact = (x[:, None, :] @ weight[ids].swapaxes(-1, -2))[:, 0, :]  # [1, k] bf16
    return _verified_argmax_logits(x, exact, ids, vocab)


def exact_top1_logits_affine(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    base_group_size: int,
    base_bits: int,
    shadow_weight: mx.array,
    shadow_scales: mx.array,
    shadow_biases: mx.array,
    shadow_group_size: int = DEFAULT_GROUP_SIZE,
    shadow_bits: int = DEFAULT_BITS,
    candidates: int = DEFAULT_CANDIDATES,
) -> mx.array:
    """Exact greedy head for an affine-quantized tied table: recall through the shadow, then
    score the top-K candidate rows through the base affine GEMV (qmv_rows over the gathered
    packed rows, bit-equal to those rows of the full head)."""
    vocab = weight.shape[0]
    hidden = x.shape[-1]
    assert x.ndim == 2 and x.shape == (1, hidden), (x.shape, weight.shape)
    ids = _recall_ids(
        x,
        shadow_weight,
        shadow_scales,
        shadow_biases,
        group_size=shadow_group_size,
        bits=shadow_bits,
        candidates=candidates,
    )
    flat = ids.reshape(-1)
    rows_w = weight[flat]
    rows_s = scales[flat]
    rows_b = biases[flat]
    exact = qmv_rows(
        x, rows_w, rows_s, rows_b, group_size=base_group_size, bits=base_bits
    )  # [1, k] in x's dtype
    return _verified_argmax_logits(x, exact, ids, vocab)


__all__ = [
    "DEFAULT_BITS",
    "DEFAULT_CANDIDATES",
    "DEFAULT_GROUP_SIZE",
    "exact_top1_logits",
    "exact_top1_logits_affine",
    "quantize_affine_shadow",
    "quantize_shadow",
]
