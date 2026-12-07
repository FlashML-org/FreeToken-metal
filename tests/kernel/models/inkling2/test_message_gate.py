"""gate_inputs and gate_combine against the op chains they fuse.

Inkling 2's shapes (hidden 2304; three gates on the attention inputs, one on the MLP's), with
one row set of x for every gate (a window layer's single mix) and one per gate, one norm weight
for every gate and one per gate, and rows that fill no whole simdgroup.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from ftmetal.kernel.models.inkling2.message_gate import gate_combine, gate_inputs

EPS = 1e-6
BF16 = mx.bfloat16
F32 = mx.float32

# (gates, x row sets, tokens, hidden)
CASES = [
    (3, 3, 1, 2304),  # a decode token on a global layer
    (3, 1, 5, 2304),  # a window layer: one mix for the three gates
    (1, 1, 4, 2304),  # the MLP gate
    (3, 3, 7, 128),
    (2, 1, 3, 36),
]


def rows(gates: int, x_sets: int, tokens: int, hidden: int) -> tuple[mx.array, mx.array]:
    mx.random.seed(gates * 100 + tokens * 10 + hidden)
    x = 3 * mx.random.normal((x_sets, tokens, hidden))
    m = 0.5 * mx.random.normal((gates, tokens, hidden))
    return x, m


@pytest.mark.parametrize(("gates", "x_sets", "tokens", "hidden"), CASES)
def test_gate_inputs(gates: int, x_sets: int, tokens: int, hidden: int) -> None:
    x, m = rows(gates, x_sets, tokens, hidden)
    got = gate_inputs(x, m, EPS)
    x_all = mx.broadcast_to(x, m.shape)
    expected = mx.concatenate(
        [mx.fast.rms_norm(x_all, None, EPS), mx.fast.rms_norm(m, None, EPS)], axis=-1
    )
    assert got.shape == expected.shape and got.dtype == F32
    assert mx.abs(got - expected).max().item() <= 1e-5
    rounded = gate_inputs(x, m, EPS, out_dtype=BF16)
    assert rounded.dtype == BF16
    assert mx.abs(rounded.astype(F32) - expected).max().item() <= 2e-2


@pytest.mark.parametrize(("gates", "x_sets", "tokens", "hidden"), CASES)
@pytest.mark.parametrize("norm_sets", [None, "one", "each"])
def test_gate_combine(
    gates: int, x_sets: int, tokens: int, hidden: int, norm_sets: str | None
) -> None:
    x, m = rows(gates, x_sets, tokens, hidden)
    # Arguments across tanh's bend and into its tails.
    forget_gain = 1.5 * mx.random.normal((gates, tokens, 2 * hidden))
    norm_weight = None
    if norm_sets is not None:
        sets = 1 if norm_sets == "one" else gates
        norm_weight = (1 + 0.2 * mx.random.normal((sets, hidden))).astype(BF16)
    out_dtype = F32 if norm_weight is None else BF16
    got = gate_combine(
        forget_gain, x, m, norm_weight=norm_weight, norm_eps=EPS, out_dtype=out_dtype
    )
    forget, gain = mx.tanh(forget_gain[..., :hidden]), mx.tanh(forget_gain[..., hidden:])
    expected = (1.0 - forget) * x + gain * m
    if norm_weight is not None:
        expected = mx.fast.rms_norm(expected, None, EPS) * norm_weight.astype(F32)[:, None, :]
    assert got.shape == expected.shape and got.dtype == out_dtype
    tolerance = 2e-5 if out_dtype == F32 else 1e-2
    error = mx.abs(got.astype(F32) - expected).max().item()
    assert error <= tolerance * mx.abs(expected).max().item()
