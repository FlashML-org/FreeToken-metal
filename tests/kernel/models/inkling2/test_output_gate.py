"""output_gate against attended * sigmoid(gate), the gate read at its offset of the fused
projection row (queries | relative states | gates | sinks), at Inkling 2's shapes and a small
layout."""

from __future__ import annotations

import mlx.core as mx
import pytest

from ftmetal.kernel.models.inkling2.output_gate import output_gate

BF16 = mx.bfloat16
F32 = mx.float32

# (tokens, heads, head_dim, d_rel, dtype)
CASES = [
    (1, 24, 128, 16, BF16),
    (5, 24, 128, 16, BF16),
    (3, 4, 64, 40, F32),
    (7, 2, 32, 8, F32),
]


@pytest.mark.parametrize(("tokens", "heads", "head_dim", "d_rel", "dtype"), CASES)
def test_output_gate(tokens: int, heads: int, head_dim: int, d_rel: int, dtype: mx.Dtype) -> None:
    mx.random.seed(tokens + heads * head_dim + d_rel)
    q_dim = heads * head_dim
    gate_off, sink_off = q_dim + heads * d_rel, 2 * q_dim + heads * d_rel
    qs = (2.0 * mx.random.normal((tokens, sink_off + heads))).astype(dtype)
    attended = mx.random.normal((tokens, heads, head_dim)).astype(dtype)
    gated = output_gate(attended, qs, gate_off)
    gates = mx.sigmoid(qs.astype(F32)[:, gate_off:sink_off])
    expected = attended.astype(F32).reshape(tokens, q_dim) * gates
    tolerance = 1e-2 if dtype == BF16 else 2e-5
    assert gated.shape == (tokens, q_dim) and gated.dtype == dtype
    assert mx.abs(gated.astype(F32) - expected).max().item() <= tolerance * 4
