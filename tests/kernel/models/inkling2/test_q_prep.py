"""q_prep against the op chain it fuses.

Inkling 2's shapes (24 heads of 128, relative states of 16, the fused projection row of
queries | relative states | gates | sinks) on a window layer and, with the log scaling of long
positions, on a global one; a small layout with a relative state wider than a simdgroup.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from ftmetal.kernel.models.inkling2.q_prep import q_prep

BF16 = mx.bfloat16
F32 = mx.float32
Q_CLIP = 22.627416997969522
REL_CLIP = 8.0
LOG_SCALING = (8192.0, 0.1)

# (tokens, heads, head_dim, d_rel, dtype, log scaling)
CASES = [
    (1, 24, 128, 16, BF16, None),
    (5, 24, 128, 16, BF16, LOG_SCALING),
    (3, 4, 64, 40, F32, LOG_SCALING),
    (7, 2, 32, 8, F32, None),
]


def l2_clip(x: mx.array, threshold: float) -> mx.array:
    norm = mx.sqrt(mx.sum(mx.square(x), axis=-1, keepdims=True))
    return x * mx.minimum(threshold / (norm + 1e-6), 1.0)


@pytest.mark.parametrize(("tokens", "heads", "head_dim", "d_rel", "dtype", "log_scaling"), CASES)
def test_q_prep(
    tokens: int,
    heads: int,
    head_dim: int,
    d_rel: int,
    dtype: mx.Dtype,
    log_scaling: tuple[float, float] | None,
) -> None:
    mx.random.seed(tokens + heads * head_dim + d_rel)
    q_dim = heads * head_dim
    rel_off, gate_off, sink_off = q_dim, q_dim + heads * d_rel, 2 * q_dim + heads * d_rel
    # Rows about as long as the clips, so each clip takes some heads only.
    scale = mx.concatenate(
        [
            mx.full((q_dim,), 1.1 * Q_CLIP / head_dim**0.5),
            mx.full((heads * d_rel,), 1.1 * REL_CLIP / d_rel**0.5),
            mx.full((q_dim + heads,), 2.0),
        ]
    )
    qs = (scale * mx.random.normal((tokens, sink_off + heads))).astype(dtype)
    q_scale = (1 + 0.2 * mx.random.normal((heads, head_dim))).astype(dtype)
    rel_scale = (1 + 0.2 * mx.random.normal((heads, d_rel))).astype(dtype)
    # Positions on both sides of the log scaling's floor.
    positions = mx.array([(7 + 9000 * i) % 60000 for i in range(tokens)], dtype=mx.int32)
    q, rel, sinks = q_prep(
        qs,
        q_scale,
        rel_scale,
        positions,
        rel_off=rel_off,
        sink_off=sink_off,
        q_clip=Q_CLIP,
        rel_clip=REL_CLIP,
        log_scaling=log_scaling,
    )
    wide = qs.astype(F32)
    tau = mx.ones((tokens, 1, 1))
    if log_scaling is not None:
        floor, alpha = log_scaling
        count = (positions + 1).astype(F32)
        tau = (1.0 + alpha * mx.log(mx.maximum(count / floor, 1.0)))[:, None, None]
        assert (tau > 1).any().item() and (tau == 1).any().item() or tokens == 1
    q_rows = wide[:, :q_dim].reshape(tokens, heads, head_dim) * q_scale.astype(F32)
    rel_rows = wide[:, rel_off:gate_off].reshape(tokens, heads, d_rel) * rel_scale.astype(F32)
    expected_q = l2_clip(q_rows, Q_CLIP) * tau
    expected_rel = l2_clip(rel_rows, REL_CLIP) * tau
    tolerance = 1e-2 if dtype == BF16 else 2e-5
    assert q.dtype == dtype and rel.dtype == F32 and sinks.dtype == dtype
    assert mx.abs(q.astype(F32) - expected_q).max().item() <= tolerance * Q_CLIP
    assert mx.abs(rel - expected_rel).max().item() <= tolerance * REL_CLIP
    assert mx.array_equal(sinks, qs[:, sink_off:])
