"""The query side of Inkling 2's attention before the paged kernels: the fused projection of
the query input becomes the clipped queries, the relative states and the sinks.

    q = l2clip(qs[q] * q_scale, q_clip) * tau;  rel = l2clip(qs[rel] * rel_scale, rel_clip) * tau
    tau = 1 + alpha * log(max((position + 1) / floor, 1))        (global layers; else 1)

Port of FreeToken kernel/triton/inkling2.py (q_prep) on mx.fast.metal_kernel; fp32
throughout, rounded once at the store. Divergence: the relative state stays in fp32, as the
bias product takes it.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from ftmetal.kernel._ext import metal_source
from ftmetal.kernel.custom import metal_kernel

SIMD_WIDTH = 32

KERNEL = metal_kernel(
    name="q_prep",
    input_names=[
        "qs",
        "q_scale",
        "rel_scale",
        "positions",
        "q_clip",
        "rel_clip",
        "tau_floor",
        "tau_alpha",
    ],
    output_names=["q", "rel", "sinks"],
    source=metal_source(Path(__file__).with_name("q_prep.metal")),
)


def q_prep(
    qs: mx.array,
    q_scale: mx.array,
    rel_scale: mx.array,
    positions: mx.array,
    *,
    rel_off: int,
    sink_off: int,
    q_clip: float,
    rel_clip: float,
    log_scaling: tuple[float, float] | None,
) -> tuple[mx.array, mx.array, mx.array]:
    """(q [T, Hq, D] in qs' dtype, rel [T, Hq, DR] fp32, sinks [T, Hq] in qs' dtype) from qs
    [T, width], the fused projection of the query input: its first Hq * D columns the queries,
    Hq * DR at rel_off the relative states, Hq at sink_off the sink logits. q_scale [Hq, D]
    and rel_scale [Hq, DR] scale them before the L2 clips; log_scaling (floor, alpha) then
    scales both by tau of positions int32 [T]."""
    num_tokens, width = qs.shape
    num_heads, head_dim = q_scale.shape
    d_rel = rel_scale.shape[1]
    assert head_dim % SIMD_WIDTH == 0 and rel_scale.shape[0] == num_heads
    assert positions.shape == (num_tokens,) and positions.dtype == mx.int32
    assert num_heads * head_dim <= rel_off and rel_off + num_heads * d_rel <= width
    assert 0 <= sink_off and sink_off + num_heads <= width
    tau_floor, tau_alpha = log_scaling or (1.0, 0.0)
    q, rel, sinks = KERNEL(
        inputs=[qs, q_scale, rel_scale, positions, q_clip, rel_clip, tau_floor, tau_alpha],
        template=[
            ("T", qs.dtype),
            ("HQ", num_heads),
            ("D", head_dim),
            ("DR", d_rel),
            ("WIDTH", width),
            ("REL_OFF", rel_off),
            ("SINK_OFF", sink_off),
            ("LOG_SCALING", log_scaling is not None),
        ],
        grid=(SIMD_WIDTH * num_heads, num_tokens, 1),
        threadgroup=(SIMD_WIDTH, 1, 1),
        output_shapes=[
            (num_tokens, num_heads, head_dim),
            (num_tokens, num_heads, d_rel),
            (num_tokens, num_heads),
        ],
        output_dtypes=[qs.dtype, mx.float32, qs.dtype],
    )
    return q, rel, sinks


__all__ = ["q_prep"]
