"""Fused bf16 routed-expert decode for one token, top-k pairs.

moe_bf16_glu: gate_up projection of the k routed experts' rows and silu(gate)*up in one launch,
writing [K, I]. moe_bf16_down: down projection of each pair and the routing-weighted sum over k
in fp32, writing [1, H]. Replaces the unsorted gather_mm path's two gather matmuls (each of which
also launches index preparation kernels) and its activation and weighted-sum ops.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from ftmetal.kernel._ext import metal_source
from ftmetal.kernel.custom import metal_kernel

GLU_KERNEL = metal_kernel(
    name="moe_bf16_glu",
    input_names=["x", "weight", "ids"],
    output_names=["act"],
    source=metal_source(Path(__file__).with_name("moe_bf16_glu.metal")),
)

DOWN_KERNEL = metal_kernel(
    name="moe_bf16_down",
    input_names=["act", "weight", "ids", "weights"],
    output_names=["out"],
    source=metal_source(Path(__file__).with_name("moe_bf16_down.metal")),
)


def moe_bf16_decode(
    x: mx.array,
    gate_up_weight: mx.array,
    down_weight: mx.array,
    topk_weights: mx.array,
    topk_ids: mx.array,
    intermediate: int,
) -> mx.array:
    """One-token routed experts over resident bf16 banks: x [1, H], gate_up_weight [E, 2I, H],
    down_weight [E, H, I], topk_weights / topk_ids [1, K]; returns [1, H]."""
    num_experts, two_intermediate, hidden = gate_up_weight.shape
    assert two_intermediate == 2 * intermediate, "gate_up bank is [E, 2I, H]"
    assert down_weight.shape == (num_experts, hidden, intermediate), "down bank is [E, H, I]"
    top_k = topk_ids.shape[1]
    t = x.dtype
    (act,) = GLU_KERNEL(
        inputs=[x, gate_up_weight, topk_ids],
        template=[("T", t), ("H", hidden), ("I", intermediate)],
        grid=(32 * top_k * intermediate, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(top_k, intermediate)],
        output_dtypes=[t],
    )
    (out,) = DOWN_KERNEL(
        inputs=[act, down_weight, topk_ids, topk_weights],
        template=[("T", t), ("H", hidden), ("I", intermediate), ("K", top_k)],
        grid=(32 * hidden, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, hidden)],
        output_dtypes=[t],
    )
    return out


__all__ = ["moe_bf16_decode"]
