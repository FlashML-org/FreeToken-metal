"""Fused MoE router: softmax over the experts or each logit's sigmoid, top-k selection and
renormalization.

One simdgroup per token row on mx.fast.metal_kernel; replaces the softmax or sigmoid,
argpartition, take_along_axis, sum and divide dispatches of the ops path (kernel/ref.py). The
selection runs on per-lane registers: no
threadgroup memory or barrier on its serial path. A selection bias ranks the picks without
entering their weights (Inkling 2's router): the bias variant of the body, compiled apart, so
the plain one takes the logits alone.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from ftmetal.kernel._ext import metal_source
from ftmetal.kernel.custom import TemplateValue, metal_kernel

SIMD_WIDTH = 32

SOURCE = metal_source(Path(__file__).with_name("moe_topk.metal"))

KERNEL = metal_kernel(
    name="moe_topk",
    input_names=["gates"],
    output_names=["ids", "scores"],
    source=SOURCE,
    header="#define SELECTION_BIAS 0\n",
)

BIAS_KERNEL = metal_kernel(
    name="moe_topk_bias",
    input_names=["gates", "bias", "norm_eps", "scale"],
    output_names=["ids", "scores"],
    source=SOURCE,
    header="#define SELECTION_BIAS 1\n",
)


def moe_topk(
    gates: mx.array,
    top_k: int,
    norm_topk_prob: bool,
    sigmoid: bool = False,
    selection_bias: mx.array | None = None,
    norm_eps: float = 0.0,
    weight_scale: float = 1.0,
    weight_dtype: mx.Dtype | None = None,
) -> tuple[mx.array, mx.array]:
    """gates [T, E] logits -> (expert ids int32 [T, top_k], weights [T, top_k] in gates' dtype);
    scored by each logit's fp32 sigmoid, else the row's fp32 softmax. selection_bias [E] takes
    the kernel's bias variant, the only one norm_eps, weight_scale and weight_dtype belong to:
    the bias is added to the scores the picks rank by, not to their weights, and a renormalized
    weight is score / (sum of the picked + norm_eps) * weight_scale, in weight_dtype."""
    num_rows, num_experts = gates.shape
    assert 1 <= top_k <= num_experts, (top_k, num_experts)
    template: list[tuple[str, TemplateValue]] = [
        ("InT", gates.dtype),
        ("E", num_experts),
        ("K", top_k),
        ("NORM", norm_topk_prob),
        ("SIGMOID", sigmoid),
    ]
    if selection_bias is None:
        assert (norm_eps, weight_scale, weight_dtype) == (0.0, 1.0, None), "the bias kernel's"
        ids, scores = KERNEL(
            inputs=[gates],
            template=template,
            grid=(SIMD_WIDTH * num_rows, 1, 1),
            threadgroup=(SIMD_WIDTH, 1, 1),
            output_shapes=[(num_rows, top_k), (num_rows, top_k)],
            output_dtypes=[mx.int32, gates.dtype],
        )
    else:
        assert selection_bias.shape == (num_experts,)
        out_dtype = gates.dtype if weight_dtype is None else weight_dtype
        ids, scores = BIAS_KERNEL(
            inputs=[gates, selection_bias, norm_eps, weight_scale],
            template=[*template, ("OutT", out_dtype)],
            grid=(SIMD_WIDTH * num_rows, 1, 1),
            threadgroup=(SIMD_WIDTH, 1, 1),
            output_shapes=[(num_rows, top_k), (num_rows, top_k)],
            output_dtypes=[mx.int32, out_dtype],
        )
    return ids, scores


__all__ = ["moe_topk"]
