"""A few rows through an unquantized linear layer, summed and returned in fp32 whatever the
inputs' dtype.

    y[t, o] = sum_i x[t, i] * weight[o, i]

Port of FreeToken kernel/triton/bf16_linear.py (bf16_linear with an fp32 output) on
mx.fast.metal_kernel. Divergence: one simdgroup per output value, for a decode step's rows;
many rows go through MLX's fp32 matmul (layers/quantization/linear.py picks).
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from ftmetal.kernel._ext import metal_source
from ftmetal.kernel.custom import metal_kernel

SIMD_WIDTH = 32

KERNEL = metal_kernel(
    name="bf16_linear",
    input_names=["x", "weight"],
    output_names=["y"],
    source=metal_source(Path(__file__).with_name("bf16_linear.metal")),
)


def bf16_linear(x: mx.array, weight: mx.array) -> mx.array:
    """x [T, I] and weight [O, I] in one dtype: x @ weight.T [T, O] in fp32."""
    num_tokens, input_size = x.shape
    output_size = weight.shape[0]
    assert weight.shape == (output_size, input_size) and weight.dtype == x.dtype
    (y,) = KERNEL(
        inputs=[x, weight],
        template=[("T", x.dtype), ("I", input_size), ("O", output_size)],
        grid=(SIMD_WIDTH * num_tokens * output_size, 1, 1),
        threadgroup=(SIMD_WIDTH, 1, 1),
        output_shapes=[(num_tokens, output_size)],
        output_dtypes=[mx.float32],
    )
    return y


__all__ = ["bf16_linear"]
