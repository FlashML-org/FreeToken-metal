"""affine_glu: a resident MoE decode's gate_up gather and gated activation in one kernel.

No FreeToken donor. Each pair's gate and up rows are computed together by affine_slot_qmv.h's
slot_qmv_rows and activated as layers/activation.py's silu_and_mul (or gelu_tanh_and_mul) does,
so act equals the activation of mx.gather_qmm's gate_up rows bit for bit, with one launch instead
of the gather, split and compiled activation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import mlx.core as mx

from ftmetal.kernel._ext import metal_kernel_header, metal_source
from ftmetal.kernel.custom import MetalKernel, metal_kernel
from ftmetal.kernel.moe.affine.affine_gather_qmv_pair_codes import (
    GATHER_QMV_FAST_INPUT_STEP,
    GROUP_SIZES,
    QMV_TILE_ROWS,
    SIMD_WIDTH,
)

# affine_glu_pending's threadgroup shape: two simdgroups of four act rows each.
GLU_SIMDGROUPS = 2
GLU_ROWS_PER_SIMDGROUP = 4
ACTIVATIONS = ("silu", "gelu_tanh")
# The activation each kernel applies to its gate value, as affine_glu_pending's act_mul.
ACT_MUL = {
    "silu": "act_mul<Silu>",
    "gelu_tanh": "act_mul<GeluTanh>",
}


def glu_kernel(activation: str) -> MetalKernel:
    source = metal_source(Path(__file__).with_name("affine_glu.metal")).replace(
        "{{ACT}}", ACT_MUL[activation]
    )
    return metal_kernel(
        name="affine_glu_" + activation,
        input_names=["x", "w", "scales", "biases", "indices"],
        output_names=["act"],
        source=source,
        header=metal_kernel_header(Path(__file__).with_name("affine_glu.h")),
    )


KERNELS = {activation: glu_kernel(activation) for activation in ACTIVATIONS}


def affine_glu(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    indices: mx.array,
    *,
    group_size: int,
    bits: int,
    activation: Literal["silu", "gelu_tanh"] = "silu",
) -> mx.array:
    """activation(gate) * up of x through an affine gate_up bank's rows at the selected experts,
    bit for bit as mx.gather_qmm over indices and the activation.

    x [T, 1 or top_k, 1, H] in float32, float16 or bfloat16; indices int32 [T, top_k]; w [S, 2I,
    H * bits / 32] uint32; scales and biases [S, 2I, H / group_size] in x's dtype. Returns
    [T, top_k, 1, I] in x's dtype.
    """
    tokens, top_k = indices.shape
    num_slots, output_size, words = w.shape
    input_size = x.shape[-1]
    assert activation in KERNELS, activation
    assert x.dtype in (mx.float32, mx.float16, mx.bfloat16), x.dtype
    assert x.ndim == 4 and x.shape[0] == tokens and x.shape[1] in (1, top_k) and x.shape[2] == 1
    assert indices.dtype == mx.int32, indices.dtype
    assert bits in GATHER_QMV_FAST_INPUT_STEP and group_size in GROUP_SIZES, (bits, group_size)
    assert output_size % 2 == 0, output_size
    intermediate_size = output_size // 2
    assert intermediate_size % GLU_ROWS_PER_SIMDGROUP == 0, intermediate_size
    assert input_size % group_size == 0 and words * 32 == input_size * bits, (w.shape, x.shape)
    assert w.dtype == mx.uint32, w.dtype
    group_shape = (num_slots, output_size, input_size // group_size)
    assert scales.shape == biases.shape == group_shape, (scales.shape, biases.shape)
    assert scales.dtype == biases.dtype == x.dtype, (scales.dtype, biases.dtype)
    is_fast = (
        output_size % QMV_TILE_ROWS == 0 and input_size % GATHER_QMV_FAST_INPUT_STEP[bits] == 0
    )
    rows_per_threadgroup = GLU_SIMDGROUPS * GLU_ROWS_PER_SIMDGROUP
    (act,) = KERNELS[activation](
        inputs=[x, w, scales, biases, indices],
        template=[
            ("T", x.dtype),
            ("GROUP_SIZE", group_size),
            ("BITS", bits),
            ("K", input_size),
            ("I", intermediate_size),
            ("PAIRS_PER_INPUT", top_k // x.shape[1]),
            ("FAST", is_fast),
            ("GLU_SIMDGROUPS", GLU_SIMDGROUPS),
            ("GLU_ROWS_PER_SIMDGROUP", GLU_ROWS_PER_SIMDGROUP),
        ],
        grid=(
            SIMD_WIDTH,
            -(-intermediate_size // rows_per_threadgroup) * GLU_SIMDGROUPS,
            tokens * top_k,
        ),
        threadgroup=(SIMD_WIDTH, GLU_SIMDGROUPS, 1),
        output_shapes=[(tokens, top_k, 1, intermediate_size)],
        output_dtypes=[x.dtype],
    )
    return act


__all__ = ["ACTIVATIONS", "GLU_ROWS_PER_SIMDGROUP", "GLU_SIMDGROUPS", "affine_glu"]
