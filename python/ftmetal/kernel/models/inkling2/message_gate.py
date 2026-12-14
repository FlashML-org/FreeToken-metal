"""The message gate's two ends: gate_inputs builds what its low-rank projection reads,
gate_combine applies what that projection returns.

    z = down([rmsnorm(x), rmsnorm(m)]);  y = (1 - tanh(F z)) * x + tanh(G z) * m

Port of FreeToken kernel/triton/inkling2.py (gate_inputs, gate_combine) on
mx.fast.metal_kernel; fp32 throughout, rounded once at the store. Divergences: gate_inputs
stores in the dtype asked for (FreeToken: bf16); x and the norm weight may hold one row set all
the gates read, where FreeToken expands a view.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from ftmetal.kernel._ext import KERNEL_DIR, metal_kernel_header, metal_source
from ftmetal.kernel.custom import metal_kernel
from ftmetal.kernel.norm.offset_rms_norm import SIMD_WIDTH, norm_threadgroup

INPUTS_KERNEL = metal_kernel(
    name="message_gate_inputs",
    input_names=["x", "m", "eps"],
    output_names=["out"],
    source=metal_source(Path(__file__).with_name("message_gate_inputs.metal")),
    header=metal_kernel_header(Path(__file__).with_name("row_sums.h")),
)

COMBINE_KERNEL = metal_kernel(
    name="message_gate_combine",
    input_names=["forget_gain", "x", "m", "norm_weight", "norm_eps"],
    output_names=["out"],
    source=metal_source(Path(__file__).with_name("message_gate_combine.metal")),
    header=metal_kernel_header(KERNEL_DIR / "common" / "norm.h"),
)


def gate_inputs(x: mx.array, m: mx.array, eps: float, out_dtype: mx.Dtype = mx.float32) -> mx.array:
    """[G, T, 2H] [rmsnorm(x), rmsnorm(m)] (no weights) of m [G, T, H] and x [G, T, H] or
    [1, T, H], one row set for every gate."""
    num_gates, num_tokens, hidden = m.shape
    assert x.shape in ((num_gates, num_tokens, hidden), (1, num_tokens, hidden)), x.shape
    threads = norm_threadgroup(hidden)
    (out,) = INPUTS_KERNEL(
        inputs=[x, m, eps],
        template=[("OutT", out_dtype), ("H", hidden), ("SIMDGROUPS", threads // SIMD_WIDTH)],
        grid=(num_gates * num_tokens * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(num_gates, num_tokens, 2 * hidden)],
        output_dtypes=[out_dtype],
    )
    return out


def gate_combine(
    forget_gain: mx.array,
    x: mx.array,
    m: mx.array,
    *,
    norm_weight: mx.array | None = None,
    norm_eps: float = 1e-6,
    out_dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """(1 - tanh(F z)) * x + tanh(G z) * m per gate, [G, T, H] in out_dtype: forget_gain
    [G, T, 2H] holds [F z, G z], m is [G, T, H] and x that or [1, T, H]. With norm_weight
    [G, H] or [1, H] the result goes through a weighted RMS norm (norm_eps)."""
    num_gates, num_tokens, hidden = m.shape
    assert forget_gain.shape == (num_gates, num_tokens, 2 * hidden), forget_gain.shape
    assert x.shape in ((num_gates, num_tokens, hidden), (1, num_tokens, hidden)), x.shape
    assert norm_weight is None or norm_weight.shape in ((num_gates, hidden), (1, hidden))
    threads = norm_threadgroup(hidden)
    (out,) = COMBINE_KERNEL(
        inputs=[forget_gain, x, m, m if norm_weight is None else norm_weight, norm_eps],
        template=[("OutT", out_dtype), ("H", hidden), ("NORM", norm_weight is not None)],
        grid=(num_gates * num_tokens * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(num_gates, num_tokens, hidden)],
        output_dtypes=[out_dtype],
    )
    return out


__all__ = ["gate_combine", "gate_inputs"]
