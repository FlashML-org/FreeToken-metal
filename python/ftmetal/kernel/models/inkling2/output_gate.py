"""Inkling 2's attention output gate: what the paged kernels return, times the sigmoid of its
gate columns of the query input's fused projection.

    gated = attended * sigmoid(qs[gate])

Port of FreeToken kernel/triton/inkling2.py (_gate_bf16 of its attention kernels) on
mx.fast.metal_kernel. Divergence: a launch of its own after the shared paged kernels, which do
not know the gate.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from ftmetal.kernel._ext import KERNEL_DIR, metal_kernel_header, metal_source
from ftmetal.kernel.custom import metal_kernel

THREADGROUP = 256

KERNEL = metal_kernel(
    name="output_gate",
    input_names=["attended", "qs"],
    output_names=["out"],
    source=metal_source(Path(__file__).with_name("output_gate.metal")),
    header=metal_kernel_header(KERNEL_DIR / "common" / "norm.h"),
)


def output_gate(attended: mx.array, qs: mx.array, gate_off: int) -> mx.array:
    """attended [T, Hq, D] times the sigmoid of its gate, the Hq * D columns at gate_off of qs
    [T, width]: [T, Hq * D] in attended's dtype."""
    num_tokens, width = qs.shape
    size = attended.size // num_tokens
    assert 0 <= gate_off and gate_off + size <= width
    work = num_tokens * size
    (out,) = KERNEL(
        inputs=[attended, qs],
        template=[("T", attended.dtype), ("N", size), ("WIDTH", width), ("GATE_OFF", gate_off)],
        grid=(work, 1, 1),
        threadgroup=(min(THREADGROUP, work), 1, 1),
        output_shapes=[(num_tokens, size)],
        output_dtypes=[attended.dtype],
    )
    return out


__all__ = ["output_gate"]
