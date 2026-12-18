"""A resident affine MoE dispatch on decode: gate_up and its activation in one kernel
(affine_glu), then down, the routing-weighted sum and the shared expert's gated add in one
(affine_down_combine), where AffineMoEMethod.apply_slots and the shared expert's add run
mx.gather_qmm, silu_and_mul, a weighted sum and sigmoid_gated_add. The output equals apply_slots'
plus the shared expert's bit for bit; only the unsorted resident path (below SORT_MIN_PAIRS
pairs, plain affine scales and biases, gate_up and down in one affine scheme) runs it, everything
else falls back to the generic path.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

import mlx.core as mx

from ftmetal.kernel.moe.affine.affine_down_combine import (
    MAX_TOP_K,
    ROWS_PER_THREADGROUP,
    affine_down_combine,
)
from ftmetal.kernel.moe.affine.affine_gather_qmv_pair_codes import (
    GATHER_QMV_FAST_INPUT_STEP,
    GROUP_SIZES,
)
from ftmetal.kernel.moe.affine.affine_glu import ACTIVATIONS, GLU_ROWS_PER_SIMDGROUP, affine_glu
from ftmetal.kernel.moe.affine.affine_glu_pending import AffineScales
from ftmetal.layers.quantization.config import AffineScheme
from ftmetal.layers.quantization.moe import SORT_MIN_PAIRS, AffineMoEMethod


def enabled() -> bool:
    """Whether resident affine decode uses the fused kernels; FTMETAL_MOE_AFFINE_DECODE=0
    disables them for A/B."""
    return os.environ.get("FTMETAL_MOE_AFFINE_DECODE", "1") != "0"


def supports_resident_decode(
    method: AffineMoEMethod,
    banks: Mapping[str, mx.array],
    x: mx.array,
    topk_weights: mx.array,
    topk_ids: mx.array,
) -> bool:
    """Whether apply_resident_decode runs this forward: one gate_up projection of halves and
    down, both affine in the kernels' bits and group sizes, at shapes they take, plain scales and
    biases, the routing weights in x's dtype, the banks'."""
    cfg = method.cfg
    if (
        list(method.projections) != ["gate_up_proj", "down_proj"]
        or cfg.activation not in ACTIVATIONS
        or cfg.schemes.is_gate_up_interleaved
        or cfg.top_k > MAX_TOP_K
        or cfg.hidden % ROWS_PER_THREADGROUP != 0
        or cfg.intermediate % GLU_ROWS_PER_SIMDGROUP != 0
        or x.dtype != topk_weights.dtype
        or x.dtype != cfg.dtype
        or x.ndim != 2
        or topk_ids.dtype != mx.int32
        or topk_ids.shape != topk_weights.shape
        or topk_ids.ndim != 2
        or topk_ids.shape[1] != cfg.top_k
        or topk_ids.size >= SORT_MIN_PAIRS
    ):
        return False
    for projection in ("gate_up_proj", "down_proj"):
        scheme = method.projections[projection][2]
        if (
            not isinstance(scheme, AffineScheme)
            or scheme.bits not in GATHER_QMV_FAST_INPUT_STEP
            or scheme.group_size not in GROUP_SIZES
            or f"{projection}.codes" in banks
            or not all(f"{projection}.{role}" in banks for role in ("weight", "scales", "biases"))
        ):
            return False
    return True


def apply_resident_decode(
    method: AffineMoEMethod,
    banks: Mapping[str, mx.array],
    x: mx.array,
    topk_weights: mx.array,
    topk_ids: mx.array,
    shared: mx.array | None = None,
    shared_gate: mx.array | None = None,
) -> mx.array:
    """method.apply_slots over resident banks, plus the shared expert's output (gated by
    shared_gate when given) fused into the down kernel."""
    gate_scheme = method.projections["gate_up_proj"][2]
    down_scheme = method.projections["down_proj"][2]
    assert isinstance(gate_scheme, AffineScheme) and isinstance(down_scheme, AffineScheme)
    h = mx.expand_dims(x, (-2, -3))
    act = affine_glu(
        h,
        banks["gate_up_proj.weight"],
        banks["gate_up_proj.scales"],
        banks["gate_up_proj.biases"],
        topk_ids,
        group_size=gate_scheme.group_size,
        bits=gate_scheme.bits,
        activation=method.cfg.activation,
    )
    return affine_down_combine(
        act,
        banks["down_proj.weight"],
        AffineScales(banks["down_proj.scales"], banks["down_proj.biases"]),
        topk_ids,
        topk_weights,
        group_size=down_scheme.group_size,
        bits=down_scheme.bits,
        shared=shared,
        shared_gate=shared_gate,
    )


__all__ = ["apply_resident_decode", "enabled", "supports_resident_decode"]
