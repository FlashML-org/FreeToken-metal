"""Checkpoint -> model key rules for Inkling 2, and what its checkpoint layouts share.

Port of FreeToken models/inkling2/weight.py, whose reader of the release's tensors is
layout.py here. Divergences: the projections of the query input fuse by a rule and the others
load as stored; the routed experts are banks as the checkpoint stores them: the release's
gate|up one bank of interleaved rows (STORED_GATE_UP), which an mlx-lm or oQ conversion keeps,
an mlx-vlm conversion's gate and up two tensors fused into the usual bank of halves; the
router's weight loads in the model's dtype, some conversions widening it to fp32; the vision
tower's tensors are dropped when the tower is not built.
"""

from __future__ import annotations

import re

import mlx.core as mx

from ftmetal.models.config import ModelConfig
from ftmetal.models.loader import FuseRule, WeightRules

# The projections of the query input, fused in this order: the query, its relative state, the
# output gate and the sink logits.
Q_PARTS = ("wq_du", "wr_du", "gate_attn", "attn_sink_proj")
GATE_UP_PARTS = ("gate_proj", "up_proj")
EXPERT_PARTS = (*GATE_UP_PARTS, "down_proj")
# The release's w13 as one module: gate and up rows interleaved (row 2i of an expert is gate
# row i, row 2i + 1 up row i), which the experts' bank keeps (ExpertSchemes).
STORED_GATE_UP = "gate_up_proj"
# The vision tower's prefix in the model.
TOWER = "visual."
# A loop layer's message gates by the input they gate, stacked in this order under each module.
GATES = {"attn_gates": ("attn", "k", "v"), "mlp_gate": ("mlp",)}
# A loop layer's controller tensor, in the release and in an mlx-vlm conversion alike: the
# input it gates and its projection.
CONTROLLER = re.compile(r"controllers\.(\w+)\.(down|forget|gain)_weight")
# MLX's nvfp4 global scale (an mlx-lm or oQ conversion's global_scale) over the release's
# amax / outer denominator (weight_scale_2): the largest e2m1 code times the largest e4m3 scale.
NVFP4_GLOBAL_SCALE = 6.0 * 448.0
# The multi-token prediction head's tensors, which some conversions copy beside the weights
# (mtp.safetensors, bare names).
MTP = re.compile(
    r"(model\.)?mtp\..+|fuse_weight|mask_embed|norm\.weight|(layers\.\d+|markov_head)\..+"
)


def gate_tensors(layer_id: int, controllers: dict[str, mx.array]) -> dict[str, mx.array]:
    """A loop layer's release controllers (by "<input>.<projection>") as its gate modules'
    tensors: down [num, rank, 2 * hidden] and up [num, rank, 2 * hidden], the forget rows
    then the gain rows transposed, in fp32."""
    out: dict[str, mx.array] = {}
    for module, names in GATES.items():
        down = [controllers[f"{name}.down"] for name in names]
        up = [
            mx.concatenate([controllers[f"{name}.forget"], controllers[f"{name}.gain"]]).T
            for name in names
        ]
        base = f"model.layers.{layer_id}.{module}."
        out[f"{base}down"] = mx.stack(down).astype(mx.float32)
        out[f"{base}up"] = mx.stack(up).astype(mx.float32)
    return out


def interleaved_gate_up(gate: mx.array, up: mx.array) -> mx.array:
    """Gate and up banks [E, I, hidden] as the release's one bank [E, 2 * I, hidden]: row 2i
    of an expert its gate row i, row 2i + 1 its up row i."""
    num_experts, rows, hidden = gate.shape
    return mx.stack([gate, up], axis=2).reshape(num_experts, 2 * rows, hidden)


def weight_rules(model_config: ModelConfig) -> WeightRules:
    return WeightRules(
        segments=(("switch_mlp", "experts"),),
        drops=() if model_config.vision_config is not None else (TOWER,),
        # Gate and up fuse where the checkpoint stores them apart (an mlx-vlm conversion).
        fuses=(FuseRule("q_proj", Q_PARTS), FuseRule(STORED_GATE_UP, GATE_UP_PARTS)),
        # The release's router is bf16; an mlx-lm or oQ conversion stores it widened to fp32.
        casts=(".mlp.gate.weight",),
        expert_segment="experts",
    )


__all__ = [
    "CONTROLLER",
    "EXPERT_PARTS",
    "GATES",
    "GATE_UP_PARTS",
    "MTP",
    "NVFP4_GLOBAL_SCALE",
    "Q_PARTS",
    "STORED_GATE_UP",
    "TOWER",
    "gate_tensors",
    "interleaved_gate_up",
    "weight_rules",
]
