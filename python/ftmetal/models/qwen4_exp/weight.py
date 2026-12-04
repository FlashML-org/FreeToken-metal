"""Checkpoint -> model key rules for Qwen3.8-Flash-Next and Qwen4 MoE MLX checkpoints.

Port of FreeToken models/qwen4_exp/weight.py (its dense-tensor renames and fuses).
Divergences: the rules read the MLX layout (zero-centred norms as stored, [C, K, 1] convs,
switch_mlp expert banks), so they are renames and fusions only; mlx_layout rewrites the flat
layout (bare model.* names) into it first; the vision tower loads from vision_tower. when it
is built, and is dropped otherwise; the MTP head is dropped, and so is each PLE layer's n-gram
table and its hash constants: the PLE layer reads them from the checkpoint files itself
(ple.py).
"""

from __future__ import annotations

import math

import mlx.core as mx

from ftmetal.layers.gdn import IN_PROJ_BA_PARTS, IN_PROJ_QKVZ_PARTS
from ftmetal.layers.shared_expert_moe import GATE_UP_PARTS
from ftmetal.models.config import ModelConfig
from ftmetal.models.loader import ExpertBytes, FuseRule, WeightRules, stacked_slices
from ftmetal.models.qwen4_exp.config import Qwen4ExpConfig

QKV_PARTS = ("q_proj", "k_proj", "v_proj")
# The flat layout's prefix of the tower.
FLAT_TOWER = "model.vision_tower."
# The norms that scale by (1 + w): the flat layout stores 1 + w, the MLX layout w.
FLAT_FOLDED_NORMS = (
    ".q_layernorm.weight",
    ".k_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    ".hc_norm.weight",
    ".norm_key.weight",
    ".norm_query.weight",
    ".norm_conv.weight",
)
# The flat layout stores a layer hyper-connection's inject rows under its down projection's.
FLAT_DOWN = ".input_mix_weight_down."
FLAT_MIXER_DOWN = "model.hyper_connection_mixer.input_mix_weight_down.weight"
FLAT_PATCH_KERNEL = "model.vision_tower.patch_embed.proj.weight"
# The tower's patch conv reads 3 channels of 2 frames; the flat layout stores its kernel
# [hidden, channels * frames * patch * patch], channels first.
PATCH_CHANNELS = 3
PATCH_FRAMES = 2


def ple_table_prefixes(layer_id: int) -> tuple[str, str]:
    """The prefixes a PLE layer's hash constants and table shards sit under in a checkpoint's
    files: the MLX layout's, then the flat layout's."""
    ple_embedding = f"model.layers.{layer_id}.ple.ple_embedding."
    return "language_model." + ple_embedding, ple_embedding


def mlx_layout(
    state: dict[str, mx.array],
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """A flat layout checkpoint in the MLX layout: language_model.* names, zero-centred norms,
    each layer hyper-connection's inject rows as their own projection and the tower under
    vision_tower. with its patch conv kernel [hidden, frames, patch, patch, channels]; and
    where each expert of every bank lies in the checkpoint. Any other checkpoint, an MLX layout
    one among them, passes unchanged."""
    if FLAT_MIXER_DOWN not in state:
        return state, {}
    lowrank = state[FLAT_MIXER_DOWN].shape[0]
    out: dict[str, mx.array] = {}
    expert_bytes: dict[str, ExpertBytes] = {}
    for flat_key, tensor in state.items():
        if flat_key == FLAT_PATCH_KERNEL:
            patch = math.isqrt(tensor.shape[1] // (PATCH_CHANNELS * PATCH_FRAMES))
            kernel = tensor.reshape(-1, PATCH_CHANNELS, PATCH_FRAMES, patch, patch)
            out["vision_tower.patch_embed.proj.weight"] = kernel.moveaxis(1, 4)
        elif flat_key.startswith(FLAT_TOWER):
            out["vision_tower." + flat_key.removeprefix(FLAT_TOWER)] = tensor
        else:
            key = "language_model." + flat_key
            if key.endswith(FLAT_FOLDED_NORMS):
                # Exact in the checkpoint's dtype: the stored 1 + w has no more digits than w.
                out[key] = (tensor.astype(mx.float32) - 1.0).astype(tensor.dtype)
            elif FLAT_DOWN in key and tensor.shape[0] > lowrank:
                out[key] = tensor[:lowrank]
                out[key.replace(FLAT_DOWN, ".block_inject_weight.")] = tensor[lowrank:]
            else:
                out[key] = tensor
                if ".mlp.switch_mlp." in key:
                    expert_bytes[key] = stacked_slices(flat_key, tensor)
    return out, expert_bytes


def weight_rules(model_config: ModelConfig) -> WeightRules:
    assert isinstance(model_config, Qwen4ExpConfig)
    tables = tuple(ple_table_prefixes(layer_id)[0] for layer_id in model_config.ple_layer_ids)
    # A tower this process does not build leaves its weights unread.
    tower = ("vision_tower.",) if model_config.vision_config is None else ()
    drops = ("mtp.", "language_model.mtp.", *tables, *tower)
    return WeightRules(
        renames=(
            ("language_model.model.", "model."),
            ("language_model.lm_head.", "lm_head."),
            ("vision_tower.", "visual."),
        ),
        segments=(("switch_mlp", "experts"),),
        drops=drops,
        fuses=(
            FuseRule("qkv_proj", QKV_PARTS),
            FuseRule("gate_up_proj", GATE_UP_PARTS),
            FuseRule("in_proj_qkvz", IN_PROJ_QKVZ_PARTS),
            FuseRule("in_proj_ba", IN_PROJ_BA_PARTS),
        ),
        expert_segment="experts",
    )


def checkpoint_module(model_key: str) -> str:
    """Model attribute path of a Linear -> its checkpoint module path (unfused, unrenamed)."""
    key = model_key.replace(".experts.", ".switch_mlp.")
    if key.startswith("model.") or key.startswith("lm_head"):
        return "language_model." + key
    return key


__all__ = [
    "QKV_PARTS",
    "checkpoint_module",
    "mlx_layout",
    "ple_table_prefixes",
    "weight_rules",
]
