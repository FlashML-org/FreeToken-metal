"""An mlx-lm conversion of Inkling 2 (mlx_lm convert with mlx-lm's inkling2 model:
model.language_model.*, lm_head.*, model.vision_tower.*) as the model's keys.

No FreeToken counterpart: FreeToken reads the release only. The conversion keeps the release's
tensors under names of its own, close to an mlx-vlm conversion's: every tensor but the routed
experts' takes that conversion's name here and mlx_vlm_layout reads it. The experts stay as the
release stores them, gate and up one tensor of interleaved rows (gate_up_proj), so the bank is
the release's and each expert one byte range of the checkpoint; their nvfp4 global scale is
MLX's (the release's amax over its outer denominator, times NVFP4_GLOBAL_SCALE), which becomes
the weight_scale_2 the other layouts keep. The conversion widens the router's weight and a
message gate's projections to fp32: the weight rules cast the first back and gate_tensors
takes the others. With -q the attention projections, a global layer's tap projections, the
embedding and the unembedding are in affine quantization and load as stored; the config's
section names none of the experts, whose modes the layout's quantization reads from their
shapes.
"""

from __future__ import annotations

import re

import mlx.core as mx

from ftmetal.models.inkling2.mlx_vlm import mlx_vlm_layout
from ftmetal.models.inkling2.weight import NVFP4_GLOBAL_SCALE, STORED_GATE_UP
from ftmetal.models.loader import ExpertBytes, stacked_slices

TEXT = "model.language_model."
# A routed-expert tensor: its layer, its projection and what it holds.
EXPERT = re.compile(
    rf"model\.language_model\.layers\.(\d+)\.mlp\.experts\.({STORED_GATE_UP}|down_proj)\.(\w+)"
)
# The conversion's names as an mlx-vlm conversion's, applied in order to a tensor's key or to
# a module of the quantization section.
RENAMES = (
    (r"^model\.language_model\.", "language_model.model."),
    (r"^lm_head(\.|$)", r"language_model.lm_head\1"),
    (r"^model\.vision_tower\.", "vision_tower."),
    (r"\.mlp\.experts\.", ".mlp.switch_mlp."),
    (r"\.self_attn\.q_l2_clip\.scale$", ".self_attn.q_scale"),
    (r"\.self_attn\.rel_l2_clip\.scale$", ".self_attn.rel_scale"),
    (r"\.self_attn\.rel_logits_proj\.proj$", ".self_attn.rel_proj"),
    (r"\.post_attention_convolution\.", ".attn_sconv."),
    (r"\.post_mlp_convolution\.", ".mlp_sconv."),
    (r"\.conv1d\.weight$", ".conv.weight"),
    (r"\.mlp\.gate\.weight$", ".mlp.gate_weight"),
    (r"\.mlp\.gate\.e_score_correction_bias$", ".mlp.e_score_correction_bias"),
    (r"\.q_message_gate\.", ".controllers.attn."),
    (r"\.(k|v|mlp)_message_gate\.", r".controllers.\1."),
    (r"(\.controllers\.\w+)\.down_proj\.weight$", r"\1.down_weight"),
    (r"(\.controllers\.\w+)\.forget_gate_proj\.weight$", r"\1.forget_weight"),
    (r"(\.controllers\.\w+)\.message_gate_proj\.weight$", r"\1.gain_weight"),
    (r"\.message_input\.query$", ".message_queries"),
    (r"^(vision_tower\.embeddings\.position_embedding)\.weight$", r"\1"),
    (r"^vision_tower\.merger\.linear_1\.", "vision_tower.proj_in."),
    (r"^vision_tower\.merger\.linear_2\.", "vision_tower.proj_out."),
)


def mlx_vlm_name(name: str) -> str:
    """A tensor or module of an mlx-lm conversion under an mlx-vlm conversion's name; any
    other name as it is."""
    for pattern, replacement in RENAMES:
        name = re.sub(pattern, replacement, name)
    return name


def mlx_lm_layout(
    state: dict[str, mx.array],
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """The conversion's text model and vision tower under the model's keys, with where each
    expert of its banks lies in the checkpoint."""
    renamed: dict[str, mx.array] = {}
    experts: dict[str, mx.array] = {}
    expert_bytes: dict[str, ExpertBytes] = {}
    for key, tensor in state.items():
        expert = EXPERT.fullmatch(key)
        if expert is None:
            renamed[mlx_vlm_name(key)] = tensor
        else:
            layer_id, projection, leaf = expert.groups()
            module = f"model.layers.{layer_id}.mlp.switch_mlp.{projection}"
            if leaf == "global_scale":
                scale = tensor.astype(mx.float32) / NVFP4_GLOBAL_SCALE
                experts[f"{module}.weight_scale_2"] = scale
            else:
                experts[f"{module}.{leaf}"] = tensor
                expert_bytes[f"{module}.{leaf}"] = stacked_slices(key, tensor)
    out, _ = mlx_vlm_layout(renamed)
    return {**out, **experts}, expert_bytes


__all__ = ["TEXT", "mlx_lm_layout", "mlx_vlm_name"]
