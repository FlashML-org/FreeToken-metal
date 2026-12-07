"""An mlx-vlm conversion of Inkling 2 (mlx_vlm convert: language_model.model.*,
language_model.lm_head.*, vision_tower.*) as the model's keys.

No FreeToken counterpart: FreeToken reads the release only. The conversion keeps the release's
tensors under its own names: the routed experts byte for byte, gate and up taken apart into two
stacked tensors, so each expert of a bank is one byte range of the checkpoint and the banks
are the usual ones of halves (unquantized experts, which no conversion stores, go back into
the release's one gate|up tensor); with -q the attention projections, a global layer's tap
projections, the embedding and the unembedding in affine quantization, which load as stored. A
convolution's taps are [channels, kernel, 1] in the release's order; a layer's input norms, its
message gates and its queries take the shapes release_layout gives them. The multi-token
prediction head some conversions copy beside the weights (mtp.safetensors, bare names) is left
out; any other tensor is refused.
"""

from __future__ import annotations

import re

import mlx.core as mx

from ftmetal.models.inkling2.weight import (
    CONTROLLER,
    EXPERT_PARTS,
    GATE_UP_PARTS,
    MTP,
    STORED_GATE_UP,
    TOWER,
    gate_tensors,
    interleaved_gate_up,
)
from ftmetal.models.loader import ExpertBytes, stacked_slices

TEXT = "language_model.model."
HEAD = "language_model.lm_head"
VLM_TOWER = "vision_tower."
LAYER = re.compile(r"language_model\.model\.layers\.(\d+)\.(.+)")
EXPERTS = "mlp.switch_mlp."
# A layer's projections, which a conversion may quantize, under the model's names.
LAYER_MODULES = {
    "self_attn.q_proj": "attn.wq_du",
    "self_attn.r_proj": "attn.wr_du",
    "self_attn.gate_proj": "attn.gate_attn",
    "self_attn.sink_proj": "attn.attn_sink_proj",
    "self_attn.k_proj": "attn.wk_dv",
    "self_attn.v_proj": "attn.wv_dv",
    "self_attn.o_proj": "attn.wo_ud",
    "self_attn.k_sconv.weight_proj": "attn.k_taps",
    "self_attn.v_sconv.weight_proj": "attn.v_taps",
}
# A layer's leaves that only move.
LAYER_RENAMES = {
    "self_attn.q_scale": "attn.q_scale",
    "self_attn.rel_scale": "attn.rel_scale",
    "mlp.gate_weight": "mlp.gate.weight",
    "mlp.e_score_correction_bias": "mlp.router_bias",
}
# A convolution's module and its taps in the model: conv.weight [channels, kernel, 1] with its
# last tap on the current row, or a global layer's static_weight [kernel, channels] by lag.
CONVS = {
    "self_attn.k_sconv": "attn.k_conv",
    "self_attn.v_sconv": "attn.v_conv",
    "attn_sconv": "attn_conv",
    "mlp_sconv": "mlp_conv",
}
# A layer's input norms, stacked in this order: a window layer's one, or a global layer's
# query, key and value ones.
INPUT_NORMS = ("input_layernorm", "q_input_layernorm", "k_input_layernorm", "v_input_layernorm")
TOWER_LAYER = re.compile(r"vision_tower\.layers\.(\d+)\.(.+)")
# The tower's tensors and a block's modules that move; the others keep their names.
TOWER_RENAMES = {
    "embeddings.patch_embedding.weight": "patch_embedding.weight",
    "embeddings.position_embedding": "position_embedding",
    "embeddings.class_embedding": "class_embedding",
    "embeddings.cls_position_embedding": "cls_position_embedding",
    "pre_layernorm.weight": "pre_layernorm.weight",
    "pre_layernorm.bias": "pre_layernorm.bias",
    "proj_in.weight": "merger_in.weight",
    "proj_out.weight": "merger_out.weight",
}
TOWER_LAYER_RENAMES = {
    "layernorm_before": "layernorm_before",
    "layernorm_after": "layernorm_after",
    "mlp.fc1": "fc1",
    "mlp.fc2": "fc2",
    "self_attn.out_proj": "out_proj",
}
TOWER_LAYER_SCALES = ("lambda_1", "lambda_2")
# A block's attention projections, fused in this order.
TOWER_QKV = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")


def model_module(name: str) -> str:
    """A module of an mlx-vlm conversion, as its quantization section names it, under the
    model's name; any other name as it is."""
    layer = LAYER.fullmatch(name)
    if name == HEAD:
        return "lm_head"
    elif layer is not None and layer.group(2) in LAYER_MODULES:
        return f"model.layers.{layer.group(1)}.{LAYER_MODULES[layer.group(2)]}"
    elif name.startswith(TEXT):
        return f"model.{name.removeprefix(TEXT)}"
    else:
        return name


def expert_tensors(
    layer_id: int, source: str, tensors: dict[str, mx.array]
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """One layer's expert tensors (by "<projection>.<leaf>", stored under source) under the
    model's keys, and where each expert of them lies in the checkpoint: quantized banks as
    stored, unquantized gate and up as the release's one tensor of interleaved rows, which
    lies nowhere in the checkpoint."""
    module = f"model.layers.{layer_id}.{EXPERTS}"
    out: dict[str, mx.array] = {}
    expert_bytes: dict[str, ExpertBytes] = {}
    is_quantized = any(leaf.endswith(".scales") for leaf in tensors)
    for leaf, tensor in tensors.items():
        if not is_quantized and leaf.partition(".")[0] in GATE_UP_PARTS:
            continue
        out[module + leaf] = tensor
        if not leaf.endswith(".weight_scale_2"):
            expert_bytes[module + leaf] = stacked_slices(source + leaf, tensor)
    if not is_quantized:
        gate, up = (tensors[f"{part}.weight"] for part in GATE_UP_PARTS)
        out[f"{module}{STORED_GATE_UP}.weight"] = interleaved_gate_up(gate, up)
    return out, expert_bytes


def tower_tensors(state: dict[str, mx.array]) -> dict[str, mx.array]:
    """The conversion's vision tower under the model's keys."""
    out: dict[str, mx.array] = {}
    for key, tensor in state.items():
        if not key.startswith(VLM_TOWER):
            continue
        leaf = key.removeprefix(VLM_TOWER)
        layer = TOWER_LAYER.fullmatch(key)
        if leaf in TOWER_RENAMES:
            out[TOWER + TOWER_RENAMES[leaf]] = tensor
        elif layer is None:
            raise ValueError(f"unexpected inkling2 vision tensor {key}")
        else:
            block = f"layers.{layer.group(1)}."
            module, _, kind = layer.group(2).rpartition(".")
            if module in TOWER_LAYER_RENAMES:
                out[f"{TOWER}{block}{TOWER_LAYER_RENAMES[module]}.{kind}"] = tensor
            elif layer.group(2) in TOWER_LAYER_SCALES:
                out[f"{TOWER}{block}{layer.group(2)}"] = tensor
            elif module == TOWER_QKV[0]:
                parts = [state[f"{VLM_TOWER}{block}{part}.{kind}"] for part in TOWER_QKV]
                out[f"{TOWER}{block}qkv.{kind}"] = mx.concatenate(parts)
            elif module not in TOWER_QKV:
                raise ValueError(f"unexpected inkling2 vision tensor {key}")
    return out


def mlx_vlm_layout(
    state: dict[str, mx.array],
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """The conversion's text model and vision tower under the model's keys, with where each
    expert of its banks lies in the checkpoint."""
    out = tower_tensors(state)
    expert_bytes: dict[str, ExpertBytes] = {}
    experts: dict[int, dict[str, mx.array]] = {}
    input_norms: dict[int, dict[str, mx.array]] = {}
    controllers: dict[int, dict[str, mx.array]] = {}
    for key, tensor in state.items():
        layer = LAYER.fullmatch(key)
        if key.startswith(VLM_TOWER) or MTP.fullmatch(key) is not None:
            continue
        elif key.startswith(f"{HEAD}."):
            out[model_module(HEAD) + key.removeprefix(HEAD)] = tensor
        elif layer is not None:
            layer_id, leaf = int(layer.group(1)), layer.group(2)
            base = f"model.layers.{layer_id}."
            module, _, kind = leaf.rpartition(".")
            controller = CONTROLLER.fullmatch(leaf)
            if module in LAYER_MODULES:
                out[f"{base}{LAYER_MODULES[module]}.{kind}"] = tensor
            elif module.startswith(EXPERTS) and module.removeprefix(EXPERTS) in EXPERT_PARTS:
                experts.setdefault(layer_id, {})[leaf.removeprefix(EXPERTS)] = tensor
            elif controller is not None:
                name = f"{controller.group(1)}.{controller.group(2)}"
                controllers.setdefault(layer_id, {})[name] = tensor
            elif kind == "weight" and module in INPUT_NORMS:
                input_norms.setdefault(layer_id, {})[module] = tensor
            elif leaf == "post_attention_layernorm.weight":
                out[f"{base}mlp_norm.weight"] = tensor[None]
            elif leaf.removesuffix(".conv.weight") in CONVS:
                taps = tensor[:, ::-1, 0].astype(mx.float32)
                out[base + CONVS[leaf.removesuffix(".conv.weight")]] = taps
            elif kind == "static_weight" and module in CONVS:
                out[base + CONVS[module]] = tensor.T.astype(mx.float32)
            elif leaf == "self_attn.rel_proj":
                out[f"{base}attn.rel_proj"] = tensor.astype(mx.float32)
            elif leaf in LAYER_RENAMES:
                out[base + LAYER_RENAMES[leaf]] = tensor
            elif leaf == "attention_input.query":
                out[base + leaf] = tensor.reshape(-1, tensor.shape[-1])
            elif leaf == "mlp_input.query":
                out[base + leaf] = tensor[None]
            else:
                raise ValueError(f"unexpected inkling2 tensor {key}")
        elif not key.startswith(TEXT):
            raise ValueError(f"unexpected inkling2 tensor {key}")
        else:
            leaf = key.removeprefix(TEXT)
            if leaf in ("norm.weight", "final_input.query"):
                # The final mix's query and norm weight are one row each.
                out[f"model.{leaf}"] = tensor[None]
            elif leaf in ("embed_norm.weight", "message_queries"):
                out[f"model.{leaf}"] = tensor
            elif leaf.rpartition(".")[0] == "embed_tokens":
                out[f"model.{leaf}"] = tensor
            else:
                raise ValueError(f"unexpected inkling2 tensor {key}")
    for layer_id, tensors in experts.items():
        source = f"{TEXT}layers.{layer_id}.{EXPERTS}"
        banks, slices = expert_tensors(layer_id, source, tensors)
        out.update(banks)
        expert_bytes.update(slices)
    for layer_id, norms in input_norms.items():
        stacked = mx.stack([norms[name] for name in INPUT_NORMS if name in norms])
        out[f"model.layers.{layer_id}.input_norm.weight"] = stacked
    for layer_id, tensors in controllers.items():
        out.update(gate_tensors(layer_id, tensors))
    return out, expert_bytes


__all__ = ["TEXT", "mlx_vlm_layout", "model_module"]
