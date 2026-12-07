"""The checkpoint layouts of Inkling 2 as the model's keys: the release's own here, and a
conversion's of mlx-vlm (mlx_vlm.py), mlx-lm (mlx_lm.py) or oMLX's oQ (oq.py); and the MLX
quantization section of each (quantization).

Port of the reader in FreeToken models/inkling2/weight.py. Divergences: release_layout renames
the release's tensors (model.llm.*) lazily, where FreeToken's reader yields them one by one; a
layer's input norms stack, and its message gates stack in fp32, as their products take them; a
convolution's taps are [channels, kernel] by backward lag in fp32, as short_conv reads them,
and the bias projection fp32; the routed experts stay as stored, w13 one gate|up module whose
rows the release interleaves (row 2i of w13 is gate row i, row 2i + 1 up row i: FreeToken
takes them apart into its host banks, which an offload cache reading the checkpoint in place
cannot), and each expert's amax over its outer scale denominator becomes the global scale an
MLX nvfp4 checkpoint keeps (weight_scale_2); the vision tower's tensors move under visual. (a
block's query, key and value projections as one); the multi-token prediction head
(mtp.safetensors) is left out; quantization names the release's schemes, its config declaring
none in MLX's terms.
"""

from __future__ import annotations

import re

import mlx.core as mx

from ftmetal.layers.quantization.config import FP_BLOCK_SHAPES, FpBlockMode
from ftmetal.models.inkling2.mlx_lm import TEXT as MLX_LM_TEXT
from ftmetal.models.inkling2.mlx_lm import mlx_lm_layout, mlx_vlm_name
from ftmetal.models.inkling2.mlx_vlm import TEXT as MLX_VLM_TEXT
from ftmetal.models.inkling2.mlx_vlm import mlx_vlm_layout
from ftmetal.models.inkling2.mlx_vlm import model_module as mlx_vlm_module
from ftmetal.models.inkling2.oq import EXPERTS as OQ_EXPERTS
from ftmetal.models.inkling2.oq import TOWER as OQ_TOWER
from ftmetal.models.inkling2.oq import model_modules as oq_modules
from ftmetal.models.inkling2.oq import oq_layout
from ftmetal.models.inkling2.weight import CONTROLLER, MTP, STORED_GATE_UP, TOWER, gate_tensors
from ftmetal.models.loader import ExpertBytes, stacked_slices

LLM = "model.llm."
LAYER = re.compile(r"model\.llm\.layers\.(\d+)\.(.+)")
# A release expert tensor: the projection (w13: gate and up interleaved, w2: down) and what it
# holds.
EXPERT_LEAF = re.compile(r"mlp\.experts\.(w13|w2)_weight(|_scale|_amax|_outer_scale_denominator)")
# The top-level tensors that only move.
TOP_RENAMES = {
    "embed.weight": "model.embed_tokens.weight",
    "embed_norm.weight": "model.embed_norm.weight",
    "norm.weight": "model.norm.weight",
    "unembed.weight": "lm_head.weight",
    "attn_res.output_query": "model.final_input.query",
}
# A layer's input norm weights, stacked in this order: a window layer's one, or a global
# layer's query, key and value ones.
INPUT_NORMS = ("attn_norm", "q_input_norm", "k_input_norm", "v_input_norm")
# A convolution's module in the release and its taps in the model.
CONVS = {
    "attn.k_sconv": "attn.k_conv",
    "attn.v_sconv": "attn.v_conv",
    "attn_sconv": "attn_conv",
    "mlp_sconv": "mlp_conv",
}
# The other attention leaves that move.
ATTN_RENAMES = {
    "attn.q_l2_clip.scale": "attn.q_scale",
    "attn.rel_l2_clip.scale": "attn.rel_scale",
    "attn.k_sconv.weight_proj": "attn.k_taps.weight",
    "attn.v_sconv.weight_proj": "attn.v_taps.weight",
}
# The vision tower: the release's prefix, a block's tensor under it and the tensors that only
# move.
RELEASE_TOWER = "model.visual."
TOWER_LAYER = re.compile(r"backbone\.layers\.(\d+)\.(.+)\.(weight|bias|gamma)")
TOWER_RENAMES = {
    "backbone.embeddings.patch_embedding.weight": "patch_embedding.weight",
    "backbone.embeddings.position_embedding": "position_embedding",
    "backbone.embeddings.class_embedding": "class_embedding",
    "backbone.embeddings.cls_position_embedding": "cls_position_embedding",
    "backbone.ln_pre.weight": "pre_layernorm.weight",
    "backbone.ln_pre.bias": "pre_layernorm.bias",
    "proj_in.weight": "merger_in.weight",
    "proj_out.weight": "merger_out.weight",
}
# A tower block's modules that only move, and its attention projections, fused in this order.
TOWER_LAYER_RENAMES = {
    "ln_1": "layernorm_before",
    "ln_2": "layernorm_after",
    "mlp.c_fc": "fc1",
    "mlp.c_proj": "fc2",
    "self_attn.out_proj": "out_proj",
}
TOWER_LAYER_SCALES = {"ls_1": "lambda_1", "ls_2": "lambda_2"}
TOWER_QKV = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
MESSAGE_QUERIES = "middle_cycle_cross_pass_queries"
MESSAGE_KV_QUERIES = "middle_cycle_cross_pass_kv_queries"


def expert_tensors(
    layer_id: int, projection: str, tensors: dict[str, mx.array]
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """One release expert projection (its tensors by what they hold) under the MLX layout's
    names, as stored, and where each of its experts lies in the checkpoint: a quantized
    weight's bytes as the words the quantized matmuls read, w13 one gate|up module."""
    weight = tensors[""]
    is_quantized = "_scale" in tensors
    source = f"{LLM}layers.{layer_id}.mlp.experts.{projection}_weight"
    name = STORED_GATE_UP if projection == "w13" else "down_proj"
    module = f"model.layers.{layer_id}.mlp.switch_mlp.{name}"
    out = {f"{module}.weight": weight.view(mx.uint32) if is_quantized else weight}
    expert_bytes: dict[str, ExpertBytes] = {f"{module}.weight": stacked_slices(source, weight)}
    if is_quantized:
        out[f"{module}.scales"] = tensors["_scale"]
        expert_bytes[f"{module}.scales"] = stacked_slices(f"{source}_scale", tensors["_scale"])
    if "_amax" in tensors:
        out[f"{module}.weight_scale_2"] = tensors["_amax"] / tensors["_outer_scale_denominator"]
    return out, expert_bytes


def conv_taps(leaf: str, tensor: mx.array) -> mx.array:
    """A release convolution's static taps as [channels, kernel] fp32 by backward lag: weight
    is [channels, 1, kernel] with its last tap on the current row, a global layer's static_w
    [kernel, channels] by lag."""
    by_lag = tensor[:, 0, ::-1] if leaf == "weight" else tensor.T
    return by_lag.astype(mx.float32)


def tower_tensors(state: dict[str, mx.array], prefix: str = RELEASE_TOWER) -> dict[str, mx.array]:
    """The release's vision tower, its tensors under prefix, under the model's keys."""
    out: dict[str, mx.array] = {}
    for key, tensor in state.items():
        if not key.startswith(prefix):
            continue
        leaf = key.removeprefix(prefix)
        layer = TOWER_LAYER.fullmatch(leaf)
        if leaf in TOWER_RENAMES:
            out[TOWER + TOWER_RENAMES[leaf]] = tensor
        elif layer is None:
            raise ValueError(f"unexpected inkling2 vision tensor {key}")
        else:
            block, module, kind = f"layers.{layer.group(1)}.", layer.group(2), layer.group(3)
            source = f"{prefix}backbone.{block}"
            if module in TOWER_LAYER_RENAMES:
                out[f"{TOWER}{block}{TOWER_LAYER_RENAMES[module]}.{kind}"] = tensor
            elif module in TOWER_LAYER_SCALES:
                out[f"{TOWER}{block}{TOWER_LAYER_SCALES[module]}"] = tensor
            elif module == TOWER_QKV[0]:
                parts = [state[f"{source}{part}.{kind}"] for part in TOWER_QKV]
                out[f"{TOWER}{block}qkv.{kind}"] = mx.concatenate(parts)
            elif module not in TOWER_QKV:
                raise ValueError(f"unexpected inkling2 vision tensor {key}")
    return out


def release_layout(
    state: dict[str, mx.array],
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """The release's text model and vision tower under the model's keys, with where each
    expert of its banks lies in the checkpoint."""
    out = tower_tensors(state)
    expert_bytes: dict[str, ExpertBytes] = {}
    experts: dict[tuple[int, str], dict[str, mx.array]] = {}
    input_norms: dict[int, dict[str, mx.array]] = {}
    controllers: dict[int, dict[str, mx.array]] = {}
    for key, tensor in state.items():
        if key.startswith(RELEASE_TOWER) or MTP.fullmatch(key) is not None:
            # The tower's, above, and the multi-token prediction head's (mtp.safetensors).
            continue
        elif not key.startswith(LLM):
            raise ValueError(f"unexpected inkling2 tensor {key}")
        leaf = key.removeprefix(LLM)
        layer = LAYER.fullmatch(key)
        if layer is not None:
            layer_id, layer_leaf = int(layer.group(1)), layer.group(2)
            expert = EXPERT_LEAF.fullmatch(layer_leaf)
            controller = CONTROLLER.fullmatch(layer_leaf)
            if expert is not None:
                experts.setdefault((layer_id, expert.group(1)), {})[expert.group(2)] = tensor
            elif controller is not None:
                name = f"{controller.group(1)}.{controller.group(2)}"
                controllers.setdefault(layer_id, {})[name] = tensor
            elif layer_leaf.removesuffix(".weight") in INPUT_NORMS:
                input_norms.setdefault(layer_id, {})[layer_leaf.removesuffix(".weight")] = tensor
            elif layer_leaf == "mlp_norm.weight":
                out[f"model.layers.{layer_id}.mlp_norm.weight"] = tensor[None]
            elif layer_leaf.rpartition(".")[0] in CONVS and not layer_leaf.endswith("_proj"):
                module, _, conv_leaf = layer_leaf.rpartition(".")
                out[f"model.layers.{layer_id}.{CONVS[module]}"] = conv_taps(conv_leaf, tensor)
            elif layer_leaf == "attn.rel_logits_proj.proj":
                out[f"model.layers.{layer_id}.attn.rel_proj"] = tensor.astype(mx.float32)
            elif layer_leaf in ATTN_RENAMES:
                out[f"model.layers.{layer_id}.{ATTN_RENAMES[layer_leaf]}"] = tensor
            elif layer_leaf == "mlp.gate.bias":
                out[f"model.layers.{layer_id}.mlp.router_bias"] = tensor
            else:
                out[f"model.layers.{layer_id}.{layer_leaf}"] = tensor
        elif leaf in TOP_RENAMES:
            # The final mix's query and norm weight are one row each.
            is_row = leaf in ("norm.weight", "attn_res.output_query")
            out[TOP_RENAMES[leaf]] = tensor[None] if is_row else tensor
        elif leaf.startswith("attn_res.attn_queries."):
            # The attention input queries start at layer 1: layer 0 reads its input as it is.
            layer_id = int(leaf.rpartition(".")[2]) + 1
            hidden = tensor.shape[-1]
            out[f"model.layers.{layer_id}.attention_input.query"] = tensor.reshape(-1, hidden)
        elif leaf.startswith("attn_res.mlp_queries."):
            out[f"model.layers.{leaf.rpartition('.')[2]}.mlp_input.query"] = tensor[None]
        elif leaf == MESSAGE_QUERIES:
            # Rows 2j and 2j + 1 are loop layer j's query and MLP messages; the other tensor
            # holds its key and value ones.
            hidden = tensor.shape[-1]
            query_mlp = tensor.reshape(-1, 2, hidden)
            key_value = state[LLM + MESSAGE_KV_QUERIES].reshape(-1, 2, hidden)
            out["model.message_queries"] = mx.concatenate(
                [query_mlp[:, :1], key_value, query_mlp[:, 1:]], axis=1
            )
        elif leaf != MESSAGE_KV_QUERIES:
            raise ValueError(f"unexpected inkling2 tensor {key}")
    for (layer_id, projection), tensors in experts.items():
        banks, slices = expert_tensors(layer_id, projection, tensors)
        out.update(banks)
        expert_bytes.update(slices)
    for layer_id, norms in input_norms.items():
        stacked = mx.stack([norms[name] for name in INPUT_NORMS if name in norms])
        out[f"model.layers.{layer_id}.input_norm.weight"] = stacked
    for layer_id, tensors in controllers.items():
        out.update(gate_tensors(layer_id, tensors))
    return out, expert_bytes


def mlx_layout(
    state: dict[str, mx.array],
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """A checkpoint in the release's layout or a conversion's (mlx-vlm, mlx-lm, oQ) under the
    model's keys, with where each expert of its banks lies in the checkpoint; one already under
    them is returned as it is."""
    if any(key.startswith(LLM) for key in state):
        return release_layout(state)
    elif any(key.startswith(MLX_VLM_TEXT) for key in state):
        return mlx_vlm_layout(state)
    elif any(key.startswith(MLX_LM_TEXT) for key in state):
        return mlx_lm_layout(state)
    elif any(OQ_EXPERTS in key for key in state):
        out, expert_bytes = oq_layout(state)
        # oQ keeps the release's tower under its own prefix.
        return {**tower_tensors(state, OQ_TOWER), **out}, expert_bytes
    else:
        return state, {}


def model_modules(name: str) -> tuple[str, ...]:
    """The model's modules a module of a conversion's quantization section names: an oQ stack
    is several of the model's, an mlx-lm name an mlx-vlm one renamed."""
    return tuple(mlx_vlm_module(mlx_vlm_name(module)) for module in oq_modules(name))


def quantization(
    state: dict[str, mx.array], declared: dict[str, object] | None
) -> dict[str, object] | None:
    """The MLX quantization section of an MLX layout state: the one its config declares, each
    module under the model's names, and every float block module that one leaves out (the
    release declares none in MLX's terms, an mlx-lm conversion none of its experts), its mode
    read from how many weight bits it stores per scale; None when nothing is quantized."""
    modes: dict[int, FpBlockMode] = {
        bits * group_size: mode for mode, (bits, group_size) in FP_BLOCK_SHAPES.items()
    }
    modules: dict[str, object] = {}
    for name, value in (declared or {}).items():
        if isinstance(value, dict):
            modules.update(dict.fromkeys(model_modules(name), value))
    for key, scales in state.items():
        module = key.removesuffix(".scales")
        # Only the float block modes store their scales as bytes.
        if not key.endswith(".scales") or scales.dtype != mx.uint8 or module in modules:
            continue
        # mxfp4 stores 32 4-bit inputs per scale, nvfp4 16, mxfp8 32 8-bit ones; the release's
        # nvfp4 has a global scale beside them.
        bits_per_scale = state[f"{module}.weight"].shape[-1] * 32 // scales.shape[-1]
        mode = modes.get(bits_per_scale)
        if mode is None or (f"{module}.weight_scale_2" in state and mode != "nvfp4"):
            raise ValueError(f"{module}: no float block mode ({bits_per_scale} bits a scale)")
        bits, group_size = FP_BLOCK_SHAPES[mode]
        modules[module] = {"bits": bits, "group_size": group_size, "mode": mode}
    if declared is not None:
        return {**{k: v for k, v in declared.items() if not isinstance(v, dict)}, **modules}
    elif not modules:
        return None
    else:
        bits, group_size = FP_BLOCK_SHAPES["nvfp4"]
        return {"bits": bits, "group_size": group_size, "mode": "nvfp4", **modules}


__all__ = ["mlx_layout", "model_modules", "quantization", "release_layout"]
