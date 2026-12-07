"""The tiny Inkling 2 checkpoint as an mlx-lm conversion and as an oMLX oQ one.

Both are the producers' own mappings of the release's tensors written out, not the loaders'
inverses. mlx_lm_converted follows the sanitize of mlx-lm's inkling2 model: the text model
under model.language_model., the unembedding under lm_head, the tower under
model.vision_tower., an expert's gate and up rows left interleaved under gate_up_proj with
MLX's nvfp4 global scale, the router and the message gates' projections widened to fp32, the
message queries joined. oq_converted follows oMLX's loader: the projections that share an
input stacked (a window layer's in_proj; a global layer's q_proj, and its k_proj and v_proj
with their tap projections' rows), the convolutions' taps without their unit axis, a loop
layer's message gates as two tensors, the experts under w13 and w2, the tower under
vision_tower. with the release's names. quantized_conversion stores what either converter
quantizes in affine quantization (quantize_modules) and gives the quantization section it
writes; save_conversion writes the checkpoint.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import mlx.core as mx

from tiny_inkling2_mlx_vlm import quantized_dense
from tiny_inkling2_model import (
    LLM,
    MXFP8_LAYERS,
    TINY_INKLING2_CONFIG,
    TINY_INKLING2_PROCESSOR_CONFIG,
    bf16_tensors,
    local_layer_ids,
    text_config,
)

MLX_LM_TEXT = "model.language_model."
NVFP4_GLOBAL_SCALE = 6.0 * 448.0
GROUP_SIZE = 64
# mlx-lm's renames of the release's keys, in its order.
MLX_LM_RENAMES = (
    (r"^model\.llm\.unembed\.", "lm_head."),
    (r"^model\.llm\.embed\.", "model.language_model.embed_tokens."),
    (r"^model\.llm\.", "model.language_model."),
    (r"\.attn_res\.mlp_queries\.(\d+)$", r".layers.\1.mlp_input.query"),
    (r"\.attn_res\.output_query$", ".final_input.query"),
    (r"\.attn\.wq_du\.", ".self_attn.q_proj."),
    (r"\.attn\.wk_dv\.", ".self_attn.k_proj."),
    (r"\.attn\.wv_dv\.", ".self_attn.v_proj."),
    (r"\.attn\.wr_du\.", ".self_attn.r_proj."),
    (r"\.attn\.wo_ud\.", ".self_attn.o_proj."),
    (r"\.attn\.gate_attn\.", ".self_attn.gate_proj."),
    (r"\.attn\.attn_sink_proj\.", ".self_attn.sink_proj."),
    (r"\.controllers\.attn\.", ".q_message_gate."),
    (r"\.controllers\.(k|v|mlp)\.", r".\1_message_gate."),
    (r"_message_gate\.down_weight$", "_message_gate.down_proj.weight"),
    (r"_message_gate\.forget_weight$", "_message_gate.forget_gate_proj.weight"),
    (r"_message_gate\.gain_weight$", "_message_gate.message_gate_proj.weight"),
    (r"\.attn\.", ".self_attn."),
    (r"\.attn_sconv\.", ".post_attention_convolution."),
    (r"\.mlp_sconv\.", ".post_mlp_convolution."),
    (r"sconv\.weight$", "sconv.conv1d.weight"),
    (r"convolution\.weight$", "convolution.conv1d.weight"),
    (r"sconv\.static_w$", "sconv.static_weight"),
    (r"sconv\.weight_proj$", "sconv.weight_proj.weight"),
    (r"\.mlp_norm\.", ".post_attention_layernorm."),
    (r"\.attn_norm\.", ".input_layernorm."),
    (r"\.(q|k|v)_input_norm\.", r".\1_input_layernorm."),
    (r"\.mlp\.gate\.bias$", ".mlp.gate.e_score_correction_bias"),
    (r"^model\.visual\.backbone\.ln_pre\.", "model.vision_tower.pre_layernorm."),
    (r"^model\.visual\.backbone\.", "model.vision_tower."),
    (r"^model\.visual\.proj_in\.", "model.vision_tower.merger.linear_1."),
    (r"^model\.visual\.proj_out\.", "model.vision_tower.merger.linear_2."),
    (r"embeddings\.position_embedding$", "embeddings.position_embedding.weight"),
    (r"(vision_tower\.layers\.\d+)\.ln_1\.", r"\1.layernorm_before."),
    (r"(vision_tower\.layers\.\d+)\.ln_2\.", r"\1.layernorm_after."),
    (r"(vision_tower\.layers\.\d+)\.mlp\.c_fc\.", r"\1.mlp.fc1."),
    (r"(vision_tower\.layers\.\d+)\.mlp\.c_proj\.", r"\1.mlp.fc2."),
    (r"(vision_tower\.layers\.\d+)\.ls_(\d)\.gamma$", r"\1.lambda_\2"),
)
MLX_LM_WIDENED = (".mlp.gate.weight", ".forget_gate_proj.weight", ".message_gate_proj.weight")
RELEASE_EXPERT = re.compile(r"(.+\.mlp\.experts)\.(w13|w2)_weight(\w*)")
# What mlx_lm convert -q quantizes, by the conversion's names: every Linear and Embedding of
# the text model but the experts, the router and the message gates.
MLX_LM_DENSE = re.compile(
    r"lm_head|model\.language_model\.(embed_tokens"
    r"|layers\.\d+\.self_attn\.(\w+_proj|[kv]_sconv\.weight_proj))"
)
# What oQ quantizes beside the experts: the embedding, the unembedding and the stacks.
OQ_DENSE = re.compile(r"lm_head|model\.embed|model\.layers\.\d+\.attn\.(in|q|k|v|o)_proj")
OQ_GATE_INPUTS = ("attn", "k", "v", "mlp")
Layout = Literal["mlx-lm", "oq"]
# The release's two expert projections (gate|up, down), and where each converter keeps them
# under a layer.
RELEASE_PROJECTIONS = ("w13", "w2")
EXPERT_MODULES = {
    "mlx-lm": (f"{MLX_LM_TEXT}layers.{{}}.mlp.experts.", ("gate_up_proj", "down_proj")),
    "oq": ("model.layers.{}.mlp.experts.", RELEASE_PROJECTIONS),
}


def message_queries(weights: dict[str, mx.array]) -> mx.array:
    """The release's message queries [loop layers, 4, hidden]: a layer's query, key, value and
    MLP rows."""
    hidden = weights[f"{LLM}embed_norm.weight"].shape[0]
    query_mlp = weights[f"{LLM}middle_cycle_cross_pass_queries"].reshape(-1, 2, hidden)
    key_value = weights[f"{LLM}middle_cycle_cross_pass_kv_queries"].reshape(-1, 2, hidden)
    return mx.concatenate([query_mlp[:, :1], key_value, query_mlp[:, 1:]], axis=1)


def expert_module(tensors: dict[str, mx.array]) -> dict[str, mx.array]:
    """One release expert projection (its tensors by their suffix after _weight) as a module
    with MLX's leaves: the packed words viewed as uint32 and the nvfp4 global scale MLX's."""
    is_packed = "_scale" in tensors
    out = {"weight": tensors[""].view(mx.uint32) if is_packed else tensors[""]}
    if is_packed:
        out["scales"] = tensors["_scale"]
    if "_amax" in tensors:
        scale = NVFP4_GLOBAL_SCALE / tensors["_outer_scale_denominator"].astype(mx.float32)
        out["global_scale"] = tensors["_amax"].astype(mx.float32) * scale
    return out


def mlx_lm_converted(weights: dict[str, mx.array]) -> dict[str, mx.array]:
    """Release tensors, the text model's and a tower's, as mlx-lm's sanitize stores them."""
    out: dict[str, mx.array] = {}
    experts: dict[str, dict[str, mx.array]] = {}
    for key, tensor in weights.items():
        attention_query = re.fullmatch(r"model\.llm\.attn_res\.attn_queries\.(\d+)", key)
        expert = RELEASE_EXPERT.fullmatch(key)
        if "cross_pass" in key:
            continue
        elif attention_query is not None:
            # Layer 0 has no attention input, so query i is layer i + 1's.
            layer_id = int(attention_query.group(1)) + 1
            out[f"{MLX_LM_TEXT}layers.{layer_id}.attention_input.query"] = tensor
        elif expert is not None:
            projection = "gate_up_proj" if expert.group(2) == "w13" else "down_proj"
            module = f"{MLX_LM_TEXT}{expert.group(1).removeprefix(LLM)}.{projection}"
            experts.setdefault(module, {})[expert.group(3)] = tensor
        else:
            name = key
            for pattern, replacement in MLX_LM_RENAMES:
                name = re.sub(pattern, replacement, name)
            if name.endswith("conv1d.weight"):
                tensor = tensor.swapaxes(1, 2)
            elif name.endswith(MLX_LM_WIDENED):
                tensor = tensor.astype(mx.float32)
            out[name] = tensor
    for module, tensors in experts.items():
        out |= {f"{module}.{leaf}": tensor for leaf, tensor in expert_module(tensors).items()}
    out[f"{MLX_LM_TEXT}message_input.query"] = message_queries(weights)
    return out


def oq_layer(layer: dict[str, mx.array], is_sliding: bool) -> dict[str, mx.array]:
    """One release layer (its tensors by their names under the layer) as oMLX's loader stores
    it, the experts aside."""
    out: dict[str, mx.array] = {}

    def stack(names: tuple[str, ...]) -> mx.array:
        return mx.concatenate([layer[f"attn.{name}.weight"] for name in names], axis=0)

    if is_sliding:
        names = ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "attn_sink_proj")
        out["attn.in_proj.weight"] = stack(names)
        for name in ("k", "v"):
            taps = layer[f"attn.{name}_sconv.weight"]
            out[f"attn.{name}_conv"] = taps.reshape(-1, taps.shape[-1])
        out["attn_norm.weight"] = layer["attn_norm.weight"]
    else:
        out["attn.q_proj.weight"] = stack(("wq_du", "wr_du", "gate_attn", "attn_sink_proj"))
        for name in ("k", "v"):
            rows = [layer[f"attn.w{name}_dv.weight"], layer[f"attn.{name}_sconv.weight_proj"]]
            out[f"attn.{name}_proj.weight"] = mx.concatenate(rows, axis=0)
            out[f"attn.{name}_static"] = layer[f"attn.{name}_sconv.static_w"]
        for name in ("q", "k", "v"):
            out[f"{name}_input_norm.weight"] = layer[f"{name}_input_norm.weight"]
    out["attn.o_proj.weight"] = layer["attn.wo_ud.weight"]
    out["attn.q_scale"] = layer["attn.q_l2_clip.scale"]
    out["attn.r_scale"] = layer["attn.rel_l2_clip.scale"]
    out["attn.rel_proj"] = layer["attn.rel_logits_proj.proj"]
    for name in ("attn", "mlp"):
        taps = layer[f"{name}_sconv.weight"]
        out[f"{name}_conv"] = taps.reshape(-1, taps.shape[-1])
    out["mlp_norm.weight"] = layer["mlp_norm.weight"]
    out["mlp.router_weight"] = layer["mlp.gate.weight"].astype(mx.float32)
    out["mlp.router_bias"] = layer["mlp.gate.bias"].astype(mx.float32)
    if "controllers.attn.down_weight" in layer:
        downs, gates = [], []
        for name in OQ_GATE_INPUTS:
            # down [rank, 2 * hidden] as its two halves [2, hidden, rank]; gain and forget
            # [hidden, rank] as one [rank, 2 * hidden] projection.
            down = layer[f"controllers.{name}.down_weight"].astype(mx.float32)
            downs.append(down.reshape(down.shape[0], 2, -1).transpose(1, 2, 0))
            gain = layer[f"controllers.{name}.gain_weight"].astype(mx.float32)
            forget = layer[f"controllers.{name}.forget_weight"].astype(mx.float32)
            gates.append(mx.concatenate([gain.T, forget.T], axis=1))
        out["loop_down"] = mx.stack(downs)
        out["loop_gain_forget"] = mx.stack(gates)
    return out


def oq_converted(weights: dict[str, mx.array]) -> dict[str, mx.array]:
    """Release tensors, the text model's and a tower's, as oMLX's loader stores them."""
    text = text_config(None)
    sliding = set(local_layer_ids(text))
    hidden = weights[f"{LLM}embed_norm.weight"].shape[0]
    out: dict[str, mx.array] = {}
    layers: dict[int, dict[str, mx.array]] = {}
    experts: dict[str, dict[str, mx.array]] = {}
    top = {"embed.weight": "model.embed.weight", "unembed.weight": "lm_head.weight"}
    for key, tensor in weights.items():
        name = key.removeprefix(LLM)
        expert = RELEASE_EXPERT.fullmatch(name)
        if key.startswith("model.visual."):
            out["vision_tower." + key.removeprefix("model.visual.")] = tensor
        elif "cross_pass" in key:
            continue
        elif name in top:
            out[top[name]] = tensor
        elif name in ("embed_norm.weight", "norm.weight"):
            out[f"model.{name}"] = tensor
        elif name.startswith("attn_res.attn_queries."):
            layer_id = int(name.rpartition(".")[2]) + 1
            query = tensor.reshape(-1, hidden).astype(mx.float32)
            out[f"model.layers.{layer_id}.attn_input.query"] = query
        elif name.startswith("attn_res.mlp_queries."):
            query = tensor.reshape(-1, hidden).astype(mx.float32)
            out[f"model.layers.{name.rpartition('.')[2]}.mlp_input.query"] = query
        elif name == "attn_res.output_query":
            out["model.final_input.query"] = tensor.reshape(-1, hidden).astype(mx.float32)
        elif expert is not None:
            module = f"model.{expert.group(1)}.{expert.group(2)}"
            experts.setdefault(module, {})[expert.group(3)] = tensor
        else:
            _, layer_id, leaf = name.split(".", 2)
            layers.setdefault(int(layer_id), {})[leaf] = tensor
    for layer_id, layer in layers.items():
        stored = oq_layer(layer, layer_id in sliding)
        out |= {f"model.layers.{layer_id}.{leaf}": tensor for leaf, tensor in stored.items()}
    for module, tensors in experts.items():
        out |= {f"{module}.{leaf}": tensor for leaf, tensor in expert_module(tensors).items()}
    loop_layers = sorted(
        i for i, layer in layers.items() if "controllers.attn.down_weight" in layer
    )
    for rows, layer_id in zip(message_queries(weights), loop_layers, strict=True):
        out[f"model.layers.{layer_id}.loop_message.query"] = rows.astype(mx.float32)
    return out


CONVERTERS: dict[str, Callable[[dict[str, mx.array]], dict[str, mx.array]]] = {
    "mlx-lm": mlx_lm_converted,
    "oq": oq_converted,
}


def quantize_modules(
    state: dict[str, mx.array], bits: dict[str, int]
) -> tuple[dict[str, mx.array], dict[str, mx.array]]:
    """A conversion's tensors with each module of bits (its weight unquantized in state) in
    affine quantization at that many bits a weight in groups of 64, and those modules' weights
    dequantized: (what the checkpoint stores, what such a module computes with)."""
    stored, dequantized = dict(state), {}
    for module, module_bits in bits.items():
        shape = {"group_size": GROUP_SIZE, "bits": module_bits}
        words, scales, biases = mx.quantize(state[f"{module}.weight"], **shape)
        stored |= {
            f"{module}.weight": words,
            f"{module}.scales": scales,
            f"{module}.biases": biases,
        }
        dequantized[module] = mx.dequantize(words, scales, biases, **shape).astype(mx.float32)
    return stored, dequantized


def unquantized_mxfp8_experts(
    stored: dict[str, mx.array], plain: dict[str, mx.array]
) -> dict[str, mx.array]:
    """The release tensors stored with the mxfp8 layers' experts unquantized again (plain's),
    for a converter to quantize in affine."""
    out = dict(stored)
    for layer_id in MXFP8_LAYERS:
        for projection in RELEASE_PROJECTIONS:
            key = f"{LLM}layers.{layer_id}.mlp.experts.{projection}_weight"
            out[key] = plain[key]
            del out[f"{key}_scale"]
    return out


def quantized_conversion(
    layout: Layout,
    stored: dict[str, mx.array],
    plain: dict[str, mx.array],
    *,
    dense_bits: int | None = None,
    query_bits: int | None = None,
    expert_bits: int | None = None,
    is_bf16: bool = False,
) -> tuple[dict[str, mx.array], dict[str, object] | None, dict[str, mx.array]]:
    """The layout's conversion of the release tensors stored (plain: the same with their
    experts dequantized), of their bf16 form when is_bf16. dense_bits: the affine bits of what
    the converter quantizes beside the experts, the query projection at query_bits when given
    (an OptiQ conversion, which names every module; a plain mlx-lm one names none);
    expert_bits: the mxfp8 layers' experts in affine at that many bits, the section's top (oQ,
    which names the experts it leaves in nvfp4). Returns what the checkpoint stores, its
    quantization section (None: nothing but float blocks) and the release tensors a reference
    of it runs."""

    def dense_module_bits(module: str) -> int:
        assert dense_bits is not None
        is_query = module.endswith("self_attn.q_proj") and query_bits is not None
        return query_bits if is_query and query_bits is not None else dense_bits

    reference = dict(plain if dense_bits is None else quantized_dense(plain, dense_module_bits)[1])
    if expert_bits is not None:
        stored = unquantized_mxfp8_experts(stored, plain)
    state = CONVERTERS[layout](bf16_tensors(stored) if is_bf16 else stored)
    dense = MLX_LM_DENSE if layout == "mlx-lm" else OQ_DENSE
    modules = {key.removesuffix(".weight") for key in state if key.endswith(".weight")}
    bits: dict[str, int] = {}
    if dense_bits is not None:
        bits = {module: dense_module_bits(module) for module in modules if dense.fullmatch(module)}
    named: dict[str, dict[str, object]] = {
        module: {"group_size": GROUP_SIZE, "bits": module_bits, "mode": "affine"}
        for module, module_bits in bits.items()
        if layout == "oq" or query_bits is not None
    }
    prefix, projections = EXPERT_MODULES[layout]
    experts: dict[str, str] = {}
    if expert_bits is not None:
        num_layers = text_config(None)["num_hidden_layers"]
        assert isinstance(num_layers, int)
        for layer_id in range(num_layers):
            for projection, release in zip(projections, RELEASE_PROJECTIONS, strict=True):
                module = f"{prefix.format(layer_id)}{projection}"
                if layer_id in MXFP8_LAYERS:
                    experts[module] = f"{LLM}layers.{layer_id}.mlp.experts.{release}_weight"
                else:
                    named[module] = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
        bits |= dict.fromkeys(experts, expert_bits)
    state, dequantized = quantize_modules(state, bits)
    reference |= {key: dequantized[module] for module, key in experts.items()}
    if not bits:
        return state, None, reference
    top = expert_bits or dense_bits or 4
    return state, {"group_size": GROUP_SIZE, "bits": top, "mode": "affine", **named}, reference


def save_conversion(
    state: dict[str, mx.array],
    path: Path,
    section: dict[str, object] | None,
    config: dict[str, object] | None = None,
    has_processor_config: bool = True,
) -> None:
    """A conversion's tensors in one safetensors file beside its config.json with the
    quantization section, if any; mlx-lm ships no image processor config."""
    config = dict(TINY_INKLING2_CONFIG if config is None else config)
    if section is not None:
        config["quantization"] = section
    mx.save_safetensors(str(path / "model.safetensors"), state, metadata={"format": "mlx"})
    (path / "config.json").write_text(json.dumps(config))
    if "vision_config" in config and has_processor_config:
        (path / "processor_config.json").write_text(json.dumps(TINY_INKLING2_PROCESSOR_CONFIG))
