"""The tiny Inkling 2 checkpoint as an mlx-vlm conversion (mlx_vlm convert).

converted renames the release's tensors as mlx-vlm's Inkling 2 sanitize does (its own code
written out, not the loader's inverse): the text model under language_model.model., the
unembedding under language_model.lm_head, the tower under vision_tower., an expert's gate and
up rows taken apart into two contiguous tensors, the message queries joined. quantized_dense
also stores what convert -q quantizes (the attention projections, a global layer's tap
projections, the embedding and the unembedding) in affine quantization, and gives the config's
quantization section in the conversion's form: nvfp4 at the top, every quantized module under
its own name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx

from tiny_inkling2_model import LLM, TINY_INKLING2_CONFIG, TINY_INKLING2_PROCESSOR_CONFIG

TEXT = "language_model.model."
GROUP_SIZE = 64
ATTENTION_NAMES = {
    "wq_du": "q_proj",
    "wk_dv": "k_proj",
    "wv_dv": "v_proj",
    "wr_du": "r_proj",
    "wo_ud": "o_proj",
    "gate_attn": "gate_proj",
    "attn_sink_proj": "sink_proj",
}
ATTENTION_LEAVES = {
    "q_l2_clip.scale": "q_scale",
    "rel_l2_clip.scale": "rel_scale",
    "rel_logits_proj.proj": "rel_proj",
}
NORMS = {
    "attn_norm": "input_layernorm",
    "mlp_norm": "post_attention_layernorm",
    "q_input_norm": "q_input_layernorm",
    "k_input_norm": "k_input_layernorm",
    "v_input_norm": "v_input_layernorm",
}
TOWER_NAMES = {
    "ln_pre.": "pre_layernorm.",
    ".ln_1.": ".layernorm_before.",
    ".ln_2.": ".layernorm_after.",
    ".ls_1.gamma": ".lambda_1",
    ".ls_2.gamma": ".lambda_2",
    ".mlp.c_fc.": ".mlp.fc1.",
    ".mlp.c_proj.": ".mlp.fc2.",
}
# What convert -q quantizes, by the conversion's names: every Linear and Embedding of the text
# model but the experts.
DENSE = re.compile(
    r"language_model\.(lm_head|model\.embed_tokens"
    r"|model\.layers\.\d+\.self_attn\.(\w+_proj|[kv]_sconv\.weight_proj))"
)


def layer_leaf(leaf: str, tensor: mx.array) -> tuple[str, mx.array]:
    """A release layer tensor under the conversion's name; a convolution's taps [channels, 1,
    kernel] become MLX's [channels, kernel, 1]."""
    if leaf.startswith("attn."):
        name, _, rest = leaf.removeprefix("attn.").partition(".")
        renamed = ATTENTION_NAMES.get(name, name) + (f".{rest}" if rest else "")
        renamed = ATTENTION_LEAVES.get(renamed, renamed)
        if renamed in ("k_sconv.weight", "v_sconv.weight"):
            return f"self_attn.{renamed.replace('.weight', '.conv.weight')}", tensor.transpose(
                0, 2, 1
            )
        renamed = renamed.replace(".static_w", ".static_weight")
        if renamed.endswith(".weight_proj"):
            renamed += ".weight"
        return f"self_attn.{renamed}", tensor
    elif leaf in ("attn_sconv.weight", "mlp_sconv.weight"):
        return leaf.replace(".weight", ".conv.weight"), tensor.transpose(0, 2, 1)
    elif leaf == "mlp.gate.weight":
        return "mlp.gate_weight", tensor
    elif leaf == "mlp.gate.bias":
        return "mlp.e_score_correction_bias", tensor
    else:
        name, _, rest = leaf.partition(".")
        return f"{NORMS.get(name, name)}.{rest}", tensor


def expert_leaves(tensors: dict[str, mx.array]) -> dict[str, mx.array]:
    """One layer's release expert tensors (by their name after mlp.experts.) as the
    conversion's, under mlp.switch_mlp."""
    out: dict[str, mx.array] = {}
    for name, projections in (
        ("w13_weight", ("gate_proj", "up_proj")),
        ("w2_weight", ("down_proj",)),
    ):
        weight = tensors[name]
        is_packed = f"{name}_scale" in tensors
        values = {"weight": weight.view(mx.uint32) if is_packed else weight}
        if is_packed:
            values["scales"] = tensors[f"{name}_scale"]
        if f"{name}_amax" in tensors:
            scale = tensors[f"{name}_amax"] / tensors[f"{name}_outer_scale_denominator"]
            values["weight_scale_2"] = scale
        for leaf, value in values.items():
            if len(projections) == 2 and leaf != "weight_scale_2":
                # Rows 2i and 2i + 1 are gate row i and up row i.
                rows = value.reshape(value.shape[0], -1, 2, value.shape[-1])
                parts: tuple[mx.array, ...] = (rows[:, :, 0], rows[:, :, 1])
            else:
                parts = (value,) * len(projections)
            for projection, part in zip(projections, parts, strict=True):
                out[f"{projection}.{leaf}"] = mx.contiguous(part)
    return out


def renamed(key: str, tensor: mx.array) -> tuple[str, mx.array] | None:
    """A release tensor under the conversion's name; None for the experts' and the message
    queries', which the conversion splits and joins."""
    if key.startswith(f"{LLM}layers."):
        layer, _, leaf = key.removeprefix(f"{LLM}layers.").partition(".")
        if leaf.startswith("mlp.experts."):
            return None
        name, value = layer_leaf(leaf, tensor)
        return f"{TEXT}layers.{layer}.{name}", value
    elif key.startswith(f"{LLM}attn_res."):
        leaf = key.removeprefix(f"{LLM}attn_res.")
        if leaf == "output_query":
            return f"{TEXT}final_input.query", tensor
        kind, _, index = leaf.partition(".")
        # The attention input queries start at layer 1.
        is_attention = kind == "attn_queries"
        module = "attention_input" if is_attention else "mlp_input"
        return f"{TEXT}layers.{int(index) + is_attention}.{module}.query", tensor
    elif key == f"{LLM}unembed.weight":
        return "language_model.lm_head.weight", tensor
    elif "cross_pass" in key:
        return None
    elif key.startswith(LLM):
        return TEXT + key.removeprefix(LLM).replace("embed.weight", "embed_tokens.weight"), tensor
    else:
        leaf = key.removeprefix("model.visual.").removeprefix("backbone.")
        assert leaf != key, key
        for release, mlx_vlm in TOWER_NAMES.items():
            leaf = leaf.replace(release, mlx_vlm)
        return f"vision_tower.{leaf}", tensor


def converted(weights: dict[str, mx.array]) -> dict[str, mx.array]:
    """Release tensors, the text model's and a tower's, under the conversion's names."""
    out: dict[str, mx.array] = {}
    experts: dict[str, dict[str, mx.array]] = {}
    for key, tensor in weights.items():
        moved = renamed(key, tensor)
        if moved is not None:
            out[moved[0]] = moved[1]
        elif "cross_pass" not in key:
            layer, _, leaf = key.removeprefix(f"{LLM}layers.").partition(".mlp.experts.")
            experts.setdefault(layer, {})[leaf] = tensor
    for layer, tensors in experts.items():
        for leaf, tensor in expert_leaves(tensors).items():
            out[f"{TEXT}layers.{layer}.mlp.switch_mlp.{leaf}"] = tensor
    hidden = weights[f"{LLM}embed_norm.weight"].shape[0]
    query_mlp = weights[f"{LLM}middle_cycle_cross_pass_queries"].reshape(-1, 2, hidden)
    key_value = weights[f"{LLM}middle_cycle_cross_pass_kv_queries"].reshape(-1, 2, hidden)
    out[f"{TEXT}message_queries"] = mx.concatenate(
        [query_mlp[:, :1], key_value, query_mlp[:, 1:]], axis=1
    )
    return out


def quantized_dense(
    weights: dict[str, mx.array], bits: Callable[[str], int]
) -> tuple[dict[str, mx.array], dict[str, mx.array]]:
    """Release tensors as a conversion that stores what convert -q quantizes in affine
    quantization, bits(module) bits a weight in groups of 64, and the release tensors with
    those weights dequantized: (what the checkpoint stores, what the reference runs)."""
    stored, dequantized = converted(weights), dict(weights)
    for key, weight in weights.items():
        moved = renamed(key, weight)
        if moved is None or not moved[0].endswith(".weight"):
            continue
        module = moved[0].removesuffix(".weight")
        if DENSE.fullmatch(module) is None:
            continue
        shape = {"group_size": GROUP_SIZE, "bits": bits(module)}
        words, scales, biases = mx.quantize(weight, **shape)
        stored |= {moved[0]: words, f"{module}.scales": scales, f"{module}.biases": biases}
        dequantized[key] = mx.dequantize(words, scales, biases, **shape).astype(mx.float32)
    return stored, dequantized


def quantization(state: dict[str, mx.array], bits: Callable[[str], int]) -> dict[str, object]:
    """The quantization section convert writes for a conversion's tensors: nvfp4 at the top,
    then each quantized module, the experts in the float blocks they keep (mxfp8 without a
    global scale) and the others affine at bits(module)."""
    section: dict[str, object] = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
    for key in state:
        module = key.removesuffix(".scales")
        if module == key:
            continue
        elif f"{module}.biases" in state:
            section[module] = {"group_size": GROUP_SIZE, "bits": bits(module), "mode": "affine"}
        elif f"{module}.weight_scale_2" in state:
            section[module] = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
        else:
            section[module] = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
    return section


def save_conversion(
    state: dict[str, mx.array],
    path: Path,
    config: dict[str, object] | None = None,
    bits: Callable[[str], int] = lambda module: 4,
) -> None:
    """A conversion's tensors in one safetensors file beside its config.json, which names the
    quantized modules, if any, in both of the sections convert writes."""
    config = dict(TINY_INKLING2_CONFIG if config is None else config)
    if any(key.endswith(".scales") for key in state):
        section = quantization(state, bits)
        config |= {"quantization": section, "quantization_config": section}
    mx.save_safetensors(str(path / "model.safetensors"), state, metadata={"format": "mlx"})
    (path / "config.json").write_text(json.dumps(config))
    if "vision_config" in config:
        (path / "processor_config.json").write_text(json.dumps(TINY_INKLING2_PROCESSOR_CONFIG))
