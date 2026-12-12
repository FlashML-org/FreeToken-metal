"""Hy4 Flash routed expert checkpoint layout."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from ftmetal.layers.quantization.config import BankSpec
from ftmetal.models.loader import WeightRules, config_dict, config_int, read_model_config
from ftmetal.moe.source import ExpertSource


def load_expert_source(model_path: str) -> tuple[ExpertSource, list[dict[str, BankSpec]]]:
    """Map Hy4 Flash expert shards without loading the resident or Engram weights."""
    config = read_model_config(model_path)
    text = config_dict(config, "text_config")
    quant = config_dict(config, "quantization")
    if config.get("model_type") != "hy_v4_flash" or text is None or quant is None:
        raise ValueError("Expected a quantized Hy4 Flash checkpoint")
    first = config_int(text, "first_k_dense_replace")
    layers = config_int(text, "num_hidden_layers")
    experts = config_int(text, "n_routed_experts")
    latent = config_int(text, "routed_expert_hidden_size")
    intermediate = config_int(text, "moe_intermediate_size")
    if not 0 <= first < layers or not 0 < config_int(text, "num_experts_per_tok") <= experts:
        raise ValueError("Invalid Hy4 Flash expert routing configuration")
    if min(latent, intermediate) <= 0 or latent % 64 or intermediate % 64:
        raise ValueError("Expert widths must be positive multiples of 64")

    state: dict[str, mx.array] = {}
    layouts = []
    for layer in range(first, layers):
        path = Path(model_path) / f"model-experts-L{layer:02}.safetensors"
        tensors = mx.load(str(path))
        prefix = f"model.layers.{layer}.mlp.switch_mlp."
        layout = {}
        for proj in ("down_proj", "gate_proj", "up_proj"):
            settings = config_dict(quant, prefix + proj)
            if settings is None:
                settings = quant
            if (
                settings.get("bits"),
                settings.get("group_size"),
                settings.get("mode", "affine"),
            ) != (4, 64, "affine"):
                raise ValueError(f"{prefix}{proj}: expected affine 4-bit groups of 64")
            rows, cols = (latent, intermediate) if proj == "down_proj" else (intermediate, latent)
            for suffix in ("weight", "scales", "biases"):
                role = f"{proj}.{suffix}"
                key = prefix + role
                packed = suffix == "weight"
                shape = (rows, cols // (8 if packed else 64))
                dtype = mx.uint32 if packed else mx.bfloat16
                tensor = tensors.get(key)
                if tensor is None or tensor.shape != (experts, *shape) or tensor.dtype != dtype:
                    raise ValueError(
                        f"{path}: expected {key} with shape {(experts, *shape)} and dtype {dtype}"
                    )
                state[key] = tensor
                layout[role] = BankSpec(shape=shape, dtype=dtype)
        layouts.append(layout)
    source = ExpertSource(model_path, WeightRules(expert_segment="switch_mlp"), state, {})
    return source, layouts
