"""Hy4 Flash expert layouts and file offsets."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import pytest

from ftmetal.models.hy_v4_flash import load_expert_source


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    config = {
        "model_type": "hy_v4_flash",
        "text_config": dict(
            first_k_dense_replace=1,
            num_hidden_layers=3,
            n_routed_experts=2,
            num_experts_per_tok=1,
            routed_expert_hidden_size=64,
            moe_intermediate_size=128,
        ),
        "quantization": dict(bits=4, group_size=64),
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    for layer in (1, 2):
        state = {}
        for name, rows, cols in (("down", 64, 128), ("gate", 128, 64), ("up", 128, 64)):
            prefix = f"model.layers.{layer}.mlp.switch_mlp.{name}_proj."
            state[prefix + "weight"] = (
                mx.arange(2 * rows * cols // 8, dtype=mx.uint32).reshape(2, rows, cols // 8) + layer
            )
            for suffix in ("biases", "scales"):
                state[prefix + suffix] = mx.ones((2, rows, cols // 64), dtype=mx.bfloat16)
        mx.save_safetensors(str(tmp_path / f"model-experts-L{layer:02}.safetensors"), state)
    return tmp_path


def test_expert_offsets(checkpoint: Path) -> None:
    source, layouts = load_expert_source(str(checkpoint))
    assert source.segment_table(layouts)[1].shape == (2, 9, 2, 2)
    for layer, parts in enumerate(source.parts, 1):
        file, offset = parts["down_proj.weight"][0].locations[1]
        with open(source.files[file], "rb") as shard:
            shard.seek(offset)
            assert int.from_bytes(shard.read(4), "little") == 1024 + layer


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("n_routed_experts", 3, "shape"),
        ("num_experts_per_tok", 3, "routing"),
        ("routed_expert_hidden_size", 65, "widths"),
    ],
)
def test_invalid_config(checkpoint: Path, field: str, value: int, match: str) -> None:
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    config["text_config"][field] = value
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=match):
        load_expert_source(str(checkpoint))


def test_quantization_override(checkpoint: Path) -> None:
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    config["quantization"]["model.layers.2.mlp.switch_mlp.up_proj"] = {"bits": 8, "group_size": 64}
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="up_proj"):
        load_expert_source(str(checkpoint))
