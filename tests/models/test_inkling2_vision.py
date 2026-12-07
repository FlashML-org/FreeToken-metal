"""The Inkling 2 vision tower against an fp32 reference on tiny random weights.

The reference is an independent forward of the tower for one image, written apart from the
module: the patches in raster order, the position table resampled corner by corner as
torch's bilinear interpolate does (sample centres aligned), separate query, key and value
projections, the rope as explicit cos / sin of each token's column and row on interleaved
pairs, a softmax over explicit scores, and the cells gathered from the raster at the end. It
reads the release's own tensor names, so the engine side also goes through the layout and
the weight rules. The cases cover grids wider and taller than the position table and smaller
than it, one cell, the bf16 tower and the MLP in row chunks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from ftmetal.models.inkling2 import vision
from ftmetal.models.inkling2.config import parse_config
from ftmetal.models.inkling2.layout import mlx_layout
from ftmetal.models.inkling2.vision import Inkling2VisionModel, parse_vision_config
from ftmetal.models.inkling2.weight import TOWER
from ftmetal.models.loader import apply_rules, config_float, config_int, load_state
from ftmetal.models.register import model_weight_rules
from tiny_inkling2_model import (
    TINY_INKLING2_VISION_CONFIG,
    TINY_INKLING2_VL_CONFIG,
    random_tower_weights,
    random_weights,
)

ARCHITECTURE = "Inkling2LoopForConditionalGeneration"
RELEASE_TOWER = "model.visual."
TEXT_HIDDEN_SIZE = 128
# Worst |error| relative to the largest |expected| value: fp32 differs by summation order,
# bf16 rounds the weights and every activation.
TOLERANCE = {mx.float32: 1e-5, mx.bfloat16: 2**-5}


@dataclass(frozen=True)
class Case:
    # The image's cells; a cell is 2x2 patches and the position table 4x4.
    rows: int
    cols: int
    dtype: mx.Dtype = mx.float32
    # vision.MLP_ROWS for the case; None keeps it.
    mlp_rows: int | None = None

    def __str__(self) -> str:
        label = f"{self.rows}x{self.cols}-" + ("bf16" if self.dtype == mx.bfloat16 else "fp32")
        return label + ("" if self.mlp_rows is None else f"-mlp{self.mlp_rows}")


CASES = [
    # 6x10 patches: the table stretched along both axes, by different factors.
    Case(3, 5),
    # 2x2 patches: the table sampled between its rows.
    Case(1, 1),
    # 12x2 patches: one axis stretched, the other shrunk.
    Case(6, 1),
    Case(3, 5, mx.bfloat16),
    # 61 tokens in MLP chunks of 16, the last one short.
    Case(3, 5, mlp_rows=16),
]


def layer_norm(x: mx.array, weight: mx.array, bias: mx.array, eps: float) -> mx.array:
    centred = x - x.mean(axis=-1, keepdims=True)
    return centred * mx.rsqrt((centred**2).mean(axis=-1, keepdims=True) + eps) * weight + bias


def bilinear_taps(size: int, side: int) -> list[tuple[int, int, float]]:
    """(low, high, weight of high) of each of size samples on a side-long axis."""
    taps = []
    for index in range(size):
        source = max((index + 0.5) * side / size - 0.5, 0.0)
        low = min(int(source), side - 1)
        taps.append((low, min(low + 1, side - 1), source - low))
    return taps


def reference_soft_tokens(
    weights: dict[str, mx.array],
    vision_config: dict[str, object],
    image: np.ndarray,
    rows: int,
    cols: int,
) -> mx.array:
    """image float32 [rows * cell, cols * cell, 3], normalized -> [rows * cols, text hidden]."""
    params = {name: value.astype(mx.float32) for name, value in weights.items()}
    hidden = config_int(vision_config, "hidden_size")
    heads = config_int(vision_config, "num_attention_heads")
    patch = config_int(vision_config, "native_patch_size")
    merge = config_int(vision_config, "adapter_merge_size")
    side = config_int(vision_config, "posemb_grid_size")
    eps = config_float(vision_config, "layer_norm_eps")
    head_dim = hidden // heads
    height, width = rows * merge, cols * merge
    backbone = f"{RELEASE_TOWER}backbone."
    embeddings = f"{backbone}embeddings."

    patches = image.reshape(height, patch, width, patch, 3).transpose(0, 2, 1, 3, 4)
    x = (
        mx.array(patches.reshape(height * width, -1))
        @ params[f"{embeddings}patch_embedding.weight"].T
    )
    table = np.array(params[f"{embeddings}position_embedding"]).reshape(side, side, hidden)
    position = np.zeros((height, width, hidden), dtype=np.float64)
    for row, (row_low, row_high, row_weight) in enumerate(bilinear_taps(height, side)):
        for col, (col_low, col_high, col_weight) in enumerate(bilinear_taps(width, side)):
            top = (1 - col_weight) * table[row_low, col_low] + col_weight * table[row_low, col_high]
            bottom = (1 - col_weight) * table[row_high, col_low] + col_weight * table[
                row_high, col_high
            ]
            position[row, col] = (1 - row_weight) * top + row_weight * bottom
    x = x + mx.array(position.reshape(-1, hidden).astype(np.float32))
    class_token = (
        params[f"{embeddings}class_embedding"] + params[f"{embeddings}cls_position_embedding"]
    )
    x = mx.concatenate([class_token[None], x])
    x = layer_norm(x, params[f"{backbone}ln_pre.weight"], params[f"{backbone}ln_pre.bias"], eps)

    # The class token at (0, 0), the patches from 1; a head's first half turns by the column.
    length = x.shape[0]
    col_of = np.concatenate([[0], np.tile(np.arange(width), height) + 1])
    row_of = np.concatenate([[0], np.repeat(np.arange(height), width) + 1])
    quarter = head_dim // 4
    inverse = 10000.0 ** (-np.arange(quarter) / quarter)
    angles = np.concatenate([col_of[:, None] * inverse, row_of[:, None] * inverse], axis=-1)
    angles = mx.array(np.repeat(angles, 2, axis=-1).astype(np.float32))[:, None]

    def rope(states: mx.array) -> mx.array:
        pairs = states.reshape(length, heads, head_dim // 2, 2)
        turned = mx.stack([-pairs[..., 1], pairs[..., 0]], axis=-1).reshape(states.shape)
        return states * mx.cos(angles) + turned * mx.sin(angles)

    for layer_id in range(config_int(vision_config, "num_hidden_layers")):
        prefix = f"{backbone}layers.{layer_id}."

        def linear(inputs: mx.array, name: str) -> mx.array:
            return inputs @ params[f"{prefix}{name}.weight"].T + params[f"{prefix}{name}.bias"]

        normed = layer_norm(x, params[f"{prefix}ln_1.weight"], params[f"{prefix}ln_1.bias"], eps)
        q = rope(linear(normed, "self_attn.q_proj").reshape(length, heads, head_dim))
        k = rope(linear(normed, "self_attn.k_proj").reshape(length, heads, head_dim))
        v = linear(normed, "self_attn.v_proj").reshape(length, heads, head_dim)
        scores = (q.transpose(1, 0, 2) @ k.transpose(1, 2, 0)) / math.sqrt(head_dim)
        attended = (mx.softmax(scores, axis=-1) @ v.transpose(1, 0, 2)).transpose(1, 0, 2)
        attended = linear(attended.reshape(length, hidden), "self_attn.out_proj")
        x = x + params[f"{prefix}ls_1.gamma"] * attended
        normed = layer_norm(x, params[f"{prefix}ln_2.weight"], params[f"{prefix}ln_2.bias"], eps)
        feed_forward = linear(nn.gelu(linear(normed, "mlp.c_fc")), "mlp.c_proj")
        x = x + params[f"{prefix}ls_2.gamma"] * feed_forward

    raster = x[1:].reshape(rows, merge, cols, merge, hidden).transpose(0, 2, 1, 3, 4)
    cells = raster.reshape(rows * cols, merge * merge * hidden)
    projected = nn.gelu(cells @ params[f"{RELEASE_TOWER}proj_in.weight"].T)
    return projected @ params[f"{RELEASE_TOWER}proj_out.weight"].T


def check_against_reference(case: Case) -> None:
    tower_weights = random_tower_weights(seed=0)
    weights = {name: value.astype(case.dtype) for name, value in tower_weights.items()}
    config = parse_config(TINY_INKLING2_VL_CONFIG)
    assert config.vision_config is not None
    tower = Inkling2VisionModel(
        parse_vision_config(config.vision_config), TEXT_HIDDEN_SIZE, dtype=case.dtype
    )
    # Loaded through the layout and the weight rules, keys, shapes and dtypes strict.
    layout, _ = mlx_layout(random_weights(seed=0) | weights)
    state = apply_rules(layout, model_weight_rules(ARCHITECTURE, config))
    load_state(
        tower, {name.removeprefix(TOWER): state[name] for name in state if name.startswith(TOWER)}
    )

    patch = config_int(TINY_INKLING2_VISION_CONFIG, "native_patch_size")
    merge = config_int(TINY_INKLING2_VISION_CONFIG, "adapter_merge_size")
    rows, cols = case.rows, case.cols
    rng = np.random.default_rng(1)
    image = rng.uniform(-1, 1, (rows * merge * patch, cols * merge * patch, 3)).astype(np.float32)
    # The feature rows: each cell's patches together, a patch's pixels row by row.
    cut = image.reshape(rows, merge, patch, cols, merge, patch, 3).transpose(0, 3, 1, 4, 2, 5, 6)
    feature = cut.reshape(rows * cols * merge * merge, patch * patch * 3)

    out = tower.forward(mx.array(feature), rows, cols)
    # The reference reads the weights the tower holds: bf16 ones after their rounding.
    expected = reference_soft_tokens(weights, TINY_INKLING2_VISION_CONFIG, image, rows, cols)
    assert out.shape == (rows * cols, TEXT_HIDDEN_SIZE) and out.dtype == case.dtype
    error = mx.abs(out.astype(mx.float32) - expected).max()
    assert float(error / mx.abs(expected).max()) < TOLERANCE[case.dtype]


@pytest.mark.parametrize("case", CASES, ids=str)
def test_matches_the_reference_forward(case: Case, monkeypatch: pytest.MonkeyPatch) -> None:
    if case.mlp_rows is not None:
        monkeypatch.setattr(vision, "MLP_ROWS", case.mlp_rows)
    check_against_reference(case)


def test_a_text_only_load_drops_the_tower() -> None:
    weights = random_weights(seed=0) | random_tower_weights(seed=0)
    config = parse_config({**TINY_INKLING2_VL_CONFIG, "vision_config": None})
    layout, _ = mlx_layout(weights)
    assert any(name.startswith(TOWER) for name in layout)
    state = apply_rules(layout, model_weight_rules(ARCHITECTURE, config))
    assert not any(name.startswith(TOWER) for name in state)


REFUSED_VARIANTS = [
    ("hidden_act", "quick_gelu"),
    ("projector_bias", True),
    ("temporal_patch_size", 1),
]


@pytest.mark.parametrize(("key", "value"), REFUSED_VARIANTS)
def test_tower_variants_not_computed_are_refused(key: str, value: object) -> None:
    with pytest.raises(ValueError, match="inkling2 vision"):
        parse_vision_config({**TINY_INKLING2_VISION_CONFIG, key: value})
