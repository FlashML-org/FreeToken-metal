"""Inkling 2 vision tower: 20x20 patches embedded linearly plus a bilinearly resampled 32x32
position table, a class token, pre-norm LayerScale blocks with a 2-D rope (interleaved pairs,
a head's first half turned by the patch's column and its second by its row) attending over
the whole image, then every 2x2 block of patches concatenated and projected by a GELU MLP
into the text width: one soft token per 40x40-pixel cell.

Port of FreeToken models/inkling2/vision.py. Divergences: one image per call; the processor
hands over the patches, already cut out of their cells; the position table is resampled as
two matmuls, one per axis, with the taps built on the host; the rope is mx.fast.rope on each
half of a head, a patch's column and row as per-row offsets; the MLP runs in row chunks past
MLP_ROWS patches and the tower is evaluated block by block; no weight streaming.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ftmetal.layers.base import BaseOP
from ftmetal.layers.linear import Linear
from ftmetal.models.loader import (
    config_bool,
    config_dict,
    config_float,
    config_int,
    config_optional_int,
    config_str,
)

RGB_CHANNELS = 3
# 4096 rows x 4096 x bf16 = 32 MiB per MLP temporary while the matmuls still fill the GPU.
MLP_ROWS = 4096
# Rope turns a head's first half by the patch's column and its second half by its row.
NUM_AXES = 2


@dataclass(frozen=True, kw_only=True)
class VisionConfig:
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    # The side of a patch, in pixels.
    patch_size: int
    # Patches per soft token, along each side.
    merge_size: int
    # The side of the square position table.
    posemb_grid_size: int
    layer_norm_eps: float
    rope_theta: float
    projection_hidden_dim: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def patch_dim(self) -> int:
        return RGB_CHANNELS * self.patch_size**2


def intermediate_size(vision_config: dict[str, object]) -> int:
    """The MLP width: the section's own, or its ratio of the hidden size."""
    stored = config_optional_int(vision_config, "intermediate_size")
    if stored is None:
        hidden = config_int(vision_config, "hidden_size", 1024)
        return int(hidden * config_float(vision_config, "mlp_ratio", 4.0))
    else:
        return stored


def parse_vision_config(vision_config: dict[str, object]) -> VisionConfig:
    """The checkpoint's vision_config; another activation, a projector with biases or a video
    tower is refused."""
    activation = config_str(vision_config, "hidden_act", "gelu")
    if activation != "gelu":
        raise ValueError(f"unsupported inkling2 vision activation {activation!r}")
    if config_bool(vision_config, "projector_bias", False):
        raise ValueError("an inkling2 vision projector with biases is not served")
    if config_int(vision_config, "temporal_patch_size", 2) != 2:
        raise ValueError("inkling2 vision towers of another temporal patch size are not served")
    rope_parameters = config_dict(vision_config, "rope_parameters") or {}
    return VisionConfig(
        hidden_size=config_int(vision_config, "hidden_size", 1024),
        intermediate_size=intermediate_size(vision_config),
        num_layers=config_int(vision_config, "num_hidden_layers", 23),
        num_heads=config_int(vision_config, "num_attention_heads", 16),
        patch_size=config_optional_int(vision_config, "native_patch_size")
        or config_int(vision_config, "patch_size", 20),
        merge_size=config_optional_int(vision_config, "adapter_merge_size")
        or config_int(vision_config, "spatial_merge_size", 2),
        posemb_grid_size=config_int(vision_config, "posemb_grid_size", 32),
        layer_norm_eps=config_float(vision_config, "layer_norm_eps", 1e-5),
        rope_theta=config_float(rope_parameters, "rope_theta", 10000.0),
        projection_hidden_dim=config_int(vision_config, "projection_hidden_dim", 4096),
    )


def resample_matrix(size: int, side: int) -> np.ndarray:
    """fp32 [size, side]: the bilinear taps of a size-long axis into a side-long table axis,
    sample centres aligned and no antialiasing (torch's interpolate, align_corners false)."""
    scale = np.float32(side) / np.float32(size)
    source = np.maximum((np.arange(size, dtype=np.float32) + np.float32(0.5)) * scale - 0.5, 0)
    low = np.minimum(source.astype(np.int64), side - 1)
    high = np.minimum(low + 1, side - 1)
    weight = (source - low).astype(np.float32)
    taps = np.zeros((size, side), dtype=np.float32)
    index = np.arange(size)
    taps[index, low] += 1 - weight
    taps[index, high] += weight
    return taps


def cell_major(grid: np.ndarray, rows: int, cols: int, merge: int) -> np.ndarray:
    """A [rows * merge, cols * merge] patch grid flattened cell by cell, each cell's merge x
    merge patches together, cells and their patches in raster order."""
    return grid.reshape(rows, merge, cols, merge).transpose(0, 2, 1, 3).reshape(-1)


def patch_positions(rows: int, cols: int, merge: int) -> np.ndarray:
    """int32 [1 + patches, 2]: each token's (column, row), the class token at (0, 0) and the
    patches from 1, in the cell-major order of the features."""
    row, col = np.meshgrid(np.arange(rows * merge), np.arange(cols * merge), indexing="ij")
    patches = np.stack(
        [cell_major(col, rows, cols, merge), cell_major(row, rows, cols, merge)], axis=-1
    )
    return np.concatenate([np.zeros((1, NUM_AXES), dtype=np.int64), patches + 1]).astype(np.int32)


def rotate_axes(x: mx.array, positions: mx.array, base: float) -> mx.array:
    """x [P, heads, D]: the interleaved pairs of each head's first half turned by its patch's
    column, those of the second half by its row; positions int32 [P, 2] as (column, row)."""
    half = x.shape[-1] // 2
    rows = x[:, :, None]
    first = mx.fast.rope(
        rows[..., :half], half, traditional=True, base=base, scale=1.0, offset=positions[:, 0]
    )
    second = mx.fast.rope(
        rows[..., half:], half, traditional=True, base=base, scale=1.0, offset=positions[:, 1]
    )
    return mx.concatenate([first, second], axis=-1)[:, :, 0]


@partial(mx.compile, shapeless=True)
def gelu_erf(x: mx.array) -> mx.array:
    """Exact gelu in fp32, rounded once to the input dtype."""
    return nn.gelu(x.astype(mx.float32)).astype(x.dtype)


class Inkling2VisionLayerNorm(BaseOP):
    def __init__(self, size: int, eps: float, *, dtype: mx.Dtype) -> None:
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((size,), dtype=dtype)
        self.bias = mx.zeros((size,), dtype=dtype)

    def forward(self, x: mx.array) -> mx.array:
        return mx.fast.layer_norm(x, self.weight, self.bias, self.eps)


class Inkling2VisionBlock(BaseOP):
    """A pre-norm ViT block, each sublayer's output scaled per channel before the residual
    add; the attention is bidirectional over the image's tokens."""

    def __init__(self, vision: VisionConfig, *, dtype: mx.Dtype) -> None:
        super().__init__()
        hidden = vision.hidden_size
        self.num_heads = vision.num_heads
        self.head_dim = vision.head_dim
        self.rope_theta = vision.rope_theta
        self.layernorm_before = Inkling2VisionLayerNorm(hidden, vision.layer_norm_eps, dtype=dtype)
        self.layernorm_after = Inkling2VisionLayerNorm(hidden, vision.layer_norm_eps, dtype=dtype)
        self.qkv = Linear(hidden, 3 * hidden, has_bias=True, dtype=dtype)
        self.out_proj = Linear(hidden, hidden, has_bias=True, dtype=dtype)
        self.fc1 = Linear(hidden, vision.intermediate_size, has_bias=True, dtype=dtype)
        self.fc2 = Linear(vision.intermediate_size, hidden, has_bias=True, dtype=dtype)
        self.lambda_1 = mx.ones((hidden,), dtype=dtype)
        self.lambda_2 = mx.ones((hidden,), dtype=dtype)

    def attention(self, x: mx.array, positions: mx.array) -> mx.array:
        num_tokens = x.shape[0]
        qkv = self.qkv.forward(x).reshape(num_tokens, 3, self.num_heads, self.head_dim)
        q = rotate_axes(qkv[:, 0], positions, self.rope_theta)
        k = rotate_axes(qkv[:, 1], positions, self.rope_theta)
        out = mx.fast.scaled_dot_product_attention(
            q.transpose(1, 0, 2)[None],
            k.transpose(1, 0, 2)[None],
            qkv[:, 2].transpose(1, 0, 2)[None],
            scale=self.head_dim**-0.5,
        )
        return self.out_proj.forward(out[0].transpose(1, 0, 2).reshape(num_tokens, -1))

    def mlp(self, x: mx.array) -> mx.array:
        if x.shape[0] <= MLP_ROWS:
            return self.fc2.forward(gelu_erf(self.fc1.forward(x)))
        else:
            # Evaluated chunk by chunk: a lazy graph would run every chunk's fc1 first.
            parts: list[mx.array] = []
            for start in range(0, x.shape[0], MLP_ROWS):
                rows = x[start : start + MLP_ROWS]
                parts.append(self.fc2.forward(gelu_erf(self.fc1.forward(rows))))
                mx.eval(parts[-1])
            return mx.concatenate(parts)

    def forward(self, x: mx.array, positions: mx.array) -> mx.array:
        x = x + self.lambda_1 * self.attention(self.layernorm_before.forward(x), positions)
        return x + self.lambda_2 * self.mlp(self.layernorm_after.forward(x))


class Inkling2VisionModel(BaseOP):
    """One image's patches -> its soft tokens [rows * cols, text hidden], in the tower dtype."""

    def __init__(self, vision: VisionConfig, text_hidden_size: int, *, dtype: mx.Dtype) -> None:
        super().__init__()
        assert vision.head_dim % (2 * NUM_AXES) == 0, "each axis turns whole pairs of a half"
        hidden = vision.hidden_size
        self.merge_size = vision.merge_size
        self.grid_side = vision.posemb_grid_size
        self.patch_dim = vision.patch_dim
        self.patch_embedding = Linear(vision.patch_dim, hidden, dtype=dtype)
        self.position_embedding = mx.zeros((vision.posemb_grid_size**2, hidden), dtype=dtype)
        self.class_embedding = mx.zeros((hidden,), dtype=dtype)
        self.cls_position_embedding = mx.zeros((hidden,), dtype=dtype)
        self.pre_layernorm = Inkling2VisionLayerNorm(hidden, vision.layer_norm_eps, dtype=dtype)
        self.layers = [Inkling2VisionBlock(vision, dtype=dtype) for _ in range(vision.num_layers)]
        self.merger_in = Linear(
            vision.merge_size**2 * hidden, vision.projection_hidden_dim, dtype=dtype
        )
        self.merger_out = Linear(vision.projection_hidden_dim, text_hidden_size, dtype=dtype)

    def position_rows(self, rows: int, cols: int) -> mx.array:
        """fp32 [patches, hidden]: the position table resampled to the image's patch grid, one
        axis at a time, in the cell-major order of the features."""
        merge, side = self.merge_size, self.grid_side
        height, width = rows * merge, cols * merge
        table = self.position_embedding.astype(mx.float32)
        hidden = table.shape[1]
        by_row = mx.array(resample_matrix(height, side)) @ table.reshape(side, side * hidden)
        grid = mx.array(resample_matrix(width, side)) @ by_row.reshape(height, side, hidden)
        cells = grid.reshape(rows, merge, cols, merge, hidden).transpose(0, 2, 1, 3, 4)
        return cells.reshape(height * width, hidden)

    def forward(self, pixel_values: mx.array, rows: int, cols: int) -> mx.array:
        """pixel_values float32 [rows * cols * merge**2, patch**2 * 3], normalized, the patches
        of each cell together (a patch's pixels row by row, channels last); rows x cols cells."""
        num_cells = rows * cols
        assert pixel_values.shape == (num_cells * self.merge_size**2, self.patch_dim), (
            pixel_values.shape,
            rows,
            cols,
        )
        dtype = self.class_embedding.dtype
        x = self.patch_embedding.forward(pixel_values.astype(dtype))
        x = x + self.position_rows(rows, cols).astype(dtype)
        class_token = (self.class_embedding + self.cls_position_embedding)[None]
        x = self.pre_layernorm.forward(mx.concatenate([class_token, x]))
        positions = mx.array(patch_positions(rows, cols, self.merge_size))
        # One block at a time: the whole tower's lazy graph holds many blocks' activations.
        mx.eval(x)
        for layer in self.layers:
            x = layer.forward(x, positions)
            mx.eval(x)
        cells = x[1:].reshape(num_cells, -1)
        return self.merger_out.forward(gelu_erf(self.merger_in.forward(cells)))


__all__ = [
    "MLP_ROWS",
    "Inkling2VisionModel",
    "VisionConfig",
    "intermediate_size",
    "parse_vision_config",
    "patch_positions",
    "resample_matrix",
]
