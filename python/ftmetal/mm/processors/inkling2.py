"""Inkling 2 image processor: no resize; the image is padded to whole 40x40-pixel cells, every
cell becomes one soft token and the template's one placeholder expands to rows x cols of them.

Port of FreeToken mm/processors/inkling2.py, which reproduces the checkpoint's
Inkling2ImageProcessor: transparent pixels blended onto a gray checkerboard of 8-pixel
squares, the bottom and right padded with -1 on the 0-255 scale, rescaled and normalized, cut
into cells in raster order. Divergences: the blend runs (FreeToken's driver converts to RGB
before its processor sees the alpha channel); the pixel constants come from the checkpoint's
processor config, or are the release's where a conversion ships none (mlx-lm's); the feature
is the float32 patches of each cell, as the tower's patch
embedding reads them, which the tower rounds to its dtype; --image-max-tokens defaults to
4096 (FreeToken: no limit), a 2560x2560 image.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from ftmetal.mm import mm_pad_value
from ftmetal.mm.config import MultimodalConfig
from ftmetal.mm.item import MMItem
from ftmetal.mm.processor import (
    RGB_CHANNELS,
    MMProcessor,
    PromptReplacement,
    channel_vector,
    content_hash,
    read_processor_config,
)
from ftmetal.models.loader import (
    config_bool,
    config_dict,
    config_float,
    config_int,
    config_optional_int,
)

PROCESSOR_CONFIG_FILE = "processor_config.json"
# The release's image token, <|unused_200054|>; its config.json names none.
IMAGE_TOKEN_ID = 200054
# The release's image processor section, for a checkpoint without the file.
RELEASE_IMAGE_PROCESSOR: dict[str, object] = {
    "do_normalize": True,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "rescale_factor": 1 / 255,
}
# What the pad pixels hold on the 0-255 scale, before the rescale.
PAD_VALUE = -1.0
# The checkerboard transparent pixels are blended onto: its square's side and its two grays.
CHECKER_SIDE = 8
CHECKER_GRAYS = (204, 153)


class Inkling2MMProcessor(MMProcessor):
    default_image_max_tokens = 4096

    def __init__(self, config: dict[str, object], model_path: str, mm: MultimodalConfig) -> None:
        self.image_token_id = config_optional_int(config, "image_token_id") or IMAGE_TOKEN_ID
        self.placeholder = [self.image_token_id]
        vision_config = config_dict(config, "vision_config")
        assert vision_config is not None, "an inkling2 image processor needs a vision_config"
        self.patch_size = config_optional_int(vision_config, "native_patch_size") or config_int(
            vision_config, "patch_size", 20
        )
        self.merge_size = config_optional_int(vision_config, "adapter_merge_size") or config_int(
            vision_config, "spatial_merge_size", 2
        )
        self.cell = self.patch_size * self.merge_size

        if (Path(model_path) / PROCESSOR_CONFIG_FILE).is_file():
            processor_config = read_processor_config(model_path, PROCESSOR_CONFIG_FILE)
            image_processor = config_dict(processor_config, "image_processor")
            assert image_processor is not None, f"{PROCESSOR_CONFIG_FILE} has no image_processor"
        else:
            image_processor = RELEASE_IMAGE_PROCESSOR
        size = config_dict(image_processor, "size") or {}
        stored = (config_int(size, "height", self.cell), config_int(size, "width", self.cell))
        if stored != (self.cell, self.cell):
            raise ValueError(
                f"{PROCESSOR_CONFIG_FILE} cuts {stored[0]}x{stored[1]} cells but the tower "
                f"merges {self.cell}x{self.cell} ones"
            )
        self.rescale_factor = np.float32(config_float(image_processor, "rescale_factor", 1 / 255))
        self.normalization = (
            (
                channel_vector(image_processor, "image_mean").reshape(RGB_CHANNELS),
                channel_vector(image_processor, "image_std").reshape(RGB_CHANNELS),
            )
            if config_bool(image_processor, "do_normalize", True)
            else None
        )
        # No image is scaled up, so a lower bound has no effect.
        self.max_tokens = mm.image_max_tokens

    def to_rgb(self, image: Image.Image) -> Image.Image:
        """image in RGB, its transparent pixels blended onto the gray checkerboard."""
        if not image.has_transparency_data:
            return image.convert("RGB")
        image = image.convert("RGBA")
        if image.getextrema()[3][0] == 255:
            # Opaque throughout (a screenshot saved with an alpha channel): the blend is the image.
            return image.convert("RGB")
        else:
            # uint16 holds every term: color * alpha + gray * (255 - alpha) + 127 <= 65152.
            rgba = np.asarray(image, dtype=np.uint16)
            height, width = rgba.shape[:2]
            rows = (np.arange(height) // CHECKER_SIDE % 2).astype(np.uint8)
            cols = (np.arange(width) // CHECKER_SIDE % 2).astype(np.uint8)
            board = np.array(CHECKER_GRAYS, np.uint16)[rows[:, None] ^ cols[None, :]][..., None]
            alpha = rgba[..., 3:]
            rgb = (rgba[..., :3] * alpha + board * (255 - alpha) + 127) // 255
            return Image.fromarray(rgb.astype(np.uint8), "RGB")

    def grid(self, width: int, height: int) -> tuple[int, int]:
        """(rows, cols) of the cells that cover the image."""
        return math.ceil(height / self.cell), math.ceil(width / self.cell)

    def fit(self, image: Image.Image) -> Image.Image:
        """image, scaled down (aspect kept, bicubic) only when it needs more cells than the
        token budget."""
        rows, cols = self.grid(image.width, image.height)
        if self.max_tokens is None or rows * cols <= self.max_tokens:
            return image
        else:
            scale = math.sqrt(self.max_tokens / (rows * cols))
            while True:
                size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
                rows, cols = self.grid(*size)
                if rows * cols <= self.max_tokens:
                    return image.resize(size, Image.Resampling.BICUBIC)
                scale *= 0.95

    def patches(self, image: Image.Image) -> tuple[np.ndarray, int, int]:
        """(float32 [rows * cols * merge**2, patch**2 * 3], rows, cols): an RGB image's
        normalized patches, each cell's together, a patch's pixels row by row, channels last."""
        rgb = np.asarray(image, dtype=np.float32)
        height, width, _ = rgb.shape
        rows, cols = self.grid(width, height)
        padded = np.full(
            (rows * self.cell, cols * self.cell, RGB_CHANNELS), PAD_VALUE, dtype=np.float32
        )
        padded[:height, :width] = rgb
        pixels = padded * self.rescale_factor
        if self.normalization is not None:
            mean, std = self.normalization
            pixels = (pixels - mean) / std
        merge, patch = self.merge_size, self.patch_size
        cut = pixels.reshape(rows, merge, patch, cols, merge, patch, RGB_CHANNELS)
        feature = cut.transpose(0, 3, 1, 4, 2, 5, 6).reshape(
            rows * cols * merge * merge, patch * patch * RGB_CHANNELS
        )
        return np.ascontiguousarray(feature), rows, cols

    def process(self, images: list[Image.Image]) -> list[MMItem]:
        items: list[MMItem] = []
        for image in images:
            feature, rows, cols = self.patches(self.fit(image))
            item_hash = content_hash(feature, struct.pack("<3i", 1, rows, cols))
            items.append(
                MMItem(
                    modality="image",
                    hash=item_hash,
                    pad_value=mm_pad_value(item_hash),
                    offsets=[],
                    feature=feature,
                    grid_thw=(1, rows, cols),
                )
            )
        return items

    def prompt_replacement(self, item: MMItem) -> PromptReplacement:
        assert item.grid_thw is not None
        _, rows, cols = item.grid_thw
        return PromptReplacement(full=[self.image_token_id] * (rows * cols))

    def dummy_items(self) -> list[MMItem]:
        patches = self.merge_size**2
        return [
            MMItem(
                modality="image",
                hash=0,
                pad_value=0,
                offsets=[(0, 1)],
                feature=np.zeros((patches, RGB_CHANNELS * self.patch_size**2), dtype=np.float32),
                grid_thw=(1, 1, 1),
            )
        ]

    @property
    def max_patches(self) -> int:
        assert self.max_tokens is not None, "get_mm_processor applies the default budget"
        return self.max_tokens * self.merge_size**2


__all__ = ["IMAGE_TOKEN_ID", "Inkling2MMProcessor"]
