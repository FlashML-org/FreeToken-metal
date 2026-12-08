"""The Inkling 2 image processor at the release's sizes (40x40-pixel cells of 20x20 patches):
the pixels against a cell-by-cell cut written apart from it, the padding, the checkerboard
under transparent pixels, the placeholder's expansion, the token budget and the lookup."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ftmetal.mm import mm_pad_value
from ftmetal.mm.config import ENCODER_KINDS, MultimodalConfig
from ftmetal.mm.processor import get_mm_processor
from ftmetal.mm.processors.inkling2 import IMAGE_TOKEN_ID, Inkling2MMProcessor
from ftmetal.models.loader import read_model_config

CELL, PATCH, MERGE = 40, 20, 2
# What a pad pixel holds: -1 on the 0-255 scale, rescaled and normalized.
PAD = (np.float32(-1.0) * np.float32(1 / 255) - np.float32(0.5)) / np.float32(0.5)
IMAGE_PROCESSOR: dict[str, object] = {
    "do_convert_rgb": True,
    "do_normalize": True,
    "do_rescale": True,
    "image_mean": [0.5, 0.5, 0.5],
    "image_processor_type": "Inkling2ImageProcessor",
    "image_std": [0.5, 0.5, 0.5],
    "rescale_factor": 0.00392156862745098,
    "size": {"height": CELL, "width": CELL},
}


def write_model(model_dir: Path, image_processor: dict[str, object] | None = None) -> None:
    """The release's config.json sections the processor reads and its processor config."""
    config = {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "text_config": {"vocab_size": 200192},
        "vision_config": {"native_patch_size": PATCH, "adapter_merge_size": MERGE},
    }
    (model_dir / "config.json").write_text(json.dumps(config))
    processor_config = {"image_processor": image_processor or IMAGE_PROCESSOR}
    (model_dir / "processor_config.json").write_text(json.dumps(processor_config))


def make_processor(model_dir: Path, mm: MultimodalConfig | None = None) -> Inkling2MMProcessor:
    write_model(model_dir)
    config = read_model_config(str(model_dir))
    return Inkling2MMProcessor(config, str(model_dir), mm or MultimodalConfig())


def png(pixels: np.ndarray, mode: str = "RGB") -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode).save(buffer, format="PNG")
    return buffer.getvalue()


def noise(width: int, height: int, channels: int = 3, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (height, width, channels), dtype=np.uint8)


def normalized(value: int) -> np.float32:
    return (np.float32(value) * np.float32(1 / 255) - np.float32(0.5)) / np.float32(0.5)


def patch_of(feature: np.ndarray, cols: int, row: int, col: int) -> np.ndarray:
    """The [PATCH, PATCH, 3] patch at (row, col) of the image's patch grid."""
    cell = (row // MERGE) * cols + col // MERGE
    index = cell * MERGE * MERGE + (row % MERGE) * MERGE + col % MERGE
    return feature[index].reshape(PATCH, PATCH, 3)


def test_pixels_are_padded_normalized_and_cut_cell_by_cell(tiny_model_dir: Path) -> None:
    """A 97x61 image takes 2x3 cells: every patch is its pixels, the pad below and right."""
    processor = make_processor(tiny_model_dir)
    pixels = noise(97, 61)
    ids = np.array([5, IMAGE_TOKEN_ID, 6], np.int32)
    result = processor.apply(ids, [png(pixels)])
    (item,) = result.mm_items
    assert item.grid_thw == (1, 2, 3) and item.offsets == [(1, 7)]
    assert result.input_ids.tolist() == [5, *[mm_pad_value(item.hash)] * 6, 6]
    assert item.feature is not None and item.feature.dtype == np.float32
    assert item.feature.shape == (6 * MERGE * MERGE, PATCH * PATCH * 3)

    padded = np.full((2 * CELL, 3 * CELL, 3), PAD, dtype=np.float32)
    padded[:61, :97] = (pixels.astype(np.float32) * np.float32(1 / 255) - np.float32(0.5)) / (
        np.float32(0.5)
    )
    for row in range(2 * MERGE):
        for col in range(3 * MERGE):
            expected = padded[row * PATCH : (row + 1) * PATCH, col * PATCH : (col + 1) * PATCH]
            assert np.array_equal(patch_of(item.feature, 3, row, col), expected), (row, col)


def test_transparent_pixels_show_the_checkerboard(tiny_model_dir: Path) -> None:
    """The left half opaque, the right half clear: 8-pixel squares of 204 and 153, the
    lighter one where the square's row and column sum to an even number."""
    processor = make_processor(tiny_model_dir)
    rgba = noise(40, 40, channels=4)
    rgba[:, :20, 3], rgba[:, 20:, 3] = 255, 0
    (item,) = processor.apply(np.array([IMAGE_TOKEN_ID], np.int32), [png(rgba, "RGBA")]).mm_items
    assert item.feature is not None
    left, right = patch_of(item.feature, 1, 0, 0), patch_of(item.feature, 1, 0, 1)
    opaque = (rgba[:20, :20, :3].astype(np.float32) * np.float32(1 / 255) - np.float32(0.5)) / (
        np.float32(0.5)
    )
    assert np.array_equal(left, opaque)
    # The patch's column c is the image's column 20 + c: squares (row // 8, (20 + c) // 8).
    for row, col, gray in ((0, 0, 204), (0, 4, 153), (8, 0, 153), (8, 4, 204), (16, 19, 204)):
        assert np.all(right[row, col] == normalized(gray)), (row, col)


def test_an_opaque_alpha_channel_changes_nothing(tiny_model_dir: Path) -> None:
    processor = make_processor(tiny_model_dir)
    rgba = noise(40, 40, channels=4)
    rgba[..., 3] = 255
    tokens = np.array([IMAGE_TOKEN_ID], np.int32)
    (item,) = processor.apply(tokens, [png(rgba, "RGBA")]).mm_items
    (plain,) = processor.apply(tokens, [png(rgba[..., :3])]).mm_items
    assert item.feature is not None and plain.feature is not None
    assert np.array_equal(item.feature, plain.feature)


def test_a_half_transparent_pixel_blends_rounded_to_nearest(tiny_model_dir: Path) -> None:
    processor = make_processor(tiny_model_dir)
    rgba = np.zeros((40, 40, 4), dtype=np.uint8)
    rgba[..., :3], rgba[..., 3] = (200, 100, 0), 128
    (item,) = processor.apply(np.array([IMAGE_TOKEN_ID], np.int32), [png(rgba, "RGBA")]).mm_items
    assert item.feature is not None
    blended = [(value * 128 + 204 * 127 + 127) // 255 for value in (200, 100, 0)]
    expected = [normalized(value) for value in blended]
    assert patch_of(item.feature, 1, 0, 0)[0, 0].tolist() == expected


def test_a_transposed_image_has_another_hash(tiny_model_dir: Path) -> None:
    processor = make_processor(tiny_model_dir)
    wide = np.full((40, 80, 3), 90, dtype=np.uint8)
    ids = np.array([IMAGE_TOKEN_ID], np.int32)
    (first,) = processor.apply(ids, [png(wide)]).mm_items
    (second,) = processor.apply(ids, [png(wide.transpose(1, 0, 2))]).mm_items
    (again,) = processor.apply(ids, [png(wide)]).mm_items
    assert first.grid_thw == (1, 1, 2) and second.grid_thw == (1, 2, 1)
    assert first.hash == again.hash != second.hash


# (image width, height, --image-max-tokens, the grid it takes): an image within the budget
# keeps its pixels, a larger one is scaled down with its aspect kept.
BUDGET_CASES = [
    (400, 200, None, (5, 10)),
    (400, 200, 50, (5, 10)),
    (400, 200, 6, (2, 3)),
    (40, 4000, 10, (10, 1)),
]


@pytest.mark.parametrize(("width", "height", "max_tokens", "grid"), BUDGET_CASES)
def test_token_budget_scales_a_larger_image_down(
    tiny_model_dir: Path, width: int, height: int, max_tokens: int | None, grid: tuple[int, int]
) -> None:
    mm = MultimodalConfig(image_max_tokens=max_tokens)
    processor = make_processor(tiny_model_dir, mm)
    (item,) = processor.apply(
        np.array([IMAGE_TOKEN_ID], np.int32), [png(noise(width, height))]
    ).mm_items
    assert item.grid_thw == (1, *grid) and item.num_tokens == grid[0] * grid[1]


def test_lookup_applies_the_default_budget(tiny_model_dir: Path) -> None:
    write_model(tiny_model_dir)
    processor = get_mm_processor(str(tiny_model_dir), MultimodalConfig(image_min_tokens=64))
    assert isinstance(processor, Inkling2MMProcessor)
    assert processor.max_tokens == 4096 and processor.max_patches == 4096 * MERGE * MERGE
    # 100x75 cells scale down into the budget, in FreeToken's steps of 5 % once the first
    # estimate's rounded-up grid exceeds it; a small image is not scaled up to the minimum.
    ids = np.array([IMAGE_TOKEN_ID], np.int32)
    (large,) = processor.apply(ids, [png(noise(4000, 3000))]).mm_items
    (small,) = processor.apply(ids, [png(noise(30, 30))]).mm_items
    assert large.grid_thw == (1, 53, 71) and small.num_tokens == 1
    (dummy,) = processor.dummy_items()
    assert dummy.feature is not None and dummy.feature.shape == (MERGE * MERGE, PATCH * PATCH * 3)
    disabled = MultimodalConfig(disabled_encoders=frozenset(ENCODER_KINDS))
    assert get_mm_processor(str(tiny_model_dir), disabled) is None


def test_cells_of_another_size_are_refused(tiny_model_dir: Path) -> None:
    write_model(tiny_model_dir, {**IMAGE_PROCESSOR, "size": {"height": 32, "width": 32}})
    config = read_model_config(str(tiny_model_dir))
    with pytest.raises(ValueError, match="cuts 32x32 cells"):
        Inkling2MMProcessor(config, str(tiny_model_dir), MultimodalConfig())
