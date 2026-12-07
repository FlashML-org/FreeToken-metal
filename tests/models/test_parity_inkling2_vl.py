"""Image prompts through the paged engine on a tiny Inkling 2 with a vision tower, against the
plain reference forward (tiny_inkling2_model.reference_logits) with the image's soft tokens in
its rows after the embedding norm.

Greedy decode must agree token for token on both attention backends whether the prefill is
one chunk or cuts the images (the attention stays causal over an image, so a chunk may end
inside one), whether the image prefix comes from the radix cache or is encoded again, and
with image and text prompts decoding in one replayed batch; a text prompt on the
vision-serving model, and on the same checkpoint served text only, decodes as the reference.
The images are 8 tokens (the window) and 9. The soft tokens come from the engine's own encode,
so nothing here depends on the tower's numerics (tests/models/test_inkling2_vision.py holds
those).
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.mm.config import ENCODER_KINDS, MultimodalConfig
from ftmetal.mm.item import MMItem
from ftmetal.mm.processor import MMResult
from ftmetal.mm.processors.inkling2 import Inkling2MMProcessor
from ftmetal.models.blocks import SupportsMultimodal
from ftmetal.models.loader import read_model_config
from ftmetal.scheduler.scheduler import Scheduler
from tiny_inkling2_conversions import CONVERTERS
from tiny_inkling2_conversions import save_conversion as save_state
from tiny_inkling2_mlx_vlm import converted, save_conversion
from tiny_inkling2_model import (
    EOS_TOKEN_ID,
    IMAGE_TOKEN_ID,
    TINY_INKLING2_VL_CONFIG,
    random_tower_weights,
    random_weights,
    reference_greedy,
    save_checkpoint,
)
from tiny_vl_model import noise_png

STEPS = 8
# (width, height) in pixels; a cell is 4x4, so 8 tokens in 2 rows and 9 in 3.
WIDE, SQUARE = (16, 8), (12, 12)


def build_checkpoint(seed: int, path: Path, conversion: str | None = None) -> dict[str, mx.array]:
    """The text model and a random tower in the release's layout, or as a conversion
    (mlx-vlm, mlx-lm, oq); returns the weights."""
    weights = random_weights(seed) | random_tower_weights(seed)
    if conversion is None:
        save_checkpoint(weights, path, TINY_INKLING2_VL_CONFIG)
    elif conversion == "mlx-vlm":
        save_conversion(converted(weights), path, TINY_INKLING2_VL_CONFIG)
    else:
        # An mlx-lm conversion ships no image processor config.
        state = CONVERTERS[conversion](weights)
        has_processor_config = conversion != "mlx-lm"
        save_state(state, path, None, TINY_INKLING2_VL_CONFIG, has_processor_config)
    return weights


def image_prompt(
    path: Path, texts: list[list[int]], sizes: list[tuple[int, int]], seed: int
) -> MMResult:
    """texts with an image between each two, fresh items every call (a forward frees them)."""
    assert len(texts) == len(sizes) + 1
    ids = list(texts[0])
    for text in texts[1:]:
        ids += [IMAGE_TOKEN_ID, *text]
    images = [noise_png(width, height, seed + i) for i, (width, height) in enumerate(sizes)]
    processor = Inkling2MMProcessor(read_model_config(str(path)), str(path), MultimodalConfig())
    return processor.apply(np.array(ids, dtype=np.int32), images)


def random_texts(seed: int, lengths: tuple[int, ...]) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    return [[int(t) for t in rng.integers(1, EOS_TOKEN_ID, size=n)] for n in lengths]


def reference_vl_greedy(
    weights: dict[str, mx.array], scheduler: Scheduler, prompt: MMResult
) -> list[int]:
    """The reference's greedy tokens, the engine's soft tokens in the image rows."""
    served = scheduler.engine.model
    assert isinstance(served, SupportsMultimodal)
    rows = [row for item in prompt.mm_items for lo, hi in item.offsets for row in range(lo, hi)]
    image_rows = None
    if rows:
        image_rows = (rows, mx.concatenate([served.encode(item) for item in prompt.mm_items]))
    _, tokens = reference_greedy(
        weights, prompt.input_ids.tolist(), STEPS, TINY_INKLING2_VL_CONFIG, image_rows
    )
    return tokens


def make_scheduler(
    path: Path,
    attention_backend: str = "metal",
    max_extend_tokens: int = 256,
    page_size: int = 1,
    mm: MultimodalConfig | None = None,
    max_running_req: int = 3,
) -> Scheduler:
    config = EngineConfig(
        model_path=str(path),
        dtype=mx.float32,
        max_running_req=max_running_req,
        page_size=page_size,
        attention_backend=attention_backend,
        num_page_override=256,
        max_extend_tokens_override=max_extend_tokens,
        mm=MultimodalConfig() if mm is None else mm,
    )
    return Scheduler(config, eos_token_ids={EOS_TOKEN_ID})


def add_prompt(scheduler: Scheduler, uid: int, prompt: MMResult) -> None:
    params = SamplingParams(temperature=0.0, max_tokens=STEPS, ignore_eos=True)
    scheduler.add_request(uid, prompt.input_ids, params, None, prompt.mm_items)


def run_in_steps(
    scheduler: Scheduler,
) -> tuple[list[list[tuple[int, int, int]]], dict[int, list[int]]]:
    """Run to idle a step at a time: every prefill batch's (uid, cached_len, device_len) rows
    and each request's tokens, after checking the caches came out clean."""
    chunks: list[list[tuple[int, int, int]]] = []
    while scheduler.runnable:
        forward_input = scheduler.schedule_next_batch()
        assert forward_input is not None
        batch = forward_input.batch
        if batch.is_prefill:
            chunks.append([(req.uid, req.cached_len, req.device_len) for req in batch.reqs])
        scheduler.process_last_data(scheduler.forward(forward_input))
    tokens: dict[int, list[int]] = {}
    for event in scheduler.take_results():
        tokens.setdefault(event.uid, []).append(event.token)
    if scheduler.engine.encoder_cache is not None:
        assert scheduler.engine.encoder_cache.entries == {}
    assert scheduler.table_manager.available_size == scheduler.config.max_running_req
    scheduler.cache_manager.check_integrity()
    return chunks, tokens


def item_spans(items: list[MMItem]) -> list[list[tuple[int, int]]]:
    return [item.offsets for item in items]


# 7 text tokens, an 8-token image on [7, 15), 9 text, a 9-token image on [24, 33), 5 text.
TEXT_LENGTHS = (7, 9, 5)
# (prefill chunk budget, attention backend): chunks of 12 end inside both images.
CHUNK_CASES = [(256, "mlx"), (256, "metal"), (12, "mlx"), (12, "metal")]
CHUNKS = {256: [(0, 38)], 12: [(0, 12), (12, 24), (24, 36), (36, 38)]}


@pytest.mark.parametrize(("max_extend_tokens", "attention_backend"), CHUNK_CASES)
def test_image_prompt_matches_the_reference_however_it_is_chunked(
    tmp_path: Path, max_extend_tokens: int, attention_backend: str
) -> None:
    weights = build_checkpoint(0, tmp_path)
    texts = random_texts(0, TEXT_LENGTHS)
    prompt = image_prompt(tmp_path, texts, [WIDE, SQUARE], seed=0)
    assert item_spans(prompt.mm_items) == [[(7, 15)], [(24, 33)]]
    scheduler = make_scheduler(tmp_path, attention_backend, max_extend_tokens)
    expected = reference_vl_greedy(weights, scheduler, prompt)
    # The images matter: the same prompt over other pixels decodes otherwise.
    other = image_prompt(tmp_path, texts, [WIDE, SQUARE], seed=50)
    assert reference_vl_greedy(weights, scheduler, other) != expected

    add_prompt(scheduler, 0, image_prompt(tmp_path, texts, [WIDE, SQUARE], seed=0))
    chunks, tokens = run_in_steps(scheduler)
    assert chunks == [[(0, *chunk)] for chunk in CHUNKS[max_extend_tokens]]
    assert tokens == {0: expected}


@pytest.mark.parametrize("conversion", ["mlx-vlm", "mlx-lm", "oq"])
def test_a_conversions_tower_gives_the_release_layouts_tokens(
    tmp_path: Path, conversion: str
) -> None:
    """The tower as each converter stores it: mlx-vlm's names under vision_tower., mlx-lm's
    under model.vision_tower. (and the release's pixel constants, the conversion shipping
    none), the release's under vision_tower. in an oQ one."""
    release, converted_path = tmp_path / "release", tmp_path / "conversion"
    release.mkdir()
    converted_path.mkdir()
    weights = build_checkpoint(1, release)
    build_checkpoint(1, converted_path, conversion)
    texts = random_texts(1, TEXT_LENGTHS)
    runs = []
    for path in (release, converted_path):
        scheduler = make_scheduler(path)
        prompt = image_prompt(path, texts, [WIDE, SQUARE], seed=1)
        expected = reference_vl_greedy(weights, scheduler, prompt)
        add_prompt(scheduler, 0, image_prompt(path, texts, [WIDE, SQUARE], seed=1))
        runs.append(run_in_steps(scheduler)[1])
        assert runs[-1] == {0: expected}
    assert runs[0] == runs[1]


@pytest.mark.parametrize("attention_backend", ["mlx", "metal"])
def test_image_prefix_from_the_radix_cache_matches_a_fresh_encode(
    tmp_path: Path, attention_backend: str
) -> None:
    """The second prompt shares the first one's text and image and differs two tokens after
    the image: its match ends inside the image (page size 4), the image is encoded again for
    its last row, and its tokens are those of a fresh prefill."""
    weights = build_checkpoint(1, tmp_path)
    head, first_tail, second_tail = random_texts(1, (8, 6, 6))
    second_tail[:2] = first_tail[:2]
    prompts = [
        image_prompt(tmp_path, [head, tail], [SQUARE], seed=10)
        for tail in (first_tail, second_tail)
    ]
    assert item_spans(prompts[0].mm_items) == [[(8, 17)]]
    scheduler = make_scheduler(tmp_path, attention_backend, page_size=4)
    expected = [reference_vl_greedy(weights, scheduler, prompt) for prompt in prompts]
    assert expected[0] != expected[1]
    cached_lens = []
    for uid, tail in enumerate((first_tail, second_tail)):
        add_prompt(scheduler, uid, image_prompt(tmp_path, [head, tail], [SQUARE], seed=10))
        chunks, tokens = run_in_steps(scheduler)
        cached_lens.append(chunks[0][0][1])
        assert tokens == {uid: expected[uid]}
    assert cached_lens == [0, 16]


def test_image_and_text_prompts_decode_in_one_replayed_batch(tmp_path: Path) -> None:
    weights = build_checkpoint(2, tmp_path)
    texts = random_texts(2, (5, 4, 6, 11))

    def prompts() -> list[MMResult]:
        return [
            image_prompt(tmp_path, texts[:2], [WIDE], seed=20),
            image_prompt(tmp_path, texts[1:3], [SQUARE], seed=21),
            image_prompt(tmp_path, texts[3:], [], seed=0),
        ]

    scheduler = make_scheduler(tmp_path)
    expected = {
        uid: reference_vl_greedy(weights, scheduler, prompt) for uid, prompt in enumerate(prompts())
    }
    for uid, prompt in enumerate(prompts()):
        add_prompt(scheduler, uid, prompt)
    _, tokens = run_in_steps(scheduler)
    assert tokens == expected


def test_the_checkpoint_served_text_only_builds_no_tower(tmp_path: Path) -> None:
    weights = build_checkpoint(3, tmp_path)
    (text,) = random_texts(3, (13,))
    _, expected = reference_greedy(weights, text, STEPS, TINY_INKLING2_VL_CONFIG)
    text_only = MultimodalConfig(disabled_encoders=frozenset(ENCODER_KINDS))
    scheduler = make_scheduler(tmp_path, mm=text_only)
    assert scheduler.engine.encoder_cache is None
    assert "visual" not in scheduler.engine.model
    add_prompt(scheduler, 0, image_prompt(tmp_path, [text], [], seed=0))
    _, tokens = run_in_steps(scheduler)
    assert tokens == {0: expected}
