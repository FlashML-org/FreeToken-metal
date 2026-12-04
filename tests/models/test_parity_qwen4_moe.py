"""Numeric parity of the paged engine against a plain reference on a tiny Qwen4 MoE.

The model is Qwen3.8-Flash-Next's architecture, served by the same package, so the reference is
its plain forward (tiny_qwen4_model.reference_logits) and test_parity_qwen4_exp.py covers the
machinery case by case. Here what its checkpoints add: the MLX layout and the flat layout (bare
names, folded norms, the inject rows under the down projection's, one n-gram table per head
hashed with derived multipliers, the quantization section naming the modules bare) must give
the reference's prefill logits and greedy tokens, resumed from the prefix cache too.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.layers.quantization.config import AffineScheme, QuantConfig
from ftmetal.models.qwen4_exp.config import mlx_layout_quant
from ftmetal.models.qwen4_exp.model import Qwen4ExpForCausalLM
from ftmetal.models.qwen4_exp.ple import layer_multipliers
from ftmetal.scheduler.scheduler import Scheduler
from tiny_qwen4_model import (
    EOS_TOKEN_ID,
    TINY_QWEN4_CONFIG,
    TINY_QWEN4_WIDE_CONFIG,
    derive_multipliers,
    flat_layout,
    quantize_weights,
    random_weights,
    reference_greedy,
    save_checkpoint,
)

STEPS = 12
ARCHITECTURE = "Qwen4MoeForConditionalGeneration"
# Expert slots of the offload cache: fewer than the tiny model's experts, so it reads some.
OFFLOAD_CACHE_SIZE = 24


def make_scheduler(
    path: Path, attention_backend: str, page_size: int = 4, is_offload: bool = False
) -> Scheduler:
    config = EngineConfig(
        model_path=str(path),
        dtype=mx.float32,
        max_running_req=2,
        page_size=page_size,
        attention_backend=attention_backend,
        num_page_override=1024,
        max_extend_tokens_override=256,
        moe_strategy="offload" if is_offload else "fused",
        moe_cache_size=OFFLOAD_CACHE_SIZE if is_offload else 0,
    )
    scheduler = Scheduler(config, eos_token_ids={127})
    assert isinstance(scheduler.engine.model, Qwen4ExpForCausalLM)
    return scheduler


def make_prompt(seed: int, length: int) -> list[int]:
    prompt = [int(t) for t in np.random.default_rng(seed).integers(1, 120, size=length)]
    # eos ids restart the n-gram hash.
    for position in (3, length // 2, length // 2 + 1):
        prompt[position] = EOS_TOKEN_ID
    return prompt


def build_checkpoint(
    path: Path, seed: int, is_flat: bool, is_quantized: bool
) -> tuple[dict[str, mx.array], dict[str, object]]:
    """Saves a tiny random checkpoint under path; returns the weights the reference runs and
    their config. A quantized one has the widths the one-token kernels take."""
    config = TINY_QWEN4_WIDE_CONFIG if is_quantized else TINY_QWEN4_CONFIG
    weights = random_weights(seed=seed, config=config)
    if is_flat:
        derive_multipliers(weights, config)
    quantization = None
    stored = weights
    if is_quantized:
        stored, weights, quantization = quantize_weights(weights)
    if is_flat:
        stored = flat_layout(stored)
        if quantization is not None:
            quantization = {
                key.removeprefix("language_model."): value for key, value in quantization.items()
            }
    save_checkpoint(stored, path, config, quantization, ARCHITECTURE)
    return weights, config


# (flat layout, quantized, attention backend, prompt length): every query attends every key
# at 12 tokens (the budget is 16 keys); the indexer selects at 40 and 130.
GREEDY_CASES = [
    (False, False, "metal", 40),
    (False, True, "metal", 40),
    (True, False, "mlx", 40),
    (True, False, "metal", 12),
    (True, False, "metal", 130),
    (True, True, "mlx", 40),
    (True, True, "metal", 40),
]


@pytest.mark.parametrize(
    ("is_flat", "is_quantized", "attention_backend", "prompt_len"), GREEDY_CASES
)
def test_greedy_decode_matches_reference(
    tmp_path: Path, is_flat: bool, is_quantized: bool, attention_backend: str, prompt_len: int
) -> None:
    weights, config = build_checkpoint(tmp_path, prompt_len, is_flat, is_quantized)
    prompt = make_prompt(prompt_len, prompt_len)
    _, expected = reference_greedy(weights, prompt, STEPS, config)
    scheduler = make_scheduler(tmp_path, attention_backend)
    params = SamplingParams(temperature=0.0, max_tokens=STEPS, ignore_eos=True)
    assert scheduler.generate(np.array(prompt, dtype=np.int32), params) == expected
    scheduler.cache_manager.check_integrity()


@pytest.mark.parametrize("is_flat", [False, True])
def test_prefill_logits_match_reference(tmp_path: Path, is_flat: bool) -> None:
    weights, config = build_checkpoint(tmp_path, 70, is_flat, is_quantized=False)
    prompt = make_prompt(70, 70)
    expected_logits, _ = reference_greedy(weights, prompt, 1, config)
    scheduler = make_scheduler(tmp_path, "metal")
    scheduler.add_request(0, np.array(prompt, dtype=np.int32), SamplingParams(max_tokens=1))
    forward_input = scheduler.schedule_next_batch()
    assert forward_input is not None
    logits = scheduler.engine.model.forward(forward_input.batch)
    assert mx.allclose(logits[0], expected_logits[-1], atol=1e-4, rtol=1e-4)


def test_flat_layout_next_turn_resumes_from_the_prefix_cache(tmp_path: Path) -> None:
    """The second turn resumes from the first one's finished state: the GDN snapshot with the
    PLE context and conv window, and the QSA keys and index keys of the shared pages."""
    weights, config = build_checkpoint(tmp_path, 9, is_flat=True, is_quantized=False)
    first = make_prompt(9, 150)
    scheduler = make_scheduler(tmp_path, "metal", page_size=1)
    params = SamplingParams(temperature=0.0, max_tokens=STEPS, ignore_eos=True)
    reply = scheduler.generate(np.array(first, dtype=np.int32), params)
    assert reply == reference_greedy(weights, first, STEPS, config)[1]
    second = first + reply + make_prompt(10, 30)
    scheduler.add_request(1, np.array(second, dtype=np.int32), params)
    forward_input = scheduler.schedule_next_batch()
    assert forward_input is not None
    assert forward_input.batch.reqs[0].cached_len >= 150 + STEPS - 1
    data = scheduler.forward(forward_input)
    while scheduler.runnable or data is not None:
        data = scheduler.overlap_loop(data)
    tokens = [event.token for event in scheduler.take_results()]
    assert tokens == reference_greedy(weights, second, STEPS, config)[1]
    scheduler.cache_manager.check_integrity()


def test_flat_layout_offload_matches_reference(tmp_path: Path) -> None:
    """The offload cache finds each expert of the renamed banks in the flat checkpoint's
    files."""
    weights, config = build_checkpoint(tmp_path, 21, is_flat=True, is_quantized=True)
    prompt = make_prompt(21, 40)
    _, expected = reference_greedy(weights, prompt, STEPS, config)
    scheduler = make_scheduler(tmp_path, "metal", is_offload=True)
    params = SamplingParams(temperature=0.0, max_tokens=STEPS, ignore_eos=True)
    assert scheduler.generate(np.array(prompt, dtype=np.int32), params) == expected
    cache = scheduler.engine.moe_offload_cache
    assert cache is not None and sum(cache.stats().misses) > 0
    cache.check_healthy()


def test_derived_multipliers_are_the_released_ones() -> None:
    """The constants Qwen3.8-Flash-Next-4bit stores for its PLE layer (vocabulary 248320)."""
    released = [23703573157769, 20109073645365, 8052911324071]
    assert layer_multipliers(248320, 3, 0, 1234).tolist() == released


def test_mlx_layout_table_without_hash_constants_is_refused(tmp_path: Path) -> None:
    """Only a table stored per head tells its head sizes; shards of the whole table do not."""
    config = TINY_QWEN4_CONFIG
    weights = {
        key: value
        for key, value in random_weights(seed=5, config=config).items()
        if not key.endswith(("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"))
    }
    save_checkpoint(weights, tmp_path, config, architecture=ARCHITECTURE)
    with pytest.raises(ValueError, match="has no hash constants"):
        make_scheduler(tmp_path, "metal")


def test_flat_quantization_section_names_the_mlx_layout_modules() -> None:
    """A flat section's bare names gain the MLX layout's prefix, and a layer hyper-connection's
    down projection hands its scheme to the inject rows split off it; an MLX layout section
    stays as it is."""
    six, eight = AffineScheme(bits=6, group_size=64), AffineScheme(bits=8, group_size=64)
    down = "model.layers.0.attn_hyper_connection.input_mix_weight_down"
    kept = "language_model.model.layers.1.mlp.gate"
    tower = "model.vision_tower.merger.linear_fc1"
    quant = QuantConfig(
        default=six,
        overrides={down: eight, kept: eight, tower: eight},
        quantized_modules=frozenset(),
    )
    assert mlx_layout_quant(quant).overrides == {
        f"language_model.{down}": eight,
        "language_model.model.layers.0.attn_hyper_connection.block_inject_weight": eight,
        kept: eight,
        "vision_tower.merger.linear_fc1": eight,
    }
