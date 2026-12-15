"""Numeric parity of the paged engine against a plain reference on a tiny Inkling 2.

The reference (tiny_inkling2_model.reference_logits: the whole sequence in fp32, no caches)
and ftmetal (the global, window and convolution-state pools, the scheduler, the SWA radix
cache with its state tier) run the same random weights from the release's layout: prefill
logits must match and greedy decode must agree token for token, with the window and the bias
extent crossed in prefill and in decode, at chunk seams (where a convolution reads the rows
the chunk before it left), batched, and resumed from the prefix cache. The release stores its
experts in float blocks (nvfp4 under a global scale per expert, mxfp8 in its last layers): a
checkpoint quantized that way must match the reference on its dequantized weights. In bf16, the
dtype served, with the checkpoint in the release's dtypes, a replayed decode must give the eager
decode's tokens; the numerics are the fp32 tests', the tiny model's logits moving by their own
size under one bf16 rounding (a 2^-9 change of its embedding moves them 0.07 to 1.2 of the
largest), so no tolerance against the reference tells a wrong path from rounding; the same
holds with the K/V pools in int8, where a code that rounds the other way moves them as far. The
config variants the model does not compute are refused.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from ftmetal.attention.metadata import AttnType
from ftmetal.command_graph import check_same_graph
from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig, KVCacheDtypeChoice
from ftmetal.kvcache.mha_pool import MHAKVCache
from ftmetal.kvcache.swa_pool import SWAKVCache
from ftmetal.kvcache.window_state_pool import WindowStatePool
from ftmetal.models.inkling2.config import parse_args
from ftmetal.scheduler.scheduler import Scheduler
from tiny_inkling2_model import (
    EOS_TOKEN_ID,
    TINY_INKLING2_TEXT_CONFIG,
    float_block_experts,
    random_weights,
    reference_greedy,
    release_dtypes,
    save_checkpoint,
)

LOGITS_TOLERANCE = 2e-4
# The quantized matmuls dequantize as the reference does but sum in another order.
QUANTIZED_LOGITS_TOLERANCE = 2e-3


def make_scheduler(
    path: Path,
    attention_backend: str = "metal",
    page_size: int = 1,
    max_extend_tokens: int = 64,
    max_running_req: int = 2,
    command_graph: bool = True,
    dtype: mx.Dtype = mx.float32,
    kv_cache_dtype: KVCacheDtypeChoice = "auto",
) -> Scheduler:
    config = EngineConfig(
        model_path=str(path),
        dtype=dtype,
        max_running_req=max_running_req,
        page_size=page_size,
        attention_backend=attention_backend,
        num_page_override=128,
        max_extend_tokens_override=max_extend_tokens,
        command_graph=command_graph,
        kv_cache_dtype=kv_cache_dtype,
    )
    return Scheduler(config, eos_token_ids={EOS_TOKEN_ID})


def random_prompt(seed: int, length: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return [int(token) for token in rng.integers(1, EOS_TOKEN_ID, size=length)]


def generate(scheduler: Scheduler, prompts: list[list[int]], steps: int) -> list[list[int]]:
    params = SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True)
    for uid, prompt in enumerate(prompts):
        scheduler.add_request(uid, np.array(prompt, dtype=np.int32), params)
    events = scheduler.run_until_idle()
    scheduler.cache_manager.check_integrity()
    return [[event.token for event in events if event.uid == uid] for uid in range(len(prompts))]


@dataclass(frozen=True)
class GreedyCase:
    name: str
    page_size: int
    prompt_len: int
    steps: int
    max_extend_tokens: int = 64
    attention_backend: str = "metal"
    command_graph: bool = True


# The tiny window is 8 keys, the global bias extent 12 distances, the convolutions 4 taps.
# Decode on the metal backend replays its CommandGraph unless the case turns it off.
GREEDY_CASES = [
    GreedyCase("across-the-window-in-prefill", 1, 23, 6),
    GreedyCase("across-the-window-in-decode", 1, 3, 20),
    GreedyCase("whole-pages", 4, 21, 12),
    # A commit keeps its state rows in whole pages, here longer than their window and gap.
    GreedyCase("pages-longer-than-the-retain-gap", 32, 70, 6),
    GreedyCase("chunk-seams", 1, 29, 6, max_extend_tokens=12),
    GreedyCase("chunk-seams-in-whole-pages", 4, 29, 6, max_extend_tokens=12),
    GreedyCase("chunks-shorter-than-the-kernel", 1, 11, 4, max_extend_tokens=2),
    GreedyCase("eager-decode", 1, 5, 20, command_graph=False),
    GreedyCase("mlx-across-the-window", 1, 23, 20, attention_backend="mlx"),
    GreedyCase("mlx-chunk-seams-in-whole-pages", 4, 29, 6, 12, attention_backend="mlx"),
]


@pytest.mark.parametrize("case", GREEDY_CASES, ids=lambda case: case.name)
def test_greedy_decode_matches_reference(tmp_path: Path, case: GreedyCase) -> None:
    weights = random_weights(seed=11)
    save_checkpoint(weights, tmp_path)
    prompt = random_prompt(case.prompt_len, case.prompt_len)
    _, expected = reference_greedy(weights, prompt, case.steps)
    assert len(set(expected)) > 1 or case.steps < 6, "a token stream too flat to tell paths apart"
    scheduler = make_scheduler(
        tmp_path,
        case.attention_backend,
        case.page_size,
        case.max_extend_tokens,
        command_graph=case.command_graph,
    )
    assert generate(scheduler, [prompt], case.steps) == [expected]


@pytest.mark.parametrize("attention_backend", ["mlx", "metal"])
def test_prefill_logits_match_reference(tmp_path: Path, attention_backend: str) -> None:
    weights = random_weights(seed=14)
    save_checkpoint(weights, tmp_path)
    prompt = random_prompt(6, 21)
    expected_logits, _ = reference_greedy(weights, prompt, 1)
    scheduler = make_scheduler(tmp_path, attention_backend)
    scheduler.add_request(0, np.array(prompt, dtype=np.int32), SamplingParams(max_tokens=1))
    forward_input = scheduler.schedule_next_batch()
    assert forward_input is not None
    logits = scheduler.engine.model.forward(forward_input.batch)
    assert mx.allclose(logits[0], expected_logits[-1], atol=LOGITS_TOLERANCE, rtol=LOGITS_TOLERANCE)


def test_float_block_experts_match_their_dequantized_weights(tmp_path: Path) -> None:
    stored, dequantized = float_block_experts(random_weights(seed=18))
    save_checkpoint(stored, tmp_path)
    prompt = random_prompt(9, 19)
    expected_logits, expected = reference_greedy(dequantized, prompt, 8)
    scheduler = make_scheduler(tmp_path)
    scheduler.add_request(0, np.array(prompt, dtype=np.int32), SamplingParams(max_tokens=1))
    forward_input = scheduler.schedule_next_batch()
    assert forward_input is not None
    logits = scheduler.engine.model.forward(forward_input.batch)
    tolerance = QUANTIZED_LOGITS_TOLERANCE
    assert mx.allclose(logits[0], expected_logits[-1], atol=tolerance, rtol=tolerance)
    assert generate(make_scheduler(tmp_path), [prompt], 8) == [expected]


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "int8"])
def test_bf16_replayed_decode_matches_eager_decode(
    tmp_path: Path, kv_cache_dtype: KVCacheDtypeChoice
) -> None:
    save_checkpoint(release_dtypes(random_weights(seed=19)), tmp_path)
    # Across the window in prefill and in decode, a chunk seam on the way.
    prompt = random_prompt(23, 23)
    runs = [
        generate(
            make_scheduler(
                tmp_path,
                max_extend_tokens=16,
                command_graph=command_graph,
                dtype=mx.bfloat16,
                kv_cache_dtype=kv_cache_dtype,
            ),
            [prompt],
            12,
        )
        for command_graph in (True, False)
    ]
    assert runs[0] == runs[1] and len(set(runs[0][0])) > 1


def test_two_requests_batched_match_single_on_the_mlx_backend(tmp_path: Path) -> None:
    weights = random_weights(seed=12)
    save_checkpoint(weights, tmp_path)
    prompts = [random_prompt(3, 11), random_prompt(4, 5)]
    expected = [reference_greedy(weights, prompt, 12)[1] for prompt in prompts]
    assert generate(make_scheduler(tmp_path, "mlx"), prompts, 12) == expected


def test_three_requests_pad_their_decode_bucket(tmp_path: Path) -> None:
    """Three requests replay the bucket of four: the padded row writes no request's state."""
    weights = random_weights(seed=13)
    save_checkpoint(weights, tmp_path)
    prompts = [random_prompt(5, 9), random_prompt(6, 14), random_prompt(7, 3)]
    expected = [reference_greedy(weights, prompt, 10)[1] for prompt in prompts]
    scheduler = make_scheduler(tmp_path, max_running_req=4)
    assert generate(scheduler, prompts, 10) == expected


def test_a_padded_decode_step_captures_the_replayed_graph(tmp_path: Path) -> None:
    """The double-capture check: a real decode step of three requests in the bucket of four
    records the graph the engine replays, which was captured on dummy rows."""
    save_checkpoint(random_weights(seed=13), tmp_path)
    scheduler = make_scheduler(tmp_path, max_running_req=4)
    params = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    for uid, length in enumerate((9, 14, 3)):
        prompt = np.array(random_prompt(5 + uid, length), dtype=np.int32)
        scheduler.add_request(uid, prompt, params)
    while scheduler.prefill_manager.runnable:
        forward_input = scheduler.schedule_next_batch()
        assert forward_input is not None
        scheduler.process_last_data(scheduler.forward(forward_input))
    forward_input = scheduler.schedule_next_batch()
    assert forward_input is not None
    batch = forward_input.batch
    assert batch.is_decode and (batch.size, batch.padded_size) == (3, 4)
    runner = scheduler.engine.graph_runner
    for backend in runner.attn_backends.values():
        backend.prepare_for_replay(batch)
    check_same_graph(runner.graphs[batch.padded_size], runner.capture(batch))


def test_a_prompt_resumes_its_cached_prefix(tmp_path: Path) -> None:
    weights = random_weights(seed=17)
    save_checkpoint(weights, tmp_path)
    prompt = random_prompt(8, 29)
    _, expected = reference_greedy(weights, prompt, 6)
    scheduler = make_scheduler(tmp_path, max_extend_tokens=12)
    assert generate(scheduler, [prompt], 6) == [expected]
    params = SamplingParams(temperature=0.0, max_tokens=6, ignore_eos=True)
    scheduler.add_request(1, np.array(prompt, dtype=np.int32), params)
    forward_input = scheduler.schedule_next_batch()
    assert forward_input is not None
    assert forward_input.batch.reqs[0].cached_len == len(prompt) - 1
    data = scheduler.forward(forward_input)
    while scheduler.runnable or data is not None:
        data = scheduler.overlap_loop(data)
    scheduler.cache_manager.check_integrity()
    assert [event.token for event in scheduler.take_results()] == expected


def test_engine_builds_a_pool_per_visit(tmp_path: Path) -> None:
    save_checkpoint(random_weights(seed=16), tmp_path)
    engine = make_scheduler(tmp_path).engine
    full_pool, swa_pool = engine.pools[AttnType.FULL], engine.pools[AttnType.SWA]
    state_pool = engine.pools[AttnType.WINDOW_STATE]
    assert isinstance(full_pool, MHAKVCache) and isinstance(swa_pool, SWAKVCache)
    assert isinstance(state_pool, WindowStatePool)
    # 8 layers, the core [2, 6) run three times: 16 visits, the odd layers' global.
    assert full_pool.layer_ids == (1, 3, 5, 7, 9, 11, 13, 15)
    assert swa_pool.layer_ids == (0, 2, 4, 6, 8, 10, 12, 14)
    assert state_pool.layer_ids == tuple(range(16)) and state_pool.window == 3
    assert len(state_pool.arrays()) == 16 * 4


# (config key, the value refused); loop_config's key is nested.
REFUSED_VARIANTS: list[tuple[str, object]] = [
    ("is_varloop", True),
    ("n_shared_experts", 1),
    ("q_bias", True),
    ("o_bias", True),
    ("use_gate_bias", False),
    ("attn_res_normalize_values", False),
    ("use_value_norm_no_gamma", False),
    ("local_layer_ids", [2, 4, 6]),
]


@pytest.mark.parametrize(("key", "value"), REFUSED_VARIANTS)
def test_config_variants_not_computed_are_refused(key: str, value: object) -> None:
    text = dict(TINY_INKLING2_TEXT_CONFIG)
    if key == "is_varloop":
        loop = text["loop_config"]
        assert isinstance(loop, dict)
        text["loop_config"] = {**loop, key: value}
    else:
        text[key] = value
    parse_args(TINY_INKLING2_TEXT_CONFIG)
    with pytest.raises(ValueError, match="not served"):
        parse_args(text)
