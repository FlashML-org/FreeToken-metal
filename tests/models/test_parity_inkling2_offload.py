"""MoE offload on a tiny Inkling 2 against its resident experts and the plain reference.

A forward runs the core's layers three times, each visit of a layer on the layer's slots: the
offload cache follows the visits (its layer order), so a decode step holds every visit's
experts at once, a copy-miss prefill starts its steps at calls and an overlap prefill reads the
next call's layer ahead, the loop's first layer after its last. The release's checkpoint is
offloaded in place: its experts in float blocks (nvfp4 under a global scale per expert, mxfp8
in the last layers, two pools) with gate and up rows interleaved in one bank, or unquantized;
so is an mlx-vlm conversion, whose gate and up tensors are the halves of that bank.
Offload must give the resident experts' prefill logits and greedy tokens, which are the
reference's on the dequantized weights, while its slots miss; an expert pack serves the same
bytes from its records.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mlx.core as mx
import numpy as np
import pytest

from ftmetal.cli import run_pack
from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.models.config import MoeStrategy
from ftmetal.moe.slot_pools import MoePoolGrouping, PrefillBufferPlacement
from ftmetal.scheduler.scheduler import Scheduler
from tiny_inkling2_conversions import quantized_conversion
from tiny_inkling2_conversions import save_conversion as save_state
from tiny_inkling2_mlx_vlm import quantized_dense, save_conversion
from tiny_inkling2_model import (
    EOS_TOKEN_ID,
    float_block_experts,
    random_weights,
    reference_greedy,
    save_checkpoint,
    visit_layers,
)

# Absolute and relative: the paths differ in summation order only.
LOGITS_TOLERANCE = 1e-4
STEPS = 10
NUM_LAYERS = 8
NUM_EXPERTS = 8
# Of 64 experts; one token's experts at each of the 16 visits take 32 (a core layer's three
# visits 6 of its 8), which leaves the mxfp8 layers' pool 8 slots and the others' 32.
CACHE_SIZE = 40


@dataclass(frozen=True)
class Case:
    name: str
    prompt_lens: tuple[int, ...]
    overlap_min_tokens: int = 128
    prefill_overlap: bool = True
    command_graph: bool = True
    cache_size: int = CACHE_SIZE
    grouping: MoePoolGrouping = "unified"
    buffer_placement: PrefillBufferPlacement = "overlay"
    # The rows a decode may take: the requests that run at once.
    max_decode_rows: int = 1
    # The tokens a prefill that looks its experts up may take; None: any.
    max_lookup_tokens: int | None = None
    # Whether some prefill reads layers ahead into the prefill buffers.
    reads_buffers: bool = False
    is_quantized: bool = True
    victim_cache_gib: float = 0
    is_packed: bool = False
    # A conversion of the checkpoint, its dense weights in affine quantization. mlx-vlm: gate
    # and up two tensors, the bank their halves; mlx-lm and oq: the release's rows.
    conversion: Literal["mlx-vlm", "mlx-lm", "oq"] | None = None


CASES = [
    # A 9-token prefill is looked up in one forward, in steps that start at calls.
    Case("replayed-decode-copy-miss-prefill", (9,)),
    # Pools of 6 slots (a core layer's) and 4: a prefill is looked up two tokens at a time, a
    # core layer's second visit in a step of its own.
    Case(
        "capped-lookup-prefill",
        (9,),
        grouping="per-layer",
        prefill_overlap=False,
        max_lookup_tokens=2,
    ),
    Case("eager-decode", (9,), command_graph=False),
    # The buffers follow the calls: the core's first layer is read after its last.
    Case("overlap-prefill", (40,), overlap_min_tokens=16, reads_buffers=True),
    # 64 tokens through the buffers, then 36 looked up.
    Case("chunks-across-the-threshold", (100,), overlap_min_tokens=48, reads_buffers=True),
    # Pools of 42 and 14 slots: two rows of every visit fit both.
    Case("two-requests", (13, 29), cache_size=56, max_decode_rows=2),
    Case("unquantized", (40, 9), overlap_min_tokens=16, reads_buffers=True, is_quantized=False),
    Case(
        "per-layer-dedicated-chunks-across-the-threshold",
        (100,),
        overlap_min_tokens=48,
        cache_size=CACHE_SIZE + 2 * NUM_EXPERTS,
        grouping="per-layer",
        buffer_placement="dedicated",
        reads_buffers=True,
        max_lookup_tokens=2,
    ),
    Case(
        "victim-cache",
        (100,),
        overlap_min_tokens=48,
        reads_buffers=True,
        victim_cache_gib=0.01,
    ),
    Case("expert-pack", (100,), overlap_min_tokens=48, reads_buffers=True, is_packed=True),
    Case("conversion", (40, 9), overlap_min_tokens=16, reads_buffers=True, conversion="mlx-vlm"),
    Case(
        "conversion-expert-pack",
        (100,),
        overlap_min_tokens=48,
        reads_buffers=True,
        is_packed=True,
        conversion="mlx-vlm",
    ),
    Case(
        "mlx-lm-conversion", (40, 9), overlap_min_tokens=16, reads_buffers=True, conversion="mlx-lm"
    ),
    Case("oq-conversion", (40, 9), overlap_min_tokens=16, reads_buffers=True, conversion="oq"),
    Case(
        "oq-conversion-expert-pack",
        (100,),
        overlap_min_tokens=48,
        reads_buffers=True,
        is_packed=True,
        conversion="oq",
    ),
]


def make_scheduler(path: Path, case: Case, strategy: MoeStrategy) -> Scheduler:
    config = EngineConfig(
        model_path=str(path),
        dtype=mx.float32,
        max_running_req=max(2, len(case.prompt_lens)),
        page_size=4,
        num_page_override=128,
        max_extend_tokens_override=64,
        command_graph=case.command_graph,
        moe_strategy=strategy,
        moe_cache_size=case.cache_size if strategy == "offload" else 0,
        moe_pool=case.grouping,
        moe_prefill_overlap=case.prefill_overlap,
        moe_prefill_buffer=case.buffer_placement,
        moe_victim_cache_gib=case.victim_cache_gib if strategy == "offload" else 0,
    )
    return Scheduler(config, eos_token_ids={EOS_TOKEN_ID})


def serve(
    path: Path, case: Case, strategy: MoeStrategy, prompts: list[list[int]]
) -> tuple[mx.array, list[list[int]], Scheduler]:
    """The logits of the first prompt's last prefill chunk, every prompt's greedy tokens
    decoded together, and the scheduler that decoded them."""
    scheduler = make_scheduler(path, case, strategy)
    scheduler.add_request(0, np.array(prompts[0], dtype=np.int32), SamplingParams(max_tokens=1))
    while True:
        forward_input = scheduler.schedule_next_batch()
        assert forward_input is not None
        if forward_input.batch.reqs[0].can_decode:
            logits = scheduler.engine.model.forward(forward_input.batch)
            mx.eval(logits)
            break
        scheduler.process_last_data(scheduler.forward(forward_input))

    scheduler = make_scheduler(path, case, strategy)
    for uid, prompt in enumerate(prompts):
        params = SamplingParams(temperature=0.0, max_tokens=STEPS, ignore_eos=True)
        scheduler.add_request(uid, np.array(prompt, dtype=np.int32), params)
    events = scheduler.run_until_idle()
    scheduler.cache_manager.check_integrity()
    tokens = [[event.token for event in events if event.uid == uid] for uid in range(len(prompts))]
    return logits, tokens, scheduler


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_offload_matches_resident_experts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: Case
) -> None:
    monkeypatch.setenv("FTMETAL_MOE_PREFILL_OVERLAP_MIN_TOKENS", str(case.overlap_min_tokens))
    weights = random_weights(seed=21)
    stored, plain = float_block_experts(weights) if case.is_quantized else (weights, weights)
    if case.conversion == "mlx-vlm":
        save_conversion(quantized_dense(stored, lambda module: 4)[0], tmp_path)
        plain = quantized_dense(plain, lambda module: 4)[1]
    elif case.conversion is not None:
        state, section, plain = quantized_conversion(case.conversion, stored, plain, dense_bits=4)
        save_state(state, tmp_path, section)
    else:
        save_checkpoint(stored, tmp_path)
    if case.is_packed:
        assert run_pack(["--model", str(tmp_path)]) == 0
    rng = np.random.default_rng(len(case.name))
    prompts = [[int(t) for t in rng.integers(1, EOS_TOKEN_ID, size=n)] for n in case.prompt_lens]

    resident_logits, resident_tokens, _ = serve(tmp_path, case, "fused", prompts)
    assert resident_tokens == [reference_greedy(plain, prompt, STEPS)[1] for prompt in prompts]
    logits, tokens, scheduler = serve(tmp_path, case, "offload", prompts)
    assert tokens == resident_tokens
    assert mx.allclose(logits, resident_logits, atol=LOGITS_TOLERANCE, rtol=LOGITS_TOLERANCE)

    cache = scheduler.engine.moe_offload_cache
    assert cache is not None and cache.num_layers == NUM_LAYERS
    assert list(cache.layer_order) == visit_layers(scheduler.engine.model_config.text_config or {})
    assert (scheduler.engine.expert_pack is not None) == case.is_packed
    # Float blocks: the nvfp4 layers' pool and the mxfp8 layers'.
    num_pools = NUM_LAYERS if case.grouping == "per-layer" else 1 + case.is_quantized
    assert len(cache.slot_layout.pools) == num_pools
    # Gate and up are one bank: the release's rows as stored, a conversion's two tensors.
    assert all("gate_up_proj.weight" in pool.layout for pool in cache.slot_layout.pools)
    layer = scheduler.engine.model.model.layers[0].mlp.experts
    schemes = layer.quant_method.cfg.schemes
    assert schemes.is_gate_up_interleaved == (case.conversion != "mlx-vlm")
    dedicated = 2 * NUM_EXPERTS if case.buffer_placement == "dedicated" else 0
    assert cache.cache_size == case.cache_size - dedicated
    assert cache.slot_layout.max_decode_rows == case.max_decode_rows
    assert cache.slot_layout.max_lookup_tokens == case.max_lookup_tokens
    max_running = max(2, len(case.prompt_lens))
    assert len(scheduler.table_manager.free_slots) == min(max_running, case.max_decode_rows)
    stats = cache.stats()
    assert sum(stats.misses) > 0
    # A miss is an expert read or a victim cache hit; so is a prefill buffer's absent expert,
    # which is no miss.
    copied = sum(stats.victim_hits) + sum(stats.victim_buffer_hits)
    assert (sum(stats.experts_read) + copied > sum(stats.misses)) == case.reads_buffers
    assert (copied > 0) == (case.victim_cache_gib > 0)
    cache.check_healthy()


def test_offload_refuses_layers_of_two_expert_layouts(tmp_path: Path) -> None:
    """oQ4e keeps the nvfp4 layers' experts and stores the mxfp8 layers' in affine
    quantization, whose biases the others do not have: the cache's banks are one set of arrays
    for every layer, so the checkpoint is served with its experts resident only."""
    stored, plain = float_block_experts(random_weights(seed=22))
    state, section, plain = quantized_conversion("oq", stored, plain, dense_bits=8, expert_bits=4)
    save_state(state, tmp_path, section)
    case = Case("oq4e", (9,))
    prompt = [int(token) for token in np.random.default_rng(4).integers(1, EOS_TOKEN_ID, size=9)]
    _, tokens, _ = serve(tmp_path, case, "fused", [prompt])
    assert tokens == [reference_greedy(plain, prompt, STEPS)[1]]
    with pytest.raises(ValueError, match="one set of banks.*--moe-strategy fused"):
        make_scheduler(tmp_path, case, "offload")
