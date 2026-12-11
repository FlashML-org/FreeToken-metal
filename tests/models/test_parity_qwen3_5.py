"""Numeric parity of the paged engine against mlx-lm on a tiny Qwen3.5 MoE model.

The reference (mlx-lm, contiguous caches) and ftmetal (paged KV, GDN state pool,
scheduler, overlap) run the same random weights: prefill logits must match and
greedy decode must agree token for token, also for a chat turn resumed from the
snapshot the previous turn left below its generation suffix. A bf16 checkpoint that stores
GDN tensors in float32, as Qwen3.5 does, must serve exactly as one that stores them in bf16.
With the GDN state stored in bf16 or fp16, requests fed mlx-lm's tokens must see its logits
within the rounding's tolerance, replayed decode steps exactly the eager ones.
"""

from __future__ import annotations

import re
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3_5 as reference
from pydantic import JsonValue

from ftmetal.core import Batch, SamplingParams
from ftmetal.engine.config import CacheTypeChoice, EngineConfig, MambaSsmCacheDtypeChoice
from ftmetal.engine.engine import ForwardOutput
from ftmetal.engine.sample import BatchSamplingArgs
from ftmetal.message.backend import UserMsg
from ftmetal.message.tokenizer import TokenizeMsg
from ftmetal.models.qwen3_5_moe.model import Qwen3_5MoeForCausalLM
from ftmetal.scheduler.scheduler import Scheduler
from ftmetal.tokenizer import TokenizeManager
from tiny_model import (
    TINY_TEXT_CONFIG,
    build_reference,
    hf_layout_weights,
    reference_greedy,
    save_checkpoint,
    save_hf_checkpoint,
)


def make_scheduler(
    path: Path,
    page_size: int,
    max_extend_tokens: int = 64,
    attention_backend: str = "mlx",
    num_pages: int = 64,
    max_seq_len: int | None = None,
    cache_type: CacheTypeChoice = "radix",
    dtype: mx.Dtype = mx.float32,
) -> Scheduler:
    config = EngineConfig(
        model_path=str(path),
        dtype=dtype,
        max_running_req=2,
        page_size=page_size,
        attention_backend=attention_backend,
        max_seq_len_override=max_seq_len,
        num_page_override=num_pages,
        max_extend_tokens_override=max_extend_tokens,
        cache_type=cache_type,
    )
    return Scheduler(config, eos_token_ids={127})


def last_chunk_logits(scheduler: Scheduler, prompt: list[int]) -> mx.array:
    """Logits of the prompt's last prefill chunk; the scheduler runs the chunks before it."""
    scheduler.add_request(0, np.array(prompt, dtype=np.int32), SamplingParams(max_tokens=1))
    while True:
        forward_input = scheduler.schedule_next_batch()
        assert forward_input is not None
        if forward_input.batch.reqs[0].can_decode:
            return scheduler.engine.model.forward(forward_input.batch)
        scheduler.process_last_data(scheduler.forward(forward_input))


@pytest.mark.parametrize("attention_backend", ["mlx", "metal"])
@pytest.mark.parametrize("page_size", [1, 4])
def test_greedy_decode_matches_mlx_lm(
    tmp_path: Path, page_size: int, attention_backend: str
) -> None:
    model = build_reference(seed=0)
    save_checkpoint(model, tmp_path, quantization=None)
    prompt = [int(t) for t in np.random.default_rng(0).integers(1, 120, size=37)]
    steps = 24
    _, expected = reference_greedy(model, prompt, steps)

    scheduler = make_scheduler(tmp_path, page_size, attention_backend=attention_backend)
    params = SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True)
    tokens = scheduler.generate(np.array(prompt, dtype=np.int32), params)
    assert tokens == expected
    scheduler.cache_manager.check_integrity()


# A short prefill runs the per-token GDN path, a long one the chunked path.
@pytest.mark.parametrize(("prompt_len", "max_extend_tokens"), [(21, 64), (200, 256)])
def test_prefill_logits_match_mlx_lm(
    tmp_path: Path, prompt_len: int, max_extend_tokens: int
) -> None:
    model = build_reference(seed=prompt_len)
    save_checkpoint(model, tmp_path, quantization=None)
    prompt = [int(t) for t in np.random.default_rng(prompt_len).integers(1, 120, size=prompt_len)]
    expected_logits, _ = reference_greedy(model, prompt, 1)

    scheduler = make_scheduler(tmp_path, page_size=4, max_extend_tokens=max_extend_tokens)
    scheduler.add_request(0, np.array(prompt, dtype=np.int32), SamplingParams(max_tokens=1))
    forward_input = scheduler.schedule_next_batch()
    assert forward_input is not None
    logits = scheduler.engine.model.forward(forward_input.batch)
    assert mx.allclose(logits[0], expected_logits[-1], atol=1e-4, rtol=1e-4)


# One 200-token prefill (chunked GDN path, ragged last chunk), or 160 chunked then 40
# on the per-token path.
@pytest.mark.parametrize("max_extend_tokens", [256, 160])
def test_long_prefill_matches_mlx_lm(tmp_path: Path, max_extend_tokens: int) -> None:
    model = build_reference(seed=5)
    save_checkpoint(model, tmp_path, quantization=None)
    prompt = [int(t) for t in np.random.default_rng(5).integers(1, 120, size=200)]
    steps = 8
    _, expected = reference_greedy(model, prompt, steps)

    scheduler = make_scheduler(tmp_path, page_size=4, max_extend_tokens=max_extend_tokens)
    params = SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True)
    tokens = scheduler.generate(np.array(prompt, dtype=np.int32), params)
    assert tokens == expected


# A prompt past the 2048-token chunk budget: the metal backend's flash-prefill reads each
# chunk's prefix from the pool, the MLX backend gathers it for SDPA.
LONG_PROMPT_LEN = 5000
LONG_PROMPT_CHUNK = 2048


def test_chunked_long_prefill_metal_matches_mlx_backend(tmp_path: Path) -> None:
    model = build_reference(seed=7)
    save_checkpoint(model, tmp_path, quantization=None)
    prompt = [int(t) for t in np.random.default_rng(7).integers(1, 120, size=LONG_PROMPT_LEN)]
    steps = 8
    params = SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True)
    logits: dict[str, mx.array] = {}
    tokens: dict[str, list[int]] = {}
    for backend in ("mlx", "metal"):
        prefill_scheduler, decode_scheduler = (
            make_scheduler(
                tmp_path,
                page_size=1,
                max_extend_tokens=LONG_PROMPT_CHUNK,
                attention_backend=backend,
                num_pages=LONG_PROMPT_LEN + steps,
                max_seq_len=LONG_PROMPT_LEN + steps,
            )
            for _ in range(2)
        )
        logits[backend] = last_chunk_logits(prefill_scheduler, prompt)
        tokens[backend] = decode_scheduler.generate(np.array(prompt, dtype=np.int32), params)
    assert mx.allclose(logits["metal"], logits["mlx"], atol=1e-4, rtol=1e-4)
    assert tokens["metal"] == tokens["mlx"]


def test_two_requests_batched_match_single(tmp_path: Path) -> None:
    model = build_reference(seed=3)
    save_checkpoint(model, tmp_path, quantization=None)
    rng = np.random.default_rng(3)
    prompts = [[int(t) for t in rng.integers(1, 120, size=n)] for n in (13, 29)]
    steps = 12
    expected = [reference_greedy(model, prompt, steps)[1] for prompt in prompts]

    scheduler = make_scheduler(tmp_path, page_size=4)
    for uid, prompt in enumerate(prompts):
        params = SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True)
        scheduler.add_request(uid, np.array(prompt, dtype=np.int32), params)
    events = scheduler.run_until_idle()
    got = [[e.token for e in events if e.uid == uid] for uid in range(len(prompts))]
    assert got == expected
    scheduler.cache_manager.check_integrity()


def test_naive_cache_matches_mlx_lm(tmp_path: Path) -> None:
    """--cache-type naive: one live GDN slot per request and no prefix reuse. Two prompts
    decode together on the pool's two live slots; a chunked third prompt then prefills on a
    slot a finished request left dirty, and its logits must still be mlx-lm's."""
    model = build_reference(seed=6)
    save_checkpoint(model, tmp_path, quantization=None)
    rng = np.random.default_rng(6)
    prompts = [[int(t) for t in rng.integers(1, 120, size=n)] for n in (13, 29)]
    steps = 12
    expected = [reference_greedy(model, prompt, steps)[1] for prompt in prompts]

    scheduler = make_scheduler(tmp_path, page_size=4, attention_backend="metal", cache_type="naive")
    pool = scheduler.engine.ctx.linear_state_pool
    assert scheduler.cache_manager.cache_type == "naive"
    assert pool is not None and pool.num_slots == 3
    for uid, prompt in enumerate(prompts):
        params = SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True)
        scheduler.add_request(uid, np.array(prompt, dtype=np.int32), params)
    events = scheduler.run_until_idle()
    got = [[e.token for e in events if e.uid == uid] for uid in range(len(prompts))]
    assert got == expected
    scheduler.cache_manager.check_integrity()

    third = prompts[1] + [int(t) for t in rng.integers(1, 120, size=70)]
    logits = last_chunk_logits(scheduler, third)
    expected_logits, _ = reference_greedy(model, third, 1)
    assert mx.allclose(logits[0], expected_logits[-1], atol=1e-4, rtol=1e-4)


class ForcedTokens:
    """Stands in for the engine's forward_batch and sampler: each request samples tokens[uid]
    in turn, and the logits row it sampled from and its prefix-cache hit are kept."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, scheduler: Scheduler, tokens: dict[int, list[int]]
    ) -> None:
        engine = scheduler.engine
        self.engine_forward_batch = engine.forward_batch
        self.tokens = tokens
        self.logits: dict[int, list[mx.array]] = {uid: [] for uid in tokens}
        self.cached_lens: dict[int, int] = {}
        # The request of each row the forward samples; None for a prompt chunk before the last.
        self.sampled_uids: list[int | None] = []
        monkeypatch.setattr(engine, "forward_batch", self.forward_batch)
        monkeypatch.setattr(engine.sampler, "sample", self.sample)

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        self.sampled_uids = [req.uid if req.can_decode else None for req in batch.reqs]
        for req in batch.reqs if batch.is_prefill else []:
            self.cached_lens.setdefault(req.uid, req.cached_len)
        return self.engine_forward_batch(batch, args)

    def sample(self, logits: mx.array, args: BatchSamplingArgs) -> mx.array:
        # The forced tokens do not read the logits, so the step would not compute them.
        mx.eval(logits)
        next_tokens = []
        for row, uid in enumerate(self.sampled_uids):
            if uid is None:
                next_tokens.append(0)
            else:
                next_tokens.append(self.tokens[uid][len(self.logits[uid])])
                self.logits[uid].append(logits[row])
        return mx.array(next_tokens, dtype=mx.int32)


# Prompts of a per-token (21) and a chunked (150) GDN prefill, which decode together; the
# chunked one leaves a snapshot at 128, from which a third prompt sharing its first 140
# tokens resumes.
STATE_DTYPE_PROMPT_LENS = (21, 150)
SHARED_PREFIX_LEN = 140
SNAPSHOT_LEN = 128
STATE_DTYPE_STEPS = 16


def forced_state_dtype_logits(
    monkeypatch: pytest.MonkeyPatch,
    path: Path,
    model: reference.Model,
    state_dtype: MambaSsmCacheDtypeChoice,
    attention_backend: str,
    command_graph: bool,
) -> tuple[dict[int, mx.array], dict[int, mx.array]]:
    """Every request fed mlx-lm's greedy tokens: (the logits each sampled from, mlx-lm's)."""
    rng = np.random.default_rng(11)
    prompts = [[int(t) for t in rng.integers(1, 120, size=n)] for n in STATE_DTYPE_PROMPT_LENS]
    prompts.append(prompts[1][:SHARED_PREFIX_LEN] + [int(t) for t in rng.integers(1, 120, 20)])
    tokens = {
        uid: reference_greedy(model, prompt, STATE_DTYPE_STEPS)[1]
        for uid, prompt in enumerate(prompts)
    }
    config = EngineConfig(
        model_path=str(path),
        dtype=mx.float32,
        max_running_req=2,
        page_size=4,
        attention_backend=attention_backend,
        num_page_override=128,
        max_extend_tokens_override=256,
        command_graph=command_graph,
        mamba_ssm_cache_dtype=state_dtype,
    )
    scheduler = Scheduler(config, eos_token_ids={127})
    pool = scheduler.engine.ctx.linear_state_pool
    assert pool is not None and pool.recurrent_states[0].dtype == config.ssm_state_dtype
    forced = ForcedTokens(monkeypatch, scheduler, tokens)
    params = SamplingParams(temperature=0.0, max_tokens=STATE_DTYPE_STEPS, ignore_eos=True)
    for uids in ((0, 1), (2,)):
        for uid in uids:
            scheduler.add_request(uid, np.array(prompts[uid], dtype=np.int32), params)
        scheduler.run_until_idle()
    scheduler.cache_manager.check_integrity()
    assert forced.cached_lens == {0: 0, 1: 0, 2: SNAPSHOT_LEN}
    expected = {
        uid: reference_greedy(model, prompt + tokens[uid][:-1], 1)[0][len(prompt) - 1 :]
        for uid, prompt in enumerate(prompts)
    }
    return {uid: mx.stack(rows) for uid, rows in forced.logits.items()}, expected


# Largest logit difference from mlx-lm's fp32 state, per stored state dtype; measured at most
# 1.6e-6 (float32), 4.7e-4 (bfloat16) and 6.5e-5 (float16) over three seeds, logits up to 2.5.
STATE_DTYPE_TOLERANCES: dict[MambaSsmCacheDtypeChoice, float] = {
    "float32": 1e-4,
    "bfloat16": 2e-3,
    "float16": 3e-4,
}

# (stored state dtype, attention backend, decode graphs)
STATE_DTYPE_CASES: list[tuple[MambaSsmCacheDtypeChoice, str, bool]] = [
    ("float32", "metal", True),
    ("bfloat16", "mlx", False),
    ("bfloat16", "metal", False),
    ("bfloat16", "metal", True),
    ("float16", "metal", True),
]


@pytest.mark.parametrize(("state_dtype", "attention_backend", "command_graph"), STATE_DTYPE_CASES)
def test_stored_state_dtype_logits_match_mlx_lm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state_dtype: MambaSsmCacheDtypeChoice,
    attention_backend: str,
    command_graph: bool,
) -> None:
    model = build_reference(seed=11)
    save_checkpoint(model, tmp_path, quantization=None)
    logits, expected = forced_state_dtype_logits(
        monkeypatch, tmp_path, model, state_dtype, attention_backend, command_graph
    )
    tolerance = STATE_DTYPE_TOLERANCES[state_dtype]
    for uid, rows in logits.items():
        assert rows.shape == expected[uid].shape == (STATE_DTYPE_STEPS, 128)
        assert mx.allclose(rows, expected[uid], atol=tolerance, rtol=0).item(), uid


@pytest.mark.parametrize("state_dtype", ["bfloat16", "float16"])
def test_stored_state_dtype_replay_matches_eager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state_dtype: MambaSsmCacheDtypeChoice
) -> None:
    model = build_reference(seed=12)
    save_checkpoint(model, tmp_path, quantization=None)
    eager, _ = forced_state_dtype_logits(monkeypatch, tmp_path, model, state_dtype, "metal", False)
    replayed, _ = forced_state_dtype_logits(
        monkeypatch, tmp_path, model, state_dtype, "metal", True
    )
    for uid, rows in replayed.items():
        assert mx.array_equal(rows, eager[uid]).item(), uid


# (the text weights' prefix, the architecture, whether each layer's experts are stacked): a
# multimodal checkpoint, a text-only one, and the bf16 release's stacked experts.
HF_LAYOUTS = {
    "multimodal": ("model.language_model.", "Qwen3_5MoeForConditionalGeneration", False),
    "text-only": ("model.", "Qwen3_5MoeForCausalLM", False),
    "stacked-experts": ("model.language_model.", "Qwen3_5MoeForConditionalGeneration", True),
}


@pytest.mark.parametrize("layout", list(HF_LAYOUTS))
def test_hugging_face_layout_matches_mlx_lm(tmp_path: Path, layout: str) -> None:
    text_prefix, architecture, has_stacked_experts = HF_LAYOUTS[layout]
    model = build_reference(seed=6)
    weights = hf_layout_weights(
        dict(tree_flatten(model.parameters())),
        text_prefix,
        has_stacked_experts=has_stacked_experts,
    )
    save_hf_checkpoint(weights, model, tmp_path, architecture)
    prompt = [int(t) for t in np.random.default_rng(6).integers(1, 120, size=37)]
    steps = 12
    expected_logits, expected = reference_greedy(model, prompt, steps)

    logits = last_chunk_logits(make_scheduler(tmp_path, page_size=4), prompt)
    assert mx.allclose(logits[0], expected_logits[-1], atol=1e-4, rtol=1e-4)
    scheduler = make_scheduler(tmp_path, page_size=4)
    params = SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True)
    assert scheduler.generate(np.array(prompt, dtype=np.int32), params) == expected


# The tensors Qwen3.5 stores in float32 among bf16 weights, per layout: the release keeps the
# GDN gated norm's weight in float32 too, its MLX conversions only A_log.
FLOAT32_TENSORS = {
    "hugging-face": (".linear_attn.A_log", ".linear_attn.norm.weight"),
    "mlx": (".linear_attn.A_log",),
}


def save_bf16_checkpoint(
    model: reference.Model, path: Path, layout: str, stored_dtypes: dict[str, mx.Dtype]
) -> None:
    """The model's weights in bf16 but those ending in a suffix of stored_dtypes, in its
    dtype, in layout."""
    weights: dict[str, mx.array] = {}
    for key, value in tree_flatten(model.parameters()):
        suffix = next((suffix for suffix in stored_dtypes if key.endswith(suffix)), None)
        weights[key] = value.astype(mx.bfloat16 if suffix is None else stored_dtypes[suffix])
    if layout == "hugging-face":
        weights = hf_layout_weights(weights, "model.language_model.")
    path.mkdir()
    save_hf_checkpoint(weights, model, path, "Qwen3_5MoeForConditionalGeneration")


@pytest.mark.parametrize("layout", list(FLOAT32_TENSORS))
def test_float32_gdn_tensors_serve_as_bf16(tmp_path: Path, layout: str) -> None:
    model = build_reference(seed=9)
    prompt = [int(t) for t in np.random.default_rng(9).integers(1, 120, size=37)]
    params = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
    logits: dict[str, mx.array] = {}
    tokens: dict[str, list[int]] = {}
    float32_tensors = dict.fromkeys(FLOAT32_TENSORS[layout], mx.float32)
    for stored, stored_dtypes in (("bf16", {}), ("float32", float32_tensors)):
        path = tmp_path / stored
        save_bf16_checkpoint(model, path, layout, stored_dtypes)
        scheduler = make_scheduler(path, page_size=4, attention_backend="metal", dtype=mx.bfloat16)
        logits[stored] = last_chunk_logits(scheduler, prompt)
        scheduler = make_scheduler(path, page_size=4, attention_backend="metal", dtype=mx.bfloat16)
        tokens[stored] = scheduler.generate(np.array(prompt, dtype=np.int32), params)
    assert mx.array_equal(logits["float32"], logits["bf16"])
    assert tokens["float32"] == tokens["bf16"]


# Tensors no cast applies to, each refused: a float one the family's rules do not name, and an
# integer one under a name they do (casts take float tensors only).
UNCAST_TENSORS: dict[str, tuple[str, mx.Dtype]] = {
    "float32-dt-bias": (".linear_attn.dt_bias", mx.float32),
    "int32-gated-norm": (".linear_attn.norm.weight", mx.int32),
}


@pytest.mark.parametrize("case", list(UNCAST_TENSORS))
def test_uncast_tensors_are_refused(tmp_path: Path, case: str) -> None:
    suffix, dtype = UNCAST_TENSORS[case]
    save_bf16_checkpoint(build_reference(seed=9), tmp_path / "ckpt", "mlx", {suffix: dtype})
    mismatch = rf"{re.escape(suffix)}: checkpoint .*{re.escape(str(dtype))} vs model"
    with pytest.raises(ValueError, match=mismatch):
        make_scheduler(tmp_path / "ckpt", page_size=4, dtype=mx.bfloat16)


# The mlx-community recipes, (mode, group size, bits, the routers' entry): every other linear
# and the embedding in the mode, the routers at affine 8-bit through per-module entries that
# name no mode (mlx-lm reads them as affine); and routers whose entry names a float mode.
AFFINE_ROUTERS: dict[str, JsonValue] = {"group_size": 64, "bits": 8}
QUANT_RECIPES: dict[str, tuple[str, int, int, dict[str, JsonValue] | None]] = {
    "affine": ("affine", 32, 4, None),
    "mxfp4": ("mxfp4", 32, 4, AFFINE_ROUTERS),
    "nvfp4": ("nvfp4", 16, 4, AFFINE_ROUTERS),
    "mxfp8": ("mxfp8", 32, 8, AFFINE_ROUTERS),
    "nvfp4-mxfp8-routers": ("nvfp4", 16, 4, {"group_size": 32, "bits": 8, "mode": "mxfp8"}),
}


@pytest.mark.parametrize("attention_backend", ["mlx", "metal"])
@pytest.mark.parametrize("recipe", list(QUANT_RECIPES))
def test_quantized_greedy_decode_matches_mlx_lm(
    tmp_path: Path, attention_backend: str, recipe: str
) -> None:
    model = build_reference(seed=4)
    mode, group_size, bits, router_entry = QUANT_RECIPES[recipe]
    quantization: dict[str, JsonValue] = {"group_size": group_size, "bits": bits, "mode": mode}

    def predicate(path: str, module: nn.Module) -> bool | dict[str, JsonValue]:
        if not hasattr(module, "to_quantized"):
            return False
        elif path.endswith(("mlp.gate", "shared_expert_gate")):
            if router_entry is None:
                return False
            quantization[path] = router_entry
            return dict(router_entry)
        else:
            return True

    nn.quantize(model, group_size, bits, mode=mode, class_predicate=predicate)
    mx.eval(model.parameters())
    save_checkpoint(model, tmp_path, quantization=quantization)
    prompt = [int(t) for t in np.random.default_rng(4).integers(1, 120, size=31)]
    steps = 16
    _, expected = reference_greedy(model, prompt, steps)

    scheduler = make_scheduler(tmp_path, page_size=4, attention_backend=attention_backend)
    params = SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True)
    tokens = scheduler.generate(np.array(prompt, dtype=np.int32), params)
    assert tokens == expected


# Bits a sensitivity-driven quant (OptiQ) may give single modules, checkpoint path -> bits or
# None (left bf16): the parts of a fused module differ (in_proj_qkvz, qkv, the experts' and
# the shared expert's gate_up, in_proj_ba with a bf16 part), and down differs from gate|up.
MIXED_BITS: dict[str, int | None] = {
    "language_model.model.layers.0.linear_attn.in_proj_z": 8,
    "language_model.model.layers.1.self_attn.k_proj": 8,
    "language_model.model.layers.1.self_attn.v_proj": 8,
    "language_model.model.layers.1.mlp.switch_mlp.up_proj": 8,
    "language_model.model.layers.2.linear_attn.in_proj_a": None,
    "language_model.model.layers.2.mlp.shared_expert.gate_proj": 8,
    "language_model.model.layers.3.mlp.switch_mlp.down_proj": 8,
}


@pytest.mark.parametrize("attention_backend", ["mlx", "metal"])
def test_mixed_bit_greedy_decode_matches_mlx_lm(tmp_path: Path, attention_backend: str) -> None:
    model = build_reference(seed=6)

    def predicate(path: str, module: nn.Module) -> bool | dict[str, int]:
        if not hasattr(module, "to_quantized") or path.endswith(("mlp.gate", "shared_expert_gate")):
            return False
        if path not in MIXED_BITS:
            return True
        bits = MIXED_BITS[path]
        return False if bits is None else {"group_size": 32, "bits": bits}

    nn.quantize(model, group_size=32, bits=4, class_predicate=predicate)
    mx.eval(model.parameters())
    quantization: dict[str, object] = {"group_size": 32, "bits": 4, "mode": "affine"}
    quantization.update(
        {path: {"group_size": 32, "bits": bits} for path, bits in MIXED_BITS.items() if bits}
    )
    save_checkpoint(model, tmp_path, quantization=quantization)
    prompt = [int(t) for t in np.random.default_rng(6).integers(1, 120, size=31)]
    steps = 16
    _, expected = reference_greedy(model, prompt, steps)

    scheduler = make_scheduler(tmp_path, page_size=4, attention_backend=attention_backend)
    model = scheduler.engine.model
    assert isinstance(model, Qwen3_5MoeForCausalLM)
    layers = model.model.layers
    split = {
        "in_proj_qkvz": layers[0].linear_attn.in_proj_qkvz.part_names,
        "qkv_proj": layers[1].self_attn.qkv_proj.part_names,
        "in_proj_ba": layers[2].linear_attn.in_proj_ba.part_names,
        "shared gate_up_proj": layers[2].mlp.shared_expert.gate_up_proj.part_names,
    }
    assert all(split.values()), split
    assert "gate_up_proj.gate_proj.weight" in dict(tree_flatten(layers[1].mlp.experts.parameters()))
    assert "gate_up_proj.weight" in dict(tree_flatten(layers[3].mlp.experts.parameters()))
    params = SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True)
    tokens = scheduler.generate(np.array(prompt, dtype=np.int32), params)
    assert tokens == expected


def run_turn(
    scheduler: Scheduler, uid: int, user_msg: UserMsg, steps: int
) -> tuple[int, list[int]]:
    """One tokenized turn to completion; returns the prefix its admission found cached and its
    greedy tokens."""
    params = SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True)
    scheduler.add_request(uid, user_msg.input_ids, params, user_msg.reuse_len)
    forward_input = scheduler.schedule_next_batch()
    assert forward_input is not None
    cached_len = forward_input.batch.reqs[0].cached_len
    data = scheduler.forward(forward_input)
    while scheduler.runnable or data is not None:
        data = scheduler.overlap_loop(data)
    return cached_len, [event.token for event in scheduler.take_results()]


def test_next_chat_turn_resumes_below_the_generation_suffix(tiny_model_dir: Path) -> None:
    """The first turn's 129 tokens end with the 13-token generation suffix, holding the
    stride boundary at 128; the next turn re-renders the conversation and shares 127. The
    snapshot stays at 64, below the reusable 116, so the next turn resumes there and still
    decodes to mlx-lm's tokens (a snapshot at 128 would leave it nothing to resume from)."""
    model = build_reference(seed=8, text_config={**TINY_TEXT_CONFIG, "vocab_size": 512})
    save_checkpoint(model, tiny_model_dir, quantization=None)
    tokenize_manager = TokenizeManager(str(tiny_model_dir))
    first: list[dict[str, JsonValue]] = [{"role": "user", "content": "abcd" * 27}]
    second: list[dict[str, JsonValue]] = [
        *first,
        {"role": "assistant", "content": "a short reply"},
        {"role": "user", "content": "and a follow-up question"},
    ]
    user_msgs = [
        tokenize_manager.tokenize(TokenizeMsg(uid=uid, text=turn, sampling_params=SamplingParams()))
        for uid, turn in enumerate((first, second))
    ]
    assert (len(user_msgs[0].input_ids), user_msgs[0].reuse_len) == (129, 116)
    steps = 8
    scheduler = make_scheduler(tiny_model_dir, page_size=4, max_extend_tokens=256, num_pages=256)
    for uid, (user_msg, cached_len) in enumerate(zip(user_msgs, (0, 64))):
        expected = reference_greedy(model, user_msg.input_ids.tolist(), steps)[1]
        assert run_turn(scheduler, uid, user_msg, steps) == (cached_len, expected)
    scheduler.cache_manager.check_integrity()
