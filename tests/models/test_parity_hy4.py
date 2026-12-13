"""Hy4 chunk boundaries against full attention and the mlx-lm cache."""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache as ReferenceCache

from ftmetal import context
from ftmetal.attention.base import AttnType
from ftmetal.attention.full.mlx import FullAttnMLXBackend
from ftmetal.context import Context
from ftmetal.core import Batch, Req, SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.kvcache.mha_pool import MHAKVCache
from ftmetal.models.hy_v4_flash.model import Attention, KVCache, Model, ModelArgs, TextArgs
from ftmetal.models.hy_v4_flash.runtime import Hy4ForCausalLM, parse_config
from ftmetal.scheduler.scheduler import Scheduler


@pytest.mark.parametrize("kind", ["sliding_attention", "indexed_attention"])
@pytest.mark.parametrize("device", [mx.cpu, mx.gpu])
def test_chunk_parity(kind: str, device) -> None:
    with mx.stream(device):
        check_chunks(kind, device)


def check_chunks(kind: str, device) -> None:
    mx.random.seed(13)
    args = TextArgs(
        hidden_size=32,
        num_hidden_layers=1,
        layer_types=[kind],
        num_attention_heads=2,
        swa_num_attention_heads=2,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_rope_head_dim=4,
        qk_nope_head_dim=8,
        v_head_dim=8,
        swa_qk_rope_head_dim=4,
        swa_qk_nope_head_dim=8,
        swa_v_head_dim=8,
        sliding_window=4,
        compressed_indexer_group_topk=2,
        compressed_indexer_compress_ratio=2,
        compressed_indexer_num_attention_heads=2,
        compressed_indexer_head_dim=8,
    )
    layer = Attention(args, 0)
    x = mx.random.normal((1, 11, 32))
    results = []
    for cache in (KVCache(), ReferenceCache()):
        chunks = []
        for start, end in ((0, 4), (4, 5), (5, 9), (9, 11)):
            chunks.append(layer(x[:, start:end], mx.arange(start, end), cache))
        assert cache.offset == 11
        results.append(np.asarray(mx.concatenate(chunks, axis=1)))
    np.testing.assert_array_equal(results[0], results[1])
    expected = np.asarray(layer(x, mx.arange(11), None))
    # Metal changes the matmul reduction order for single-token decode.
    np.testing.assert_allclose(
        results[0], expected, atol=1e-4 if device == mx.cpu else 0.005, rtol=1e-4
    )


def test_ngram_history_reset() -> None:
    args = TextArgs(num_hidden_layers=0, hidden_size=32, vocab_size=128)
    model = Model(ModelArgs(args, 120, 121))
    cache = [KVCache()]
    ids = np.array([[1, 2, 3, 4]])
    expected = model._ngram_tokens(ids, None)
    model._ngram_tokens(ids[:, :2], cache)
    cache[0].offset = 2
    np.testing.assert_array_equal(model._ngram_tokens(ids[:, 2:], cache), expected[:, 2:])
    cache[0].offset = 0
    np.testing.assert_array_equal(model._ngram_tokens(ids, cache), expected)


@pytest.fixture(scope="module")
def real_scheduler():
    path = os.getenv("HY4_MODEL_PATH")
    if not path:
        pytest.skip("Set HY4_MODEL_PATH to the local 4-bit checkpoint")
    scheduler = Scheduler(
        EngineConfig(
            model_path=path,
            max_extend_tokens_override=2,
            num_token_override=128,
            moe_cache_size=656,
            moe_victim_cache_gib=0,
        ),
        set(),
    )
    try:
        yield scheduler
    finally:
        scheduler.moe_offload_cache.shutdown()


def test_real_checkpoint(real_scheduler: Scheduler) -> None:
    """Greedy fixtures from the reference text decoder at revision 5f41b03."""
    scheduler = real_scheduler
    model = scheduler.engine.model.decoder
    experts = scheduler.moe_offload_cache
    for chunks, expected in (
        ([[120000, 123], [456]], [220, 781, 99]),
        ([[120000], [123, 456]], [220, 1216, 99]),
    ):
        cache = model.make_cache()
        outputs = []
        for chunk in chunks:
            experts.begin_lookups("copy_miss", len(chunk))
            experts.arm()
            logits = model(mx.array([chunk]), cache=cache)
            outputs.extend(mx.argmax(logits, axis=-1).tolist()[0])
        assert outputs == expected


def test_paged_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gather a discontiguous prefix across the sparse selection boundary."""
    args = TextArgs(
        hidden_size=32,
        vocab_size=64,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        q_lora_rank=16,
        kv_lora_rank=32,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        v_head_dim=8,
        compressed_indexer_head_dim=8,
        compressed_indexer_num_attention_heads=2,
        compressed_indexer_compress_ratio=2,
        compressed_indexer_group_topk=2,
        swa_qk_rope_head_dim=4,
    )
    pool = MHAKVCache(1, 1, 32, 8, 2, mx.bfloat16)
    ctx = Context(2, {AttnType.FULL: pool}, {})
    monkeypatch.setattr(context, "GLOBAL_CTX", ctx)
    table = np.array([[8, 9, 2, 3, 12, 13, 4, 5]], np.int32)
    cfg = parse_config(
        {
            "model_type": "hy_v4_flash",
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "text_config": {
                **vars(args),
                "max_position_embeddings": 128,
                "first_k_dense_replace": 1,
            },
        },
        None,
    )
    paged = Hy4ForCausalLM(cfg, dtype=mx.bfloat16)
    model = paged.decoder
    backend = FullAttnMLXBackend(cfg, cfg.kv_cache_group_specs()[0], pool, table, 2)
    ids = np.array([1, 2, 3, 4, 5, 6, 7, 8], np.int32)
    cache = model.make_cache()
    for start, end in ((0, 3), (3, 5), (5, 8)):
        req = Req(
            input_ids=ids[:end],
            table_idx=0,
            cached_len=start,
            output_len=1,
            uid=0,
            sampling_params=SamplingParams(),
        )
        batch = Batch(reqs=[req], phase="prefill")
        batch.padded_reqs = batch.reqs
        batch.input_ids = mx.array(ids[start:end])
        backend.prepare_metadata(batch)
        actual = paged.forward(batch)
        mx.eval(*pool.arrays(), actual)
        expected = model(batch.input_ids[None, :], cache=cache)[:, -1, :]
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
        np.testing.assert_array_equal(paged.tokens[table[0, :end]], ids[:end])


def test_real_scheduler_prefix(real_scheduler: Scheduler) -> None:
    scheduler = real_scheduler
    for ids, expected in (
        ([120000, 123, 456], [99, 347]),
        ([120000, 123, 457], [4266, 2893]),
        ([120000, 123, 456], [99, 347]),
    ):
        assert scheduler.generate(np.array(ids, np.int32), SamplingParams(max_tokens=2)) == expected
    assert [m.cached_tokens for m in scheduler.prompt_admissions] == [0, 2, 2]
