"""Hy4 chunk boundaries against full attention and the mlx-lm cache."""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache as ReferenceCache

from ftmetal.models.hy_v4_flash.model import Attention, KVCache, Model, ModelArgs, TextArgs
from ftmetal.models.hy_v4_flash.runtime import load_model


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


def test_real_checkpoint() -> None:
    """Opt-in greedy fixtures from the reference text decoder at revision 5f41b03."""
    path = os.getenv("HY4_MODEL_PATH")
    if not path:
        pytest.skip("Set HY4_MODEL_PATH to the local 4-bit checkpoint")
    with load_model(path) as (model, _):
        for chunks, expected in (
            ([[120000, 123], [456]], [220, 781, 99]),
            ([[120000], [123, 456]], [220, 1216, 99]),
        ):
            cache = model.make_cache()
            outputs = []
            for chunk in chunks:
                logits = model(mx.array([chunk]), cache=cache)
                outputs.extend(mx.argmax(logits, axis=-1).tolist()[0])
            assert outputs == expected
