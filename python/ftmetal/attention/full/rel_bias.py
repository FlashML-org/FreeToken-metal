"""Paged attention with a learned bias by distance and a sink per query, on MLX ops.

    logit[t, h, key] = q[t, h] . k[key] * scale + rel_bias[t, h, d]
    out[t, h] = softmax([logits, sinks[t, h]])[keys] @ v

with d the query's distance to the key and the bias zero from the table's extent on. The parity
oracle of the kernels that take a bias, and the path of the steps they do not cover yet: a
request at a time over the keys gathered from the pool, in blocks of query rows that bound the
score and bias tables.
"""

from __future__ import annotations

import mlx.core as mx

from ftmetal.attention.full.common import FullAttnMetadata
from ftmetal.kvcache.mha_pool import MHAKVCache

# Score entries (heads x query rows x keys) one block holds at once.
BLOCK_ENTRIES = 48 << 20


def attend_rel_bias(
    q: mx.array,
    rel_bias: mx.array,
    sinks: mx.array | None,
    kvcache: MHAKVCache,
    layer_id: int,
    metadata: FullAttnMetadata,
    page_size: int,
    scale: float,
    sliding_window: int | None,
) -> mx.array:
    """q [T, heads, D], rel_bias [T, heads, extent] and sinks [T, heads] or [heads] over the
    layer's keys in the pool, which already hold this step's: [T, heads, D] in q's dtype,
    computed in fp32."""
    assert metadata.block_ends is None, "no bias is defined for the keys after a query"
    num_heads = q.shape[1]
    offsets = mx.arange(page_size, dtype=mx.int32)
    outputs: list[mx.array] = []
    start = 0
    for i, extend_len in enumerate(metadata.extend_lens_host):
        # The request's row: its keys in position order, its queries after cached_len of them
        # (a window row starts at the oldest key its first query sees).
        cached_len = metadata.cached_lens_host[i]
        seq_len = metadata.seq_lens_host[i]
        num_pages = -(-seq_len // page_size)
        pages = metadata.page_table[i, :num_pages]
        slots = (pages[:, None] * page_size + offsets).reshape(-1)[:seq_len]
        block = max(1, BLOCK_ENTRIES // (num_heads * seq_len))
        for lo in range(0, extend_len, block):
            hi = min(extend_len, lo + block)
            first_query = cached_len + lo
            first_key = 0
            if sliding_window is not None:
                first_key = max(0, first_query - sliding_window + 1)
            key_slots = slots[first_key : cached_len + hi]
            rows = slice(start + lo, start + hi)
            outputs.append(
                attend_rows(
                    q[rows],
                    rel_bias[rows],
                    None if sinks is None else sinks[rows] if sinks.ndim == 2 else sinks,
                    *kvcache.kv_rows(layer_id, key_slots),
                    first_query - first_key,
                    scale,
                    sliding_window,
                )
            )
        start += extend_len
    out = mx.concatenate(outputs) if len(outputs) > 1 else outputs[0]
    return out.astype(q.dtype)


def attend_rows(
    q: mx.array,
    rel_bias: mx.array,
    sinks: mx.array | None,
    keys: mx.array,
    values: mx.array,
    first_query: int,
    scale: float,
    sliding_window: int | None,
) -> mx.array:
    """One block of query rows, R of them from position first_query on, over keys / values
    [K, num_kv, D] in position order from 0: fp32 [R, heads, D]."""
    num_rows, num_heads, head_dim = q.shape
    num_keys, num_kv = keys.shape[:2]
    group = num_heads // num_kv
    distance = (
        mx.arange(first_query, first_query + num_rows)[:, None] - mx.arange(num_keys)[None, :]
    )
    grouped = q.astype(mx.float32).reshape(num_rows, num_kv, group, head_dim).transpose(1, 2, 0, 3)
    by_key = keys.astype(mx.float32).transpose(1, 2, 0)[:, None]
    scores = (grouped @ by_key).reshape(num_heads, num_rows, num_keys)
    extent = rel_bias.shape[-1]
    index = mx.broadcast_to(mx.clip(distance, 0, extent - 1)[None], (num_heads, num_rows, num_keys))
    bias = mx.take_along_axis(rel_bias.astype(mx.float32).transpose(1, 0, 2), index, axis=-1)
    scores = scores * scale + mx.where(distance >= extent, 0.0, bias)
    is_hidden = distance < 0
    if sliding_window is not None:
        is_hidden = is_hidden | (distance >= sliding_window)
    scores = mx.where(is_hidden, -mx.inf, scores)
    if sinks is not None:
        sink_logits = mx.broadcast_to(sinks.astype(mx.float32), (num_rows, num_heads)).T
        scores = mx.concatenate([scores, sink_logits[..., None]], axis=-1)
    probabilities = mx.softmax(scores, axis=-1)[..., :num_keys]
    by_value = values.astype(mx.float32).transpose(1, 0, 2)[:, None]
    grouped_out = probabilities.reshape(num_kv, group, num_rows, num_keys) @ by_value
    return grouped_out.transpose(2, 0, 1, 3).reshape(num_rows, num_heads, head_dim)


__all__ = ["attend_rel_bias"]
