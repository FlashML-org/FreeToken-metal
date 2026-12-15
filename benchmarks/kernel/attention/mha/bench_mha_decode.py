"""Per-call time of paged flash-decode at the Qwen3.6 (default) or a given attention shape.

    uv run python -m benchmarks.kernel.attention.mha.bench_mha_decode
        [--lengths 1024,2048,8192,32768] [--batch-size 1]
        [--num-heads 16 --num-kv-heads 2 --head-dim 256] [--kv-cache-dtype int8]

One call is one full-attention layer of a decode batch: bf16 q [B, Hq, D] over a
[slots, Hkv, D] K/V pool at page size 1, each request on its own contiguous slots. Each
length runs the same batch twice: with max_seqlen_k = the length (the partition count
eager decode picks) and with max_seqlen_k = --fixed-max-seq-len and a page table that
wide (the fixed shapes a replayed graph carries). Calls chain through the output, as a
layer waits for the one before it, and each length reports the best mean time per call
over the repeats and the K/V read bandwidth of the per-length call. --kv-cache-dtype int8
reads int8 pools with a scale per vector, half the bytes per key. Gemma4-26B-A4B's
global layers are --num-heads 16 --num-kv-heads 2 --head-dim 512, its window layers
--num-kv-heads 8 --head-dim 256 at --lengths 1024 --fixed-max-seq-len 1024.
"""

from __future__ import annotations

import argparse
import sys
from typing import get_args

import mlx.core as mx
import numpy as np

from benchmarks.timing import best_seconds_per_call
from ftmetal.engine.config import KVCacheDtypeChoice
from ftmetal.kernel.attention.mha.mha_decode import flash_decode
from ftmetal.kernel.kvcache.pool_rows import kv_write_int8

PAGE_SIZE = 1
CALLS_PER_RUN = 200


def time_per_call(
    q: mx.array,
    k_cache: mx.array,
    v_cache: mx.array,
    page_table: mx.array,
    seq_lens: mx.array,
    max_seqlen_k: int,
    repeats: int,
    kv_scale: mx.array | None,
) -> float:
    """Best mean seconds per call over repeats of CALLS_PER_RUN calls chained through q."""
    scale = q.shape[2] ** -0.5

    def decode(previous: mx.array) -> mx.array:
        return flash_decode(
            previous,
            k_cache,
            v_cache,
            page_table,
            seq_lens,
            max_seqlen_k,
            PAGE_SIZE,
            scale,
            kv_scale=kv_scale,
        )

    return best_seconds_per_call(decode, q, CALLS_PER_RUN, repeats)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", default="1024,2048,8192,32768")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--fixed-max-seq-len", type=int, default=262144)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--num-kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=256)
    parser.add_argument("--kv-cache-dtype", choices=get_args(KVCacheDtypeChoice), default="auto")
    args = parser.parse_args()
    lengths = [int(length) for length in args.lengths.split(",")]
    num_slots = args.batch_size * max(lengths)
    mx.random.seed(0)
    kv_shape = (num_slots, args.num_kv_heads, args.head_dim)
    k_cache = mx.random.normal(kv_shape).astype(mx.bfloat16)
    v_cache = mx.random.normal(kv_shape).astype(mx.bfloat16)
    q = mx.random.normal((args.batch_size, args.num_heads, args.head_dim)).astype(mx.bfloat16)
    if args.kv_cache_dtype == "int8":
        k_cache, v_cache, kv_scale = kv_write_int8(
            mx.zeros(kv_shape, dtype=mx.int8),
            mx.zeros(kv_shape, dtype=mx.int8),
            mx.zeros((num_slots, args.num_kv_heads, 2), dtype=mx.float32),
            k_cache,
            v_cache,
            mx.arange(num_slots, dtype=mx.int32),
        )
    else:
        kv_scale = None
    mx.eval(k_cache, v_cache, q)
    starts = np.arange(args.batch_size, dtype=np.int32)[:, None] * max(lengths)
    print(f"batch size {args.batch_size}; microseconds per call", flush=True)
    for seq_len in lengths:
        seq_lens = mx.full((args.batch_size,), seq_len, dtype=mx.int32)
        timings: list[float] = []
        for max_seqlen_k in (seq_len, args.fixed_max_seq_len):
            page_table = np.zeros((args.batch_size, max_seqlen_k), dtype=np.int32)
            page_table[:, :seq_len] = starts + np.arange(seq_len, dtype=np.int32)
            seconds = time_per_call(
                q,
                k_cache,
                v_cache,
                mx.array(page_table),
                seq_lens,
                max_seqlen_k,
                args.repeats,
                kv_scale,
            )
            timings.append(seconds)
        per_length, fixed = timings
        vector_bytes = args.head_dim * k_cache.dtype.size + (0 if kv_scale is None else 4)
        kv_bytes = 2 * args.batch_size * seq_len * args.num_kv_heads * vector_bytes
        print(
            f"seq_len {seq_len}: per-length {per_length * 1e6:.1f} us "
            f"({kv_bytes / per_length / 1e9:.0f} GB/s), "
            f"fixed {args.fixed_max_seq_len} {fixed * 1e6:.1f} us ({fixed / per_length:.2f}x)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
