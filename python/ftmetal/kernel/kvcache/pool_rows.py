"""In-place row writes into pools, each returning the pool for its caller to rebind, and
the read of an int8 K/V pool's rows."""

import mlx.core as mx

from ftmetal.kernel._ext import _C


def scatter_rows(pool: mx.array, rows: mx.array, dst_ids: mx.array) -> mx.array:
    """pool[dst_ids[i]] = rows[i]."""
    return _C.scatter_rows(pool, rows, dst_ids)


def copy_rows(pool: mx.array, src_ids: mx.array, dst_ids: mx.array) -> mx.array:
    """pool[dst_ids[i]] = pool[src_ids[i]]."""
    return _C.copy_rows(pool, src_ids, dst_ids)


def zero_rows(pool: mx.array, ids: mx.array) -> mx.array:
    """pool[ids[i]] = 0."""
    return _C.zero_rows(pool, ids)


def kv_write(
    k_cache: mx.array, v_cache: mx.array, k: mx.array, v: mx.array, out_loc: mx.array
) -> tuple[mx.array, mx.array]:
    """k_cache[out_loc[i]] = k[i] and v_cache[out_loc[i]] = v[i]; returns both caches."""
    k_cache, v_cache = _C.kv_write(k_cache, v_cache, k, v, out_loc)
    return k_cache, v_cache


def kv_write_int8(
    k_cache: mx.array,
    v_cache: mx.array,
    kv_scale: mx.array,
    k: mx.array,
    v: mx.array,
    out_loc: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """kv_write into int8 caches [slots, Hkv, D]: each [D] vector is stored as codes
    round(x / scale) with its own scale = max |x| / 127, the (K, V) scales at kv_scale
    [slots, Hkv, 2] fp32; returns the three pools."""
    k_cache, v_cache, kv_scale = _C.kv_write_int8(k_cache, v_cache, kv_scale, k, v, out_loc)
    return k_cache, v_cache, kv_scale


def kv_read_int8(
    k_cache: mx.array, v_cache: mx.array, kv_scale: mx.array, src_ids: mx.array, dtype: mx.Dtype
) -> tuple[mx.array, mx.array]:
    """The slots src_ids [N] of int8 caches as (k, v) [N, Hkv, D] in dtype: each vector its
    codes times its scale, as the attention kernels read it."""
    k, v = _C.kv_read_int8(k_cache, v_cache, kv_scale, src_ids, dtype)
    return k, v


__all__ = [
    "copy_rows",
    "kv_read_int8",
    "kv_write",
    "kv_write_int8",
    "scatter_rows",
    "zero_rows",
]
