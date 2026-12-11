"""kv_read_int8: listed slots of an int8 K/V pool, gathered and dequantized in one launch.

What the backends that gather rows read from a quantized pool (kv_write_int8 stores it):
a vector is its int8 codes times its fp32 scale, rounded once to the dtype asked for.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from ftmetal.kernel._ext import metal_source
from ftmetal.kernel.custom import metal_kernel

SOURCE = metal_source(Path(__file__).with_name("kv_read_int8.metal"))
# Threads a (row, kv head) splits its head dim over, the split kv_write_int8 stores by.
LANES = 32

KERNEL = metal_kernel(
    name="kv_read_int8",
    input_names=["k_cache", "v_cache", "kv_scale", "src_ids"],
    output_names=["k", "v"],
    source=SOURCE,
)


def kv_read_int8(
    k_cache: mx.array, v_cache: mx.array, kv_scale: mx.array, src_ids: mx.array, dtype: mx.Dtype
) -> tuple[mx.array, mx.array]:
    """The slots src_ids [N] int32 of int8 caches [slots, Hkv, D] as (k, v) [N, Hkv, D] in
    dtype: each vector its codes times its scale, the (K, V) pair at kv_scale [slots, Hkv, 2]
    fp32. D is a multiple of 32."""
    num_slots, num_kv_heads, head_dim = k_cache.shape
    assert k_cache.dtype == v_cache.dtype == mx.int8 and v_cache.shape == k_cache.shape
    assert kv_scale.dtype == mx.float32 and kv_scale.shape == (num_slots, num_kv_heads, 2)
    assert src_ids.dtype == mx.int32 and src_ids.ndim == 1
    assert head_dim % LANES == 0, "the head dim splits over 32 lanes"
    shape = (src_ids.shape[0], num_kv_heads, head_dim)
    k, v = KERNEL(
        inputs=[k_cache, v_cache, kv_scale, src_ids],
        template=[("T", dtype), ("HKV", num_kv_heads), ("D", head_dim), ("LANES", LANES)],
        grid=(num_kv_heads * LANES, shape[0], 1),
        threadgroup=(LANES, 1, 1),
        output_shapes=[shape, shape],
        output_dtypes=[dtype, dtype],
    )
    return k, v


__all__ = ["kv_read_int8"]
