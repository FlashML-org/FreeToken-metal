"""kv_read_int8 returns the listed slots' codes times their scales, bit for bit the fp32
product rounded once to the dtype asked for, a slot listed twice read twice."""

import mlx.core as mx
import pytest

from ftmetal.kernel.kvcache.kv_read_int8 import kv_read_int8


def kv_read_int8_ref(
    k_cache: mx.array, v_cache: mx.array, kv_scale: mx.array, src_ids: mx.array, dtype: mx.Dtype
) -> tuple[mx.array, mx.array]:
    scale = kv_scale[src_ids]
    k = k_cache[src_ids].astype(mx.float32) * scale[..., 0:1]
    v = v_cache[src_ids].astype(mx.float32) * scale[..., 1:2]
    return k.astype(dtype), v.astype(dtype)


@pytest.mark.parametrize(
    ("dtype", "num_kv_heads", "head_dim"),
    [(mx.bfloat16, 2, 256), (mx.float16, 8, 64), (mx.float32, 4, 128), (mx.bfloat16, 1, 32)],
    ids=["bf16-D256", "fp16-D64", "fp32-D128", "bf16-D32"],
)
def test_matches_reference(dtype: mx.Dtype, num_kv_heads: int, head_dim: int) -> None:
    shape = (16, num_kv_heads, head_dim)
    k_cache = mx.random.randint(-127, 128, shape).astype(mx.int8)
    v_cache = mx.random.randint(-127, 128, shape).astype(mx.int8)
    kv_scale = mx.random.uniform(shape=(16, num_kv_heads, 2))
    kv_scale[3, 0] = 0
    src_ids = mx.array([9, 15, 3, 9, 0], dtype=mx.int32)
    expected_k, expected_v = kv_read_int8_ref(k_cache, v_cache, kv_scale, src_ids, dtype)
    k, v = kv_read_int8(k_cache, v_cache, kv_scale, src_ids, dtype)
    assert k.dtype == v.dtype == dtype
    assert mx.array_equal(k, expected_k)
    assert mx.array_equal(v, expected_v)
