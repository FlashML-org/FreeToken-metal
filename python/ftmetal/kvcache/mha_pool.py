"""Paged K/V pool for full-attention layers.

Port of FreeToken kvcache/mha_pool.py (MHAKVCache). Divergences: one [num_tokens,
num_kv_heads, head_dim] array per storage layer for K and for V (the page size is
folded into the token axis, one buffer per layer); store_kv is the in-place
kv_write primitive and the pool is rebound to its result; kv_cost and from_spec take
the FULL group's spec. FreeToken's pools take a KVFormat, one of several quantized
layouts with scales per row or per channel group; here int8 is the only quantized one: a
pool whose kv_dtype is int8 stores each [head_dim] vector as codes round(x / scale) with
scale = max |x| / 127, the (K, V) scales of a token's heads in one fp32
[num_tokens, num_kv_heads, 2] array per layer.
"""

from __future__ import annotations

from typing import Self

import mlx.core as mx

from ftmetal.kernel.kvcache.pool_rows import kv_read_int8, kv_write, kv_write_int8
from ftmetal.kvcache.base import BaseKVCachePool, PoolConfig, PoolCost
from ftmetal.models.config import KVCacheGroupSpec


class MHAKVCache(BaseKVCachePool):
    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: mx.Dtype,
        layer_ids: tuple[int, ...] | None = None,
        kv_dtype: mx.Dtype | None = None,
    ) -> None:
        """kv_dtype: what K and V are stored in, dtype (None) or int8."""
        self._num_layers = num_layers
        self._dtype = dtype
        self.kv_dtype = dtype if kv_dtype is None else kv_dtype
        assert self.kv_dtype in (dtype, mx.int8), "K/V are stored in the model's dtype or int8"
        self.is_quantized = self.kv_dtype == mx.int8
        assert not self.is_quantized or head_dim % 32 == 0, (
            "int8 K/V needs a head dim that is a multiple of 32"
        )
        self.num_pages = num_pages
        self.page_size = page_size
        self.num_tokens = num_pages * page_size
        if layer_ids is None:
            layer_ids = tuple(range(num_layers))
        self.layer_ids = layer_ids
        self.layer_map = {layer_id: dense for dense, layer_id in enumerate(layer_ids)}
        shape = (self.num_tokens, num_kv_heads, head_dim)
        self.k = [mx.zeros(shape, dtype=self.kv_dtype) for _ in layer_ids]
        self.v = [mx.zeros(shape, dtype=self.kv_dtype) for _ in layer_ids]
        # Quantized: (K scale, V scale) per token and kv head, fp32 [num_tokens, num_kv_heads, 2].
        self.kv_scale = (
            [mx.zeros((self.num_tokens, num_kv_heads, 2), dtype=mx.float32) for _ in layer_ids]
            if self.is_quantized
            else []
        )
        mx.eval(*self.k, *self.v, *self.kv_scale)

    @classmethod
    def kv_cost(cls, spec: KVCacheGroupSpec, config: PoolConfig) -> PoolCost:
        return PoolCost(spec.token_bytes(config.dtype, config.kv_dtype) * config.page_size, 0)

    @classmethod
    def from_spec(cls, spec: KVCacheGroupSpec, config: PoolConfig, num_pages: int) -> Self:
        return cls(
            num_kv_heads=spec.num_kv_heads,
            num_layers=spec.num_layers,
            head_dim=spec.head_dim,
            # + 1: the dummy page padded page-table entries point at.
            num_pages=num_pages + 1,
            page_size=config.page_size,
            dtype=config.dtype,
            layer_ids=spec.layer_ids,
            kv_dtype=config.kv_dtype,
        )

    def dense(self, layer_id: int) -> int:
        return self.layer_map[layer_id]

    def k_cache(self, layer_id: int) -> mx.array:
        return self.k[self.dense(layer_id)]

    def v_cache(self, layer_id: int) -> mx.array:
        return self.v[self.dense(layer_id)]

    def kv_scale_cache(self, layer_id: int) -> mx.array | None:
        """The layer's (K, V) scales; None for an unquantized pool."""
        return self.kv_scale[self.dense(layer_id)] if self.is_quantized else None

    def kv_rows(self, layer_id: int, slots: mx.array) -> tuple[mx.array, mx.array]:
        """K and V at token slots [...], [..., num_kv_heads, head_dim] in the model's dtype."""
        dense = self.dense(layer_id)
        if self.is_quantized:
            k, v = kv_read_int8(
                self.k[dense], self.v[dense], self.kv_scale[dense], slots.reshape(-1), self._dtype
            )
            shape = (*slots.shape, *k.shape[1:])
            return k.reshape(shape), v.reshape(shape)
        else:
            return self.k[dense][slots], self.v[dense][slots]

    def store_kv(self, k: mx.array, v: mx.array, out_loc: mx.array, layer_id: int) -> None:
        dense = self.dense(layer_id)
        if self.is_quantized:
            self.k[dense], self.v[dense], self.kv_scale[dense] = kv_write_int8(
                self.k[dense], self.v[dense], self.kv_scale[dense], k, v, out_loc
            )
        else:
            self.k[dense], self.v[dense] = kv_write(self.k[dense], self.v[dense], k, v, out_loc)

    def arrays(self) -> list[mx.array]:
        return [*self.k, *self.v, *self.kv_scale]

    def set_arrays(self, arrays: list[mx.array]) -> None:
        count = len(self.k)
        assert len(arrays) == count * (3 if self.is_quantized else 2)
        self.k, self.v, self.kv_scale = (
            arrays[:count],
            arrays[count : 2 * count],
            arrays[2 * count :],
        )

    @property
    def dtype(self) -> mx.Dtype:
        return self._dtype

    @property
    def num_layers(self) -> int:
        return self._num_layers


__all__ = ["MHAKVCache"]
