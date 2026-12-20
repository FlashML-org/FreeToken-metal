"""Metal attention: flash_decode for single queries, MLX SDPA for causal prefill.

SDPA gathers only the cached prefix and appends the current keys and values.
Windows, sinks, relative bias and bidirectional blocks keep flash_prefill, which
reads the whole sequence through the page table after store_kv.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from ftmetal.attention.full.common import FullAttnBackend, FullAttnMetadata
from ftmetal.attention.full.mlx import FullAttnMLXBackend
from ftmetal.core import Batch
from ftmetal.env import read_env
from ftmetal.kernel.attention.mha.mha_decode import flash_decode
from ftmetal.kernel.attention.mha.mha_prefill import PrefillTiles, flash_prefill, prefill_tiles
from ftmetal.kvcache.base import BasePool
from ftmetal.models.config import KVCacheGroupSpec, ModelConfig


def prefill_on_sdpa() -> bool:
    """FTMETAL_PREFILL_ATTENTION: sdpa (default) or flash for ordinary causal prefill."""
    value = read_env("PREFILL_ATTENTION") or "sdpa"
    if value not in ("sdpa", "flash"):
        raise ValueError(f"FTMETAL_PREFILL_ATTENTION must be sdpa or flash, got {value!r}")
    return value == "sdpa"


def fused_sdpa(q: mx.array, keys: mx.array, values: mx.array, scale: float) -> mx.array:
    """Causal SDPA [1, H, T, D] on the fused kernel, which never builds the score matrix (MLX's
    heuristic picks the unfused one for short chunks at D 256); the unfused one where none fits."""
    try:
        return mx.fast.scaled_dot_product_attention(
            q, keys, values, scale=scale, mask="causal", force_fused=True
        )
    except (ValueError, RuntimeError):
        return mx.fast.scaled_dot_product_attention(q, keys, values, scale=scale, mask="causal")


@dataclass
class MetalAttnMetadata(FullAttnMetadata):
    # Prefill: the flash_prefill tiles, planned once for every layer; None for decode batches.
    prefill_tiles: PrefillTiles | None = None


class FullAttnMetalBackend(FullAttnBackend):
    metadata_cls = MetalAttnMetadata

    def __init__(
        self,
        config: ModelConfig,
        spec: KVCacheGroupSpec,
        kvcache: BasePool,
        page_table: np.ndarray,
        page_size: int,
    ) -> None:
        super().__init__(config, spec, kvcache, page_table, page_size)
        self.num_kv_heads = spec.num_kv_heads
        self.prefill_on_sdpa = prefill_on_sdpa()

    token_slots = FullAttnMLXBackend.token_slots

    def prepare_metadata(self, batch: Batch) -> None:
        super().prepare_metadata(batch)
        metadata = batch.attn_metadata[self.attn_type]
        assert isinstance(metadata, MetalAttnMetadata)
        metadata.prefill_tiles = (
            prefill_tiles(
                metadata.extend_lens_host,
                metadata.cached_lens_host,
                self.config.num_qo_heads,
                self.num_kv_heads,
                self.sliding_window,
            )
            if metadata.max_seqlen_q > 1
            else None
        )

    def attend(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        layer_id: int,
        batch: Batch,
        metadata: FullAttnMetadata,
        sinks: mx.array | None = None,
        rel_bias: mx.array | None = None,
    ) -> mx.array:
        if metadata.max_seqlen_q == 1:
            return flash_decode(
                q,
                self.kvcache.k_cache(layer_id),
                self.kvcache.v_cache(layer_id),
                metadata.page_table,
                metadata.seq_lens,
                metadata.max_seqlen_k,
                self.table_page_size,
                self.scale,
                sinks,
                rel_bias,
            )
        elif (
            self.prefill_on_sdpa
            # D512 BF16 SDPA exceeds the FP32 error bound on mixed-length prefill.
            and not (q.shape[-1] == 512 and q.dtype == mx.bfloat16)
            and rel_bias is None
            and sinks is None
            and self.sliding_window is None
            and metadata.block_ends is None
        ):
            return self.prefill_sdpa(q, k, v, layer_id, metadata)
        else:
            assert isinstance(metadata, MetalAttnMetadata) and metadata.prefill_tiles is not None
            return flash_prefill(
                q,
                self.kvcache.k_cache(layer_id),
                self.kvcache.v_cache(layer_id),
                metadata.page_table,
                metadata.prefill_tiles,
                self.table_page_size,
                self.scale,
                self.sliding_window,
                block_ends=metadata.block_ends,
                sinks=sinks,
                rel_bias=rel_bias,
            )

    def prefill_sdpa(
        self, q: mx.array, k: mx.array, v: mx.array, layer_id: int, metadata: FullAttnMetadata
    ) -> mx.array:
        """Each request's chunk over its cached prefix (gathered from the pool) and its own keys."""
        k_cache = self.kvcache.k_cache(layer_id)
        v_cache = self.kvcache.v_cache(layer_id)
        outputs = []
        start = 0
        for i, extend_len in enumerate(metadata.extend_lens_host):
            cached_len = metadata.cached_lens_host[i]
            keys = k[start : start + extend_len]
            values = v[start : start + extend_len]
            if cached_len > 0:
                prefix = self.token_slots(metadata)[i, :cached_len]
                keys = mx.concatenate([k_cache[prefix], keys])
                values = mx.concatenate([v_cache[prefix], values])
            out = fused_sdpa(
                q[start : start + extend_len].transpose(1, 0, 2)[None],
                keys.transpose(1, 0, 2)[None],
                values.transpose(1, 0, 2)[None],
                self.scale,
            )
            outputs.append(out[0].transpose(1, 0, 2))
            start += extend_len
        return mx.concatenate(outputs) if len(outputs) > 1 else outputs[0]


__all__ = ["FullAttnMetalBackend", "MetalAttnMetadata"]
