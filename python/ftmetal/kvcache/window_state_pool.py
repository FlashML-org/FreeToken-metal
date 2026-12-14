"""Per-token rows of a model's window state, reached through a full->row mapping.

Port of the window-state half of FreeToken kvcache/hybrid_swa_pool.py (_StateTier,
alloc_window / free_window, state_rows, _state_per_req_floor, _state_window_share,
_state_num_rows, _naive_state_num_rows). The rows are the second window tier of the SWA
radix cache: a token has one only where a later chunk, decode step or resume reads it, the
cache frees it as the token slides out of the state's window, and a cached resume point
keeps the window and the retain gap before it. Divergences: a pool of its own, built from
the WINDOW_STATE spec, where FreeToken keeps the tiers inside HybridSWAKVCache; one
[num_rows, width] array per layer and part of the row, in the engine dtype, each written
whole by scatter_rows; row 0 stays zero, read for the tokens before a sequence, and the
tokens of a step that hold no row write the trash row; the mapping and the free list are
host numpy, translated when the metadata is built; move hands rows over to the full slots
of a locked tree node the SWA radix cache revives; the per-request floor counts what
ftmetal's lifecycle holds (frees at every drain, no eviction interval, no tool-call
anchor): the locked rows before the prompt's end, and either a decode tail (the window, the
page of margin, the step in flight and the next) or the tails of the chunk draining and the
one before it; pages of several tokens, a resume point's rows then counted in whole pages,
where FreeToken keeps window states to one token a page.
"""

from __future__ import annotations

import math
from typing import Self

import mlx.core as mx
import numpy as np

from ftmetal.kernel.kvcache.pool_rows import scatter_rows
from ftmetal.kvcache.base import BasePool, PoolConfig, PoolCost
from ftmetal.kvcache.swa_pool import SWA_RETAIN_GAP, swa_radix_num_tokens
from ftmetal.models.config import KVCacheGroupSpec

# A full slot mapped to this row has no row of the state. Never written, so it reads as the
# zeros before a sequence.
SENTINEL_ROW = 0
# Where a step writes the tokens that hold no row; never read.
TRASH_ROW = 1
RESERVED_ROWS = 2


def state_per_req_floor(window: int, page_size: int) -> int:
    """Rows of its own one running request holds that no eviction reaches (FreeToken's
    _state_per_req_floor): the rows before its prompt's end, locked with the retain gap in
    whole pages, and two more windows and three pages for its decode tail or its prefill
    chunks' tails. A request that resumes a cached prefix locks that resume point's rows
    too while it prefills: rows of the tree, which radix_state_num_rows counts there."""
    locked = -(-(window + SWA_RETAIN_GAP) // page_size) * page_size
    return locked + 2 * window + 3 * page_size


def naive_state_num_rows(window: int, page_size: int, max_running_req: int) -> int:
    """A floor per running request, one request of headroom and the reserved rows."""
    return (max_running_req + 1) * state_per_req_floor(window, page_size) + RESERVED_ROWS


def radix_state_num_rows(
    window: int, outer_window: int, page_size: int, max_running_req: int, num_swa_tokens: int
) -> int:
    """The running requests' floor, the rows of as many cached resume points as the window
    pool's num_swa_tokens slots hold (each keeps a window and the retain gap of both, this
    pool's in whole pages), and the reserved rows. Those slots hold more than a resume point
    per running request, so the one each resumes from fits beside its floor."""
    floor = max_running_req * state_per_req_floor(window, page_size)
    kept = -(-(window + SWA_RETAIN_GAP) // page_size) * page_size
    share = kept / (outer_window + SWA_RETAIN_GAP)
    return floor + math.ceil(share * (num_swa_tokens - 1)) + RESERVED_ROWS


class WindowStatePool(BasePool):
    def __init__(
        self, spec: KVCacheGroupSpec, num_rows: int, num_full_tokens: int, dtype: mx.Dtype
    ) -> None:
        """num_full_tokens: the FULL pool's token slots, dummy page included."""
        assert spec.sliding_window is not None and spec.row_parts, "not a window state spec"
        assert num_rows > RESERVED_ROWS, "the state pool needs a row beyond the reserved ones"
        self.window = spec.sliding_window
        self.layer_ids = spec.layer_ids
        self.num_rows = num_rows
        # One array per (layer, part), in layer then part order.
        keys = [(layer_id, name) for layer_id in spec.layer_ids for name, _ in spec.row_parts]
        self.array_map = {key: index for index, key in enumerate(keys)}
        widths = [width for _ in spec.layer_ids for _, width in spec.row_parts]
        self.rows = [mx.zeros((num_rows, width), dtype=dtype) for width in widths]
        mx.eval(*self.rows)
        self.full_to_row = np.full(num_full_tokens, SENTINEL_ROW, dtype=np.int32)
        self.free_rows = np.arange(RESERVED_ROWS, num_rows, dtype=np.int32)

    @classmethod
    def state_rows(cls, spec: KVCacheGroupSpec, config: PoolConfig) -> int:
        assert spec.sliding_window is not None and spec.outer_window is not None
        if config.cache_type == "naive":
            return naive_state_num_rows(
                spec.sliding_window, config.page_size, config.max_running_req
            )
        else:
            num_swa_tokens = swa_radix_num_tokens(
                spec.outer_window,
                config.page_size,
                config.max_running_req,
                config.max_extend_tokens,
                config.swa_windows,
            )
            return radix_state_num_rows(
                spec.sliding_window,
                spec.outer_window,
                config.page_size,
                config.max_running_req,
                num_swa_tokens,
            )

    @classmethod
    def kv_cost(cls, spec: KVCacheGroupSpec, config: PoolConfig) -> PoolCost:
        return PoolCost(0, cls.state_rows(spec, config) * spec.row_bytes(config.dtype))

    @classmethod
    def from_spec(cls, spec: KVCacheGroupSpec, config: PoolConfig, num_pages: int) -> Self:
        # + 1: the FULL pool's dummy page, whose slots stay on the sentinel.
        num_full_tokens = (num_pages + 1) * config.page_size
        return cls(spec, cls.state_rows(spec, config), num_full_tokens, config.dtype)

    def part_rows(self, layer_id: int, part: str) -> mx.array:
        """The [num_rows, width] rows of one part of a layer's state."""
        return self.rows[self.array_map[layer_id, part]]

    def store(self, layer_id: int, part: str, values: mx.array, rows: mx.array) -> None:
        """part_rows(layer_id, part)[rows[i]] = values[i], in place."""
        index = self.array_map[layer_id, part]
        self.rows[index] = scatter_rows(self.rows[index], values, rows)

    def translate(self, full_slots: np.ndarray) -> np.ndarray:
        """Full-pool token slots -> rows (the sentinel where none is live)."""
        return self.full_to_row[full_slots]

    def alloc(self, full_slots: np.ndarray) -> None:
        """Back each full slot with a row of its own."""
        count = len(full_slots)
        if count > len(self.free_rows):
            raise RuntimeError(
                f"window state rows exhausted: need {count}, have {len(self.free_rows)}"
            )
        self.full_to_row[full_slots] = self.free_rows[:count]
        self.free_rows = self.free_rows[count:]

    def move(self, target_full_slots: np.ndarray, source_full_slots: np.ndarray) -> None:
        """Hand the rows behind the source full slots over to the target ones, which have
        none."""
        assert np.all(self.full_to_row[target_full_slots] == SENTINEL_ROW)
        self.full_to_row[target_full_slots] = self.full_to_row[source_full_slots]
        self.full_to_row[source_full_slots] = SENTINEL_ROW

    def free(self, full_slots: np.ndarray) -> None:
        """Return the rows behind full_slots; slots already on the sentinel are skipped."""
        rows = self.full_to_row[full_slots]
        self.free_rows = np.concatenate([self.free_rows, rows[rows != SENTINEL_ROW]])
        self.full_to_row[full_slots] = SENTINEL_ROW

    @property
    def available_size(self) -> int:
        return len(self.free_rows)

    def arrays(self) -> list[mx.array]:
        return list(self.rows)

    def set_arrays(self, arrays: list[mx.array]) -> None:
        assert len(arrays) == len(self.rows)
        self.rows = list(arrays)


__all__ = [
    "RESERVED_ROWS",
    "SENTINEL_ROW",
    "TRASH_ROW",
    "WindowStatePool",
    "naive_state_num_rows",
    "radix_state_num_rows",
    "state_per_req_floor",
]
