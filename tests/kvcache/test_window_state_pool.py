"""Window state pool contracts: full slots map to rows of their own, a move hands rows to
other full slots, frees return them once, the sentinel backs everything else and stays zero,
a store writes one part of one layer, and kv_cost prices exactly the rows from_spec
allocates, which follow the window pool's resume points."""

from __future__ import annotations

from typing import Literal, NamedTuple

import mlx.core as mx
import numpy as np
import pytest

from ftmetal.attention.metadata import AttnType
from ftmetal.engine.config import EngineConfig
from ftmetal.kvcache import create_pools, pool_costs
from ftmetal.kvcache.mha_pool import MHAKVCache
from ftmetal.kvcache.swa_pool import SWA_RETAIN_GAP
from ftmetal.kvcache.window_state_pool import (
    RESERVED_ROWS,
    SENTINEL_ROW,
    TRASH_ROW,
    WindowStatePool,
    radix_state_num_rows,
    state_per_req_floor,
)
from ftmetal.models.config import KVCacheGroupSpec

SPEC = KVCacheGroupSpec(
    name="conv",
    attn_type=AttnType.WINDOW_STATE,
    layer_ids=(0, 1, 2),
    sliding_window=3,
    row_parts=(("k", 8), ("out", 12)),
    outer_window=16,
)
SWA_SPEC = KVCacheGroupSpec(
    name="swa",
    attn_type=AttnType.SWA,
    layer_ids=(0, 2),
    num_kv_heads=2,
    head_dim=8,
    sliding_window=16,
)
FULL_SPEC = KVCacheGroupSpec(
    name="full", attn_type=AttnType.FULL, layer_ids=(1,), num_kv_heads=1, head_dim=16
)


def test_alloc_translate_move_free_round_trip() -> None:
    pool = WindowStatePool(SPEC, num_rows=9, num_full_tokens=32, dtype=mx.float16)
    assert pool.available_size == 9 - RESERVED_ROWS
    full_slots = np.array([5, 9, 30], dtype=np.int32)
    pool.alloc(full_slots)
    rows = pool.translate(full_slots)
    assert len(set(rows.tolist())) == 3 and not {SENTINEL_ROW, TRASH_ROW} & set(rows.tolist())
    assert pool.translate(np.array([0, 31], dtype=np.int32)).tolist() == [SENTINEL_ROW] * 2
    assert pool.available_size == 4

    # A move re-points the rows; the sources are left on the sentinel.
    pool.move(np.array([6, 7], dtype=np.int32), np.array([5, 9], dtype=np.int32))
    assert pool.translate(np.array([6, 7, 5, 9], dtype=np.int32)).tolist() == [
        rows[0],
        rows[1],
        SENTINEL_ROW,
        SENTINEL_ROW,
    ]
    assert pool.available_size == 4

    # A second free of the same slots (and a never-allocated one) returns nothing more.
    pool.free(np.array([6, 7], dtype=np.int32))
    pool.free(np.array([5, 6, 7, 12], dtype=np.int32))
    assert pool.available_size == 6
    pool.free(full_slots)
    assert pool.available_size == 7
    assert not {SENTINEL_ROW, TRASH_ROW} & set(pool.free_rows.tolist())

    with pytest.raises(RuntimeError, match="window state rows exhausted"):
        pool.alloc(np.arange(8, dtype=np.int32))


def test_a_store_writes_one_part_of_one_layer() -> None:
    pool = WindowStatePool(SPEC, num_rows=8, num_full_tokens=32, dtype=mx.float16)
    assert [array.shape for array in pool.arrays()] == [(8, 8), (8, 12)] * 3
    full_slots = np.array([3, 4], dtype=np.int32)
    pool.alloc(full_slots)
    loc = mx.array(pool.translate(full_slots))
    values = mx.random.normal((2, 12)).astype(mx.float16)
    pool.store(1, "out", values, loc)
    assert mx.array_equal(pool.part_rows(1, "out")[loc], values)
    untouched = [pool.part_rows(1, "k"), pool.part_rows(0, "out"), pool.part_rows(2, "out")]
    assert all(array.abs().sum().item() == 0 for array in untouched)
    assert pool.part_rows(1, "out")[SENTINEL_ROW].abs().sum().item() == 0
    with pytest.raises(KeyError):
        pool.part_rows(3, "out")


class SizingCase(NamedTuple):
    label: str
    cache_type: Literal["naive", "radix"]
    page_size: int
    swa_windows: int | None
    num_rows: int


# State window 3 beside a K/V window of 16, 3 running requests, 64-token chunks. A request's
# floor is page_ceil(3 + 16) + 2 x 3 + 3 pages: 28 rows in token pages, 38 in 4-token pages.
# Naive: 4 floors and the reserved rows. Radix: 3 floors, the reserved rows and 19 / 32 of the
# window pool's slots (26 windows by default, 28 in 4-token pages), each resume point keeping 19
# rows (20 in 4-token pages: whole pages) where it keeps 32 window slots.
SIZING_CASES = [
    SizingCase("naive", "naive", 1, None, 4 * 28 + 2),
    SizingCase("naive in 4-token pages", "naive", 4, None, 4 * 38 + 2),
    SizingCase("radix, the default windows", "radix", 1, None, 3 * 28 + 247 + 2),
    SizingCase("radix, the default in 4-token pages", "radix", 4, None, 3 * 38 + 280 + 2),
    SizingCase("radix follows --swa-windows", "radix", 1, 18, 3 * 28 + 171 + 2),
]


def test_kv_cost_prices_what_from_spec_allocates() -> None:
    num_pages = 10
    specs = (FULL_SPEC, SWA_SPEC, SPEC)
    for case in SIZING_CASES:
        config = EngineConfig(
            model_path="unused",
            dtype=mx.float16,
            page_size=case.page_size,
            max_running_req=3,
            max_extend_tokens_override=64,
            cache_type=case.cache_type,
            swa_windows=case.swa_windows,
        )
        cost = pool_costs(specs, config)[AttnType.WINDOW_STATE]
        pools = create_pools(specs, config, num_pages)
        pool, full_pool = pools[AttnType.WINDOW_STATE], pools[AttnType.FULL]
        assert isinstance(pool, WindowStatePool) and isinstance(full_pool, MHAKVCache)
        assert pool.num_rows == case.num_rows, case.label
        allocated = sum(array.nbytes for array in pool.arrays())
        assert cost == (0, allocated), case.label
        # The mapping covers the FULL pool's slots, dummy page included.
        assert len(pool.full_to_row) == full_pool.num_tokens


@pytest.mark.parametrize(("page_size", "rows"), [(1, 19), (16, 32), (32, 32), (64, 64)])
def test_a_cached_resume_point_is_priced_in_whole_pages(page_size: int, rows: int) -> None:
    """A state window of 3 and the retain gap of 16, as the cache keeps them: rounded up to
    pages. The window pool here holds one resume point."""
    outer_window = 1024 - SWA_RETAIN_GAP
    num_rows = radix_state_num_rows(3, outer_window, page_size, 1, num_swa_tokens=1025)
    assert num_rows - state_per_req_floor(3, page_size) - RESERVED_ROWS == rows
