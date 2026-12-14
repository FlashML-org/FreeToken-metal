"""Pool contracts: in-place stores land where the page table says, slots recycle cleanly,
the GDN state pool holds the slots its cache type needs, and every pool family's kv_cost
prices exactly what its from_spec allocates. An int8 pool reads back each stored vector
within half a code of its own scale."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal, NamedTuple

import mlx.core as mx
import pytest

from ftmetal.attention.metadata import AttnType
from ftmetal.engine.config import EngineConfig
from ftmetal.kvcache import create_pools, pool_costs
from ftmetal.kvcache.linear_state_pool import LinearStatePool
from ftmetal.kvcache.mha_pool import MHAKVCache
from ftmetal.kvcache.qsa_pool import QSAKVCache
from ftmetal.models.config import KVCacheGroupSpec
from ftmetal.models.qwen3_5_moe.config import parse_config
from tiny_model import TINY_TEXT_CONFIG


def test_store_kv_writes_only_the_addressed_rows() -> None:
    pool = MHAKVCache(
        num_kv_heads=2,
        num_layers=4,
        head_dim=8,
        num_pages=4,
        page_size=4,
        dtype=mx.float16,
        layer_ids=(1, 3),
    )
    k = mx.random.normal((3, 2, 8)).astype(mx.float16)
    v = mx.random.normal((3, 2, 8)).astype(mx.float16)
    out_loc = mx.array([5, 0, 15], dtype=mx.int32)
    pool.store_kv(k, v, out_loc, layer_id=3)
    assert mx.array_equal(pool.k_cache(3)[out_loc], k)
    assert mx.array_equal(pool.v_cache(3)[out_loc], v)
    assert pool.k_cache(3).sum().item() == k.sum().item()
    assert pool.k_cache(1).sum().item() == 0
    with pytest.raises(KeyError):
        pool.k_cache(0)


def test_qsa_pool_rope_positions() -> None:
    """Under the 3-axis rope the QSA pool keeps each token's position at its slot, priced in
    its token bytes, and a replay's arrays rebind all of it."""
    spec = KVCacheGroupSpec(
        name="qsa",
        attn_type=AttnType.QSA,
        layer_ids=(3, 7),
        num_kv_heads=2,
        head_dim=8,
        index_head_dim=8,
        index_block_size=4,
        index_topk_blocks=2,
        has_rope_positions=True,
    )
    pool = QSAKVCache(
        num_kv_heads=2,
        num_layers=2,
        head_dim=8,
        index_head_dim=8,
        num_pages=5,
        page_size=4,
        dtype=mx.float16,
        layer_ids=(3, 7),
        has_rope_positions=True,
    )
    positions = mx.array([[5, 6], [1, 2], [3, 4]], dtype=mx.int32)
    out_loc = mx.array([9, 2], dtype=mx.int32)
    pool.store_rope_positions(positions, out_loc)
    assert pool.rope_positions is not None
    assert mx.array_equal(pool.rope_positions[out_loc], positions.T)
    assert sum(array.nbytes for array in pool.arrays()) == pool.num_tokens * spec.token_bytes(
        mx.float16, mx.float16
    )
    replayed = [array + 1 for array in pool.arrays()]
    pool.set_arrays(replayed)
    assert all(mx.array_equal(a, b) for a, b in zip(pool.arrays(), replayed, strict=True))


def test_int8_pool_reads_back_rounded_rows() -> None:
    spec = KVCacheGroupSpec(
        name="qsa",
        attn_type=AttnType.QSA,
        layer_ids=(3, 7),
        num_kv_heads=2,
        head_dim=32,
        index_head_dim=8,
        index_block_size=4,
        index_topk_blocks=2,
    )
    pool = QSAKVCache(
        num_kv_heads=2,
        num_layers=2,
        head_dim=32,
        index_head_dim=8,
        num_pages=5,
        page_size=4,
        dtype=mx.float32,
        layer_ids=(3, 7),
        kv_dtype=mx.int8,
    )
    k = (5 * mx.random.normal((3, 2, 32))).astype(mx.float32)
    v = mx.random.normal((3, 2, 32)).astype(mx.float32)
    out_loc = mx.array([9, 2, 19], dtype=mx.int32)
    pool.store_kv(k, v, out_loc, layer_id=7)
    assert pool.k_cache(7).dtype == pool.v_cache(7).dtype == mx.int8
    for stored, rows in zip(pool.kv_rows(7, out_loc), (k, v)):
        half_code = mx.abs(rows).max(axis=-1, keepdims=True) / 254
        assert stored.dtype == mx.float32
        assert mx.all(mx.abs(stored - rows) <= half_code * 1.001).item()
    assert not mx.any(pool.k_cache(3)).item()
    assert sum(array.nbytes for array in pool.arrays()) == pool.num_tokens * spec.token_bytes(
        mx.float32, mx.int8
    )
    scale = pool.kv_scale_cache(7)
    replayed = [array + 1 for array in pool.arrays()]
    pool.set_arrays(replayed)
    assert all(mx.array_equal(a, b) for a, b in zip(pool.arrays(), replayed, strict=True))
    assert mx.array_equal(pool.kv_scale_cache(7), scale + 1)


def test_linear_state_pool_alloc_clear_copy_free() -> None:
    spec = KVCacheGroupSpec(
        name="linear",
        attn_type=AttnType.LINEAR,
        layer_ids=(0, 2),
        conv_shape=(4, 256),
        state_shape=(4, 32, 32),
    )
    pool = LinearStatePool(spec, num_slots=4, dtype=mx.float16)
    assert pool.num_free_slots == 3
    assert pool.bytes_per_slot() == spec.slot_bytes(mx.float16)
    a, b = pool.alloc(2)
    pool.recurrent_states[0] = pool.recurrent_states[0] + 1.0
    pool.copy_from(a, b)
    pool.clear_slots([a])
    assert pool.recurrent_states[0][a].sum().item() == 0
    assert pool.recurrent_states[0][b].sum().item() == pool.recurrent_states[0][b].size
    pool.free([a, b])
    assert pool.num_free_slots == 3
    with pytest.raises(RuntimeError):
        pool.alloc(4)


class SlotCase(NamedTuple):
    label: str
    cache_type: Literal["naive", "radix"]
    max_running_req: int
    linear_state_checkpoints: int | None
    num_slots: int


# Radix (the hybrid radix cache): 4 slots per running request (live, ping-pong pair, locked
# snapshot), the snapshot cache of linear_state_checkpoints slots, by default 2 per running
# request and at least 4, and the padding slot.
# Naive: one live slot per running request and the padding slot.
SLOT_CASES = [
    SlotCase("radix, the default snapshot cache at one request", "radix", 1, None, 4 * 1 + 4 + 1),
    SlotCase("radix, the default snapshot cache grows", "radix", 8, None, 4 * 8 + 16 + 1),
    SlotCase("radix, one conversation's snapshots", "radix", 4, 2, 4 * 4 + 2 + 1),
    SlotCase("radix, a snapshot cache past the default", "radix", 8, 32, 4 * 8 + 32 + 1),
    SlotCase("naive", "naive", 2, None, 2 + 1),
    SlotCase("naive ignores the snapshot count", "naive", 8, 1, 8 + 1),
]


def slot_config(
    cache_type: Literal["naive", "radix"],
    max_running_req: int,
    linear_state_checkpoints: int | None,
) -> EngineConfig:
    return EngineConfig(
        model_path="unused",
        dtype=mx.float16,
        page_size=4,
        max_running_req=max_running_req,
        linear_state_checkpoints=linear_state_checkpoints,
        cache_type=cache_type,
    )


def test_kv_cost_prices_what_from_spec_allocates() -> None:
    specs = parse_config(TINY_TEXT_CONFIG).kv_cache_group_specs()
    num_pages = 10
    for case in SLOT_CASES:
        config = slot_config(case.cache_type, case.max_running_req, case.linear_state_checkpoints)
        costs = pool_costs(specs, config)
        pools = create_pools(specs, config, num_pages)
        linear_pool = pools[AttnType.LINEAR]
        assert isinstance(linear_pool, LinearStatePool)
        assert linear_pool.num_slots == case.num_slots, case.label
        allocated = {
            attn_type: sum(array.nbytes for array in pool.arrays())
            for attn_type, pool in pools.items()
        }
        # The paged pool also holds the dummy page; the state pool is all fixed cost.
        assert allocated == {
            AttnType.FULL: (num_pages + 1) * costs[AttnType.FULL].bytes_per_page,
            AttnType.LINEAR: costs[AttnType.LINEAR].fixed_bytes,
        }, case.label
        assert costs[AttnType.FULL].fixed_bytes == costs[AttnType.LINEAR].bytes_per_page == 0


def test_int8_kv_cost_prices_what_from_spec_allocates() -> None:
    specs = parse_config(TINY_TEXT_CONFIG).kv_cache_group_specs()
    num_pages = 10
    config = replace(slot_config("radix", 2, None), kv_cache_dtype="int8")
    costs = pool_costs(specs, config)
    full_pool = create_pools(specs, config, num_pages)[AttnType.FULL]
    allocated = sum(array.nbytes for array in full_pool.arrays())
    assert allocated == (num_pages + 1) * costs[AttnType.FULL].bytes_per_page
    assert (
        costs[AttnType.FULL].bytes_per_page
        < pool_costs(specs, slot_config("radix", 2, None))[AttnType.FULL].bytes_per_page
    )


def test_kv_cache_dtype_names_what_the_pools_store() -> None:
    bf16 = EngineConfig(model_path="unused")
    assert bf16.kv_dtype == mx.bfloat16
    assert replace(bf16, kv_cache_dtype="bf16").kv_dtype == mx.bfloat16
    assert replace(bf16, kv_cache_dtype="int8").kv_dtype == mx.int8
    assert slot_config("radix", 2, None).kv_dtype == mx.float16
    with pytest.raises(ValueError, match="bf16 needs a bf16 model"):
        replace(slot_config("radix", 2, None), kv_cache_dtype="bf16")


def test_fewer_snapshots_than_one_conversation_are_refused() -> None:
    specs = parse_config(TINY_TEXT_CONFIG).kv_cache_group_specs()
    with pytest.raises(ValueError, match="--linear-state-checkpoints 2 or more"):
        pool_costs(specs, slot_config("radix", 2, 1))
