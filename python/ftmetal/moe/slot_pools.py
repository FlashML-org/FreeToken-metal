"""The slot layout of the routed-expert offload cache: pools of slots and prefill buffers.

The MoE layers are grouped into pools (unified: every layer of one quant type in each bank;
per-layer: one layer each), each a run of slots with an LRU of its own (SlotLru), sized evenly
per layer or by a hot-expert table (how often each layer's experts are routed: the model
directory's own, profiled locally, else the one shipped for the model) summed over its layers.
Every bank (an array role of the layouts) is one raw byte buffer: the two prefill buffers of a
whole layer of its widest rows each, over the pools that come first or before them, then each
pool's rows in its own layout, pools of the widest slots first. A forward may run a layer more
than once (a looped model: layer_order, FreeToken's): the visits of a layer share its slots, so
what a step may route and the floors count each layer once per visit.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

import numpy as np

from ftmetal.layers.quantization.config import BankSpec

# A hot-expert table in a model's directory: {"num_layers", "num_experts", "counts"}, counts
# [num_layers][num_experts] the times each expert was routed.
HOT_EXPERTS_FILE = "expert_hot_rank.json"
BUILTIN_HOT_EXPERTS = Path(__file__).parent / "hot_experts"

# Which layers share a pool: every layer of an expert layout, or each layer alone.
MoePoolGrouping = Literal["unified", "per-layer"]
# How the slots are split among the pools: evenly per layer, or by a hot-expert table.
MoePoolSlots = Literal["equal", "profile"]
# Where the prefill buffers go: over the first pools' slots, or before the pools.
PrefillBufferPlacement = Literal["overlay", "dedicated"]
# Which slot a miss evicts: the least recently used, or the lowest LRFU score (SlotLru).
MoeCachePolicy = Literal["lru", "lrfu"]
# The victim cache's host memory (VictimCache): purgeable (entries the system may discard
# under memory pressure) or reserved (one anonymous mapping, wired as far as the OS
# allows, that it never discards).
VictimMemoryKind = Literal["purgeable", "reserved"]


@dataclass(frozen=True, kw_only=True)
class SlotPool:
    """Its layers, of one quant type and so one expert layout, its slots [first_slot,
    first_slot + num_slots), the byte offset of its first row in each bank, and how many of its
    first slots lie under the prefill buffers."""

    layers: list[int]
    layout: dict[str, BankSpec]
    first_slot: int
    num_slots: int
    offsets: dict[str, int]
    volatile_slots: int


@dataclass(frozen=True, kw_only=True)
class SlotLayout:
    """The pools in slot order, the experts of each prefill buffer (0: none) and its bytes in
    each bank (from byte 0, the second right after the first), each bank's bytes and
    width: a bank is [bank_bytes / width, width] bytes, every row of it a whole number of
    width (MLX sizes an axis in int32); and the MoE layer of each MoE call of one forward."""

    pools: list[SlotPool]
    buffer_size: int
    num_experts: int
    top_k: int
    buffer_bytes: dict[str, int]
    bank_bytes: dict[str, int]
    bank_widths: dict[str, int]
    layer_order: tuple[int, ...]

    @property
    def num_slots(self) -> int:
        return self.pools[-1].first_slot + self.pools[-1].num_slots

    @property
    def layer_pools(self) -> list[int]:
        """Each layer's pool, an index into pools."""
        num_layers = sum(len(pool.layers) for pool in self.pools)
        pools = [0] * num_layers
        for pool_id, pool in enumerate(self.pools):
            for layer_id in pool.layers:
                pools[layer_id] = pool_id
        return pools

    @property
    def pool_bounds(self) -> list[int]:
        """The pools' first slots, then num_slots."""
        return [pool.first_slot for pool in self.pools] + [self.num_slots]

    @cached_property
    def max_decode_rows(self) -> int | None:
        """The most rows a decode may take: then even all-distinct experts fit every pool's
        layers at once, each as often as the forward visits it (up to all of the layer's), and
        the decode runs as one step, as a graph replay must. None: every pool holds all its
        layers' experts."""
        visits = layer_visits(len(self.layer_pools), self.layer_order)
        caps: list[int] = []
        for pool in self.pools:
            if pool.num_slots < len(pool.layers) * self.num_experts:
                rows = 1
                while (
                    sum(
                        min(self.num_experts, visits[layer_id] * rows * self.top_k)
                        for layer_id in pool.layers
                    )
                    <= pool.num_slots
                ):
                    rows += 1
                caps.append(rows - 1)
        return min(caps) if caps else None

    @property
    def max_lookup_tokens(self) -> int | None:
        """The most tokens a prefill that looks its experts up may take: then even
        all-distinct experts of one layer fit its pool (step_starts splits the layers). None:
        every pool holds a layer's experts."""
        caps = [
            pool.num_slots // self.top_k for pool in self.pools if pool.num_slots < self.num_experts
        ]
        return min(caps) if caps else None

    def step_starts(self, num_rows: int) -> list[int]:
        """The MoE calls (indices into layer_order) that start a new step of a lookup forward
        of num_rows rows: each step's layers hold their worst case, all-distinct experts at
        every visit, in their pools at once."""
        pairs = min(self.num_experts, num_rows * self.top_k)
        layer_pools = self.layer_pools
        used = [0] * len(self.pools)
        routed = [0] * len(layer_pools)
        starts: list[int] = []
        for call, layer_id in enumerate(self.layer_order):
            pool_id = layer_pools[layer_id]
            more = min(self.num_experts, routed[layer_id] + pairs) - routed[layer_id]
            if used[pool_id] + more > self.pools[pool_id].num_slots:
                starts.append(call)
                used = [0] * len(self.pools)
                routed = [0] * len(layer_pools)
                more = pairs
            used[pool_id] += more
            routed[layer_id] += more
        return starts


def layer_visits(num_layers: int, layer_order: tuple[int, ...] = ()) -> list[int]:
    """How often one forward runs each MoE layer; layer_order (the layer of each MoE call):
    once each when empty. No two calls in a row are one layer's: an overlap prefill reads the
    next call's layer into the other prefill buffer while this call's is in use."""
    if not layer_order:
        return [1] * num_layers
    visits = [layer_order.count(layer_id) for layer_id in range(num_layers)]
    if min(visits) == 0 or max(layer_order) >= num_layers or min(layer_order) < 0:
        raise ValueError(f"the MoE layer order {layer_order} does not run each of {num_layers}")
    if any(layer_id == after for layer_id, after in zip(layer_order, layer_order[1:])):
        raise ValueError(f"the MoE layer order {layer_order} runs a layer twice in a row")
    return visits


def find_expert_counts(
    model_path: str, model_type: str, num_layers: int, num_experts: int, hidden_size: int
) -> Path | None:
    """The model directory's hot-expert table, else the one shipped for this model."""
    for path in (
        Path(model_path) / HOT_EXPERTS_FILE,
        BUILTIN_HOT_EXPERTS / f"{model_type}-{num_layers}x{num_experts}-h{hidden_size}.json",
    ):
        if path.exists():
            return path
    return None


def read_expert_counts(path: Path, num_layers: int, num_experts: int) -> np.ndarray:
    """The routing counts int64 [num_layers, num_experts] of a hot-expert table."""
    table = json.loads(path.read_text())
    counts = np.array(table["counts"], dtype=np.int64)
    if counts.shape != (num_layers, num_experts):
        raise ValueError(
            f"{path}: counts are {counts.shape}, the model has {num_layers} MoE layers of "
            f"{num_experts} experts"
        )
    return counts


def split_runs(
    num_slots: int, visits: list[int], num_experts: int, top_k: int, counts: np.ndarray | None
) -> list[int]:
    """num_slots over the layers (visits: how often a forward runs each): one token's experts
    at every visit each, then the rest to the most routed (layer, expert) pairs of counts
    beyond those, or without counts evenly per layer (a layer run three times no more than one
    run once, which an even split per visit would starve)."""
    num_layers = len(visits)
    if num_slots >= num_layers * num_experts:
        return [num_experts] * num_layers
    floor = np.minimum(top_k * np.array(visits), num_experts)
    if counts is None:
        # A layer whose even share is under its floor keeps the floor; the others share the rest.
        fixed: set[int] = set()
        while True:
            open_layers = [layer_id for layer_id in range(num_layers) if layer_id not in fixed]
            left = num_slots - sum(int(floor[layer_id]) for layer_id in fixed)
            base, extra = divmod(left, len(open_layers))
            under = {layer_id for layer_id in open_layers if floor[layer_id] > base}
            if not under:
                break
            fixed |= under
        runs = [int(slots) for slots in floor]
        for position, layer_id in enumerate(open_layers):
            runs[layer_id] = base + (position < extra)
        return runs
    rank_in_layer = np.argsort(np.argsort(-counts, axis=1, kind="stable"), axis=1, kind="stable")
    rest = np.where(rank_in_layer < floor[:, None], -1, counts).ravel()
    hottest = np.argsort(-rest, kind="stable")[: num_slots - int(floor.sum())]
    return (floor + np.bincount(hottest // num_experts, minlength=num_layers)).tolist()


def min_cache_size(
    num_layers: int,
    num_experts: int,
    top_k: int,
    *,
    prefill_overlap: bool,
    buffer_placement: PrefillBufferPlacement,
    layer_order: tuple[int, ...] = (),
) -> int:
    """The fewest slots a layout takes: one token's experts per layer and visit, and the two
    prefill buffers of a whole layer each over them or beside them."""
    visits = layer_visits(num_layers, layer_order)
    floor = sum(min(top_k * count, num_experts) for count in visits)
    if not prefill_overlap:
        return floor
    elif buffer_placement == "overlay":
        return max(floor, 2 * num_experts)
    else:
        return floor + 2 * num_experts


def bank_layouts(
    method_layouts: list[dict[str, BankSpec]],
) -> tuple[list[dict[str, BankSpec]], frozenset[str]]:
    """The arrays the cache holds of each MoE layer's method layout, and the names of the
    resident arrays (an export's output_scale) the layers keep instead."""
    layouts = [
        {role: spec for role, spec in layout.items() if not spec.resident}
        for layout in method_layouts
    ]
    resident = frozenset(
        role.rpartition(".")[2]
        for layout in method_layouts
        for role, spec in layout.items()
        if spec.resident
    )
    return layouts, resident


def plan_slot_layout(
    cache_size: int,
    layouts: list[dict[str, BankSpec]],
    num_experts: int,
    top_k: int,
    *,
    grouping: MoePoolGrouping,
    counts: np.ndarray | None,
    prefill_overlap: bool,
    buffer_placement: PrefillBufferPlacement,
    layer_order: tuple[int, ...] = (),
) -> SlotLayout:
    """cache_size slots (fewer once every expert fits) of the layers of layouts (their bank
    arrays per expert, one set of roles) as pools and, with prefill overlap unless every
    expert fits, two prefill buffers of a whole layer each. layer_order: the MoE layer of each
    MoE call of one forward; empty: each layer once, in order."""
    num_layers = len(layouts)
    roles = list(layouts[0])
    assert all(list(layout) == roles for layout in layouts), "the layouts share their banks"
    visits = layer_visits(num_layers, layer_order)
    floor = min_cache_size(
        num_layers,
        num_experts,
        top_k,
        prefill_overlap=prefill_overlap,
        buffer_placement=buffer_placement,
        layer_order=layer_order,
    )
    if cache_size < floor:
        buffers = " and the two prefill buffers" if prefill_overlap else ""
        visit = " and visit" if max(visits) > 1 else ""
        raise ValueError(
            f"{cache_size} expert slots cannot hold one token's experts per layer{visit}"
            f"{buffers}: give at least {floor}"
        )
    if prefill_overlap and cache_size < num_layers * num_experts:
        buffer_size = num_experts
    else:
        buffer_size = 0
    is_dedicated = buffer_placement == "dedicated"
    runs = split_runs(
        cache_size - (2 * buffer_size if is_dedicated else 0),
        visits,
        num_experts,
        top_k,
        counts,
    )
    # By quant type, not row format, which two types can share (GGUF's Q4_0 and Q4_K).
    quants = [[spec.quant for spec in layout.values()] for layout in layouts]
    groups: list[list[int]] = []
    for layer_id, layout in enumerate(layouts):
        group = next((group for group in groups if quants[group[0]] == quants[layer_id]), None)
        if grouping == "unified" and group is not None:
            assert layouts[group[0]] == layout, "the layers of one quant type share a layout"
            group.append(layer_id)
        else:
            groups.append([layer_id])
    pool_slots = [sum(runs[layer_id] for layer_id in group) for group in groups]
    slot_bytes = [sum(spec.nbytes for spec in layouts[group[0]].values()) for group in groups]
    # Widest slots first, so the buffers cover the fewest; then the smallest pools, whose
    # experts their layers miss least.
    order = sorted(
        range(len(groups)),
        key=lambda pool_id: (-slot_bytes[pool_id], pool_slots[pool_id], groups[pool_id]),
    )
    # Every row of a bank is a whole number of its width, so is every offset below.
    widths = {role: math.gcd(*(layout[role].nbytes for layout in layouts)) for role in roles}
    buffer_bytes = {
        role: buffer_size * max(layout[role].nbytes for layout in layouts) for role in roles
    }
    bank_end = {role: 2 * buffer_bytes[role] if is_dedicated else 0 for role in roles}
    pools: list[SlotPool] = []
    first_slot = 0
    for pool_id in order:
        layout, num_slots = layouts[groups[pool_id][0]], pool_slots[pool_id]
        offsets = dict(bank_end)
        volatile_slots = 0
        for role, spec in layout.items():
            bank_end[role] = offsets[role] + num_slots * spec.nbytes
            if not is_dedicated:
                rows_under = -(-(2 * buffer_bytes[role] - offsets[role]) // spec.nbytes)
                volatile_slots = max(volatile_slots, min(max(rows_under, 0), num_slots))
        pools.append(
            SlotPool(
                layers=groups[pool_id],
                layout=layout,
                first_slot=first_slot,
                num_slots=num_slots,
                offsets=offsets,
                volatile_slots=volatile_slots,
            )
        )
        first_slot += num_slots
    return SlotLayout(
        pools=pools,
        buffer_size=buffer_size,
        num_experts=num_experts,
        top_k=top_k,
        buffer_bytes=buffer_bytes,
        bank_bytes={role: max(bank_end[role], 2 * buffer_bytes[role]) for role in roles},
        bank_widths=widths,
        layer_order=layer_order or tuple(range(num_layers)),
    )


def initial_experts(layout: SlotLayout, counts: np.ndarray | None) -> list[int]:
    """Flat ids filling every pool with its layers' most routed experts (the lowest-numbered,
    layer by layer, without counts), coldest first: an overlaid buffer covers a pool's first
    slots."""
    num_experts = layout.num_experts
    flat_ids: list[int] = []
    for pool in layout.pools:
        pairs = [(layer_id, expert) for expert in range(num_experts) for layer_id in pool.layers]
        if counts is not None:
            pairs.sort(key=lambda pair: (-counts[pair], pair))
        flat_ids += [
            layer_id * num_experts + expert
            for layer_id, expert in reversed(pairs[: pool.num_slots])
        ]
    return flat_ids


__all__ = [
    "HOT_EXPERTS_FILE",
    "MoeCachePolicy",
    "MoePoolGrouping",
    "MoePoolSlots",
    "PrefillBufferPlacement",
    "SlotLayout",
    "SlotPool",
    "VictimMemoryKind",
    "bank_layouts",
    "find_expert_counts",
    "initial_experts",
    "layer_visits",
    "min_cache_size",
    "plan_slot_layout",
    "read_expert_counts",
]
