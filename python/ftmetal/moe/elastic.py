"""Elastic expert banks (FTMETAL_DECODE_SLOTS): prefill with the slots that fit beside a wide
chunk's activations, then decode with more over the same memory, no row moved.
"""

from __future__ import annotations

import math
import mmap
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from ftmetal.command_graph import _C as graph_C
from ftmetal.env import read_env
from ftmetal.moe.slot_pools import SlotLayout

# The chunk whose activation reserve the decode slots are planned beside.
DECODE_RESERVE_TOKENS = 512
# Warm fill reads in flight, the other IO threads kept for decode's misses.
WARM_READS = 2
# Decode tokens a request runs on the prefill slots before the pool grows: a shorter reply
# pays neither the grow nor the next prefill's shrink.
GROW_AFTER = 16
# Split banks: a shrunk extension's placeholder bytes, above the page its rows start inside.
PLACEHOLDER_BYTES = 4 * mmap.PAGESIZE


@dataclass(frozen=True)
class ElasticSettings:
    """FTMETAL_DECODE_SLOTS (None: auto), FTMETAL_DECODE_WARM, FTMETAL_DECODE_WARM_READS,
    FTMETAL_DECODE_GROW_AFTER and FTMETAL_DECODE_SPLIT."""

    slots: int | None
    warm: bool
    warm_reads: int
    grow_after: int
    # The decode-only slots in extension banks of their own (off by default): a pool change maps
    # or frees only them, and every prefill runs on the prefill slots.
    split: bool = False


def elastic_settings() -> ElasticSettings | None:
    """The environment's elastic settings, None when FTMETAL_DECODE_SLOTS is unset or 0."""
    value = read_env("DECODE_SLOTS")
    if value is None or value == "0":
        return None
    slots = None if value == "auto" else int(value)
    if slots is not None and slots < 0:
        raise ValueError(f"FTMETAL_DECODE_SLOTS must be auto or a slot count, got {value}")
    warm_reads = int(read_env("DECODE_WARM_READS") or WARM_READS)
    if warm_reads < 1:
        raise ValueError("FTMETAL_DECODE_WARM_READS must be positive")
    grow_after = int(read_env("DECODE_GROW_AFTER") or GROW_AFTER)
    if grow_after < 1:
        raise ValueError("FTMETAL_DECODE_GROW_AFTER must be positive")
    return ElasticSettings(
        slots,
        read_env("DECODE_WARM") != "0",
        warm_reads,
        grow_after,
        read_env("DECODE_SPLIT") == "1",
    )


def check_elastic_layouts(prefill: SlotLayout, decode: SlotLayout) -> None:
    """Both layouts must place every row at one address, the decode one only longer."""
    if len(prefill.pools) != 1 or len(decode.pools) != 1:
        raise ValueError("FTMETAL_DECODE_SLOTS needs one pool of slots (--moe-pool unified)")
    small, large = prefill.pools[0], decode.pools[0]
    if (
        small.layers != large.layers
        or small.layout != large.layout
        or small.first_slot != 0
        or large.first_slot != 0
        or small.offsets != large.offsets
        or small.volatile_slots != large.volatile_slots
        or prefill.buffer_size != decode.buffer_size
        or prefill.buffer_bytes != decode.buffer_bytes
        or prefill.bank_widths != decode.bank_widths
        or prefill.layer_order != decode.layer_order
        or prefill.max_lookup_tokens != decode.max_lookup_tokens
        or small.num_slots >= large.num_slots
    ):
        raise ValueError("FTMETAL_DECODE_SLOTS: the decode slots do not extend the prefill slots")


def page_end(nbytes: int) -> int:
    """nbytes rounded up to whole VM pages, where a no-copy mapping ends."""
    return -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE


class ElasticBanks:
    """The banks' memory ranges and their prefill and decode mappings."""

    def __init__(self, prefill: SlotLayout, decode: SlotLayout, settings: ElasticSettings) -> None:
        check_elastic_layouts(prefill, decode)
        if settings.split:
            (small,) = prefill.pools
            for role, spec in small.layout.items():
                if prefill.bank_bytes[role] != small.offsets[role] + small.num_slots * spec.nbytes:
                    raise ValueError(
                        "FTMETAL_DECODE_SPLIT: the prefill buffers outgrow the prefill slots"
                    )
        self.prefill = prefill
        self.decode = decode
        self.settings = settings
        self.addresses = {
            role: graph_C.region_allocate(num_bytes)
            for role, num_bytes in decode.bank_bytes.items()
        }

    def layout(self, decode: bool) -> SlotLayout:
        return self.decode if decode else self.prefill

    def arrays(self, decode: bool) -> dict[str, mx.array]:
        """The banks mapped at the decode or the prefill length."""
        layout = self.layout(decode)
        return {
            role: graph_C.region_array(self.addresses[role], num_bytes, layout.bank_widths[role])
            for role, num_bytes in layout.bank_bytes.items()
        }

    def ext_banks(self) -> dict[str, mx.array]:
        """Split banks: each role's rows of the decode-only slots [decode - prefill slots, ...],
        on a no-copy buffer from the page holding the first of them; the base banks are
        arrays(decode=False), and the same host range holds both, so a slot's address is
        unchanged."""
        (small,), (large,) = self.prefill.pools, self.decode.pools
        num_slots = large.num_slots - small.num_slots
        ext: dict[str, mx.array] = {}
        for role, spec in large.layout.items():
            begin = small.offsets[role] + small.num_slots * spec.nbytes
            first_page = begin - begin % mmap.PAGESIZE
            num_bytes = page_end(begin + num_slots * spec.nbytes) - first_page
            width = math.gcd(self.decode.bank_widths[role], mmap.PAGESIZE)
            rows = graph_C.region_array(self.addresses[role] + first_page, num_bytes, width)
            start = (begin - first_page) // width
            ext[role] = (
                rows[start : start + num_slots * spec.nbytes // width]
                .view(spec.dtype)
                .reshape(num_slots, *spec.shape)
            )
        mx.eval(list(ext.values()))
        return ext

    def ext_placeholders(self) -> dict[str, mx.array]:
        """Split banks while the pool is shrunk: each role a few rows of its own buffer, bound
        where the extension was; no lookup takes a slot past the prefill slots then. Each spans
        PLACEHOLDER_BYTES, past any byte offset a graph binds the extension at."""
        (large,) = self.decode.pools
        # One slot count for every role, as the kernels check the extension's.
        rows = max(-(-PLACEHOLDER_BYTES // spec.nbytes) for spec in large.layout.values())
        held = {
            role: mx.zeros((rows, *spec.shape), dtype=spec.dtype)
            for role, spec in large.layout.items()
        }
        mx.eval(list(held.values()))
        return held

    def advise_extra(self, is_reusable: bool) -> None:
        """The pages only the decode mapping covers: reclaimable, or in use again."""
        for role, address in self.addresses.items():
            begin = page_end(self.prefill.bank_bytes[role])
            end = page_end(self.decode.bank_bytes[role])
            if end > begin:
                graph_C.region_advise(address + begin, end - begin, is_reusable)

    def warm_order(self, counts: np.ndarray | None, slot_of: np.ndarray) -> list[int]:
        """The absent experts the last prefill forward routed, most routed first, as many as
        the decode-only slots."""
        if counts is None or not self.settings.warm:
            return []
        flat = counts.ravel()
        order = np.argsort(-flat, kind="stable")
        order = order[(flat[order] > 0) & (slot_of[order] < 0)]
        return order[: self.decode.num_slots - self.prefill.num_slots].tolist()


__all__ = [
    "DECODE_RESERVE_TOKENS",
    "GROW_AFTER",
    "WARM_READS",
    "ElasticBanks",
    "ElasticSettings",
    "check_elastic_layouts",
    "elastic_settings",
]
