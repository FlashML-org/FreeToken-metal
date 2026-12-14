"""SWARadixCache: the window-slot currency on the KV radix tree.

Port of FreeToken tests/kvcache/radix/test_swa_radix.py, without its reference model: each
case drives the cache through hand-picked inserts, matches, locks and evictions, and check()
holds it to its own counters and invariants, to the full-slot ledger (every slot handed to an
insert is in the tree or freed, once) and to the window ledger (in every tier, exactly the
slots of the nodes holding it keep a row). Scenarios are written in pages of PAGE tokens and
a WINDOW of two pages; the two-tier ones add a STATE window of one page.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from ftmetal.kvcache.radix_cache import RadixTreeNode
from ftmetal.kvcache.swa_radix_cache import SWARadixCache
from ftmetal.kvcache.window_spans import LiveSpans

PAGE = 4
WINDOW = 8
STATE = 4
# A new full slot's row in tier k is this times k + 1, plus the full slot.
WINDOW_BASE = 1_000_000


@dataclass
class Ledger:
    """The pools behind the cache: full slots handed out and freed, and per tier the row
    behind each full slot that has one."""

    levels: int = 1
    next_slot: int = 0
    freed: list[int] = field(default_factory=list)
    window: list[dict[int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.window = [{} for _ in range(self.levels)]

    def take(self, count: int, first: int, live: LiveSpans) -> np.ndarray:
        """count new full slots for the tokens from first on, with a row in every tier whose
        live spans hold the token."""
        slots = np.arange(self.next_slot, self.next_slot + count, dtype=np.int32)
        self.next_slot += count
        for tier, spans in enumerate(live):
            for lo, hi in spans:
                held = slots[max(lo - first, 0) : max(hi - first, 0)].tolist()
                self.window[tier].update((slot, WINDOW_BASE * (tier + 1) + slot) for slot in held)
        return slots

    def move(self, targets: tuple[np.ndarray, ...], sources: tuple[np.ndarray, ...]) -> None:
        for tier, rows in enumerate(self.window):
            for target, source in zip(targets[tier].tolist(), sources[tier].tolist()):
                assert target not in rows, f"full slot {target} already has a tier {tier} row"
                rows[target] = rows.pop(source)

    def free(self, full: np.ndarray, window: tuple[np.ndarray, ...]) -> None:
        self.freed.extend(full.tolist())
        for tier, slots in enumerate(window):
            for slot in slots.tolist():
                self.window[tier].pop(slot, None)

    def free_rows(self, slots: np.ndarray) -> None:
        """The rows behind slots return in every tier; the full slots stay."""
        self.free(np.array([], dtype=np.int32), (slots,) * self.levels)


def tokens(num_pages: int, first_page: int = 0, page_size: int = PAGE) -> np.ndarray:
    """Pages of distinct tokens: page i is page_size copies of i + 1."""
    return np.repeat(np.arange(first_page + 1, first_page + num_pages + 1), page_size).astype(
        np.int32
    )


def nodes(cache: SWARadixCache) -> list[RadixTreeNode]:
    out: list[RadixTreeNode] = []
    stack = list(cache.root.children.values())
    while stack:
        node = stack.pop()
        out.append(node)
        stack.extend(node.children.values())
    return out


def tombstones(cache: SWARadixCache) -> list[int]:
    """The token lengths of the tombstoned nodes, sorted."""
    return sorted(node.length for node in nodes(cache) if node.swa_tombstone)


def node_at(cache: SWARadixCache, ids: np.ndarray, end: int) -> RadixTreeNode:
    """The node whose key ends at token end of ids."""
    node, prefix_len = cache.root, 0
    while prefix_len < end:
        node = node.children[tuple(ids[prefix_len : prefix_len + cache.page_size].tolist())]
        prefix_len += node.length
    assert prefix_len == end, f"no node boundary at {end}"
    return node


def path(cache: SWARadixCache, ids: np.ndarray) -> list[RadixTreeNode]:
    """The nodes along ids, root-side first."""
    out: list[RadixTreeNode] = []
    node, prefix_len = cache.root, 0
    while prefix_len < len(ids):
        node = node.children[tuple(ids[prefix_len : prefix_len + cache.page_size].tolist())]
        out.append(node)
        prefix_len += node.length
    return out


def path_levels(cache: SWARadixCache, ids: np.ndarray) -> list[tuple[int, int]]:
    """(length, level) of the nodes along ids, root-side first."""
    return [(node.length, node.swa_level) for node in path(cache, ids)]


def check(cache: SWARadixCache, ledger: Ledger) -> None:
    cache.check_integrity()
    tree = [slot for node in nodes(cache) for slot in node.value.tolist()]
    assert len(set(ledger.freed)) == len(ledger.freed), "a full slot was freed twice"
    assert sorted(tree + ledger.freed) == list(range(ledger.next_slot)), "full slots leaked"
    for tier, rows in enumerate(ledger.window):
        held = {slot for node in nodes(cache) if node.swa_level > tier for slot in node.value}
        assert held == set(rows), f"tier {tier}: rows are not behind the nodes holding it"


def insert(
    cache: SWARadixCache,
    ledger: Ledger,
    ids: np.ndarray,
    swa_evicted_seqlen: int = 0,
    reused: np.ndarray | None = None,
    live: LiveSpans | None = None,
) -> np.ndarray:
    """A request's commit: the reused prefix's slots are the tree's, the rest are new and live
    from swa_evicted_seqlen on, or over the live spans of each tier. Returns the slots the
    request supplied."""
    own_from = 0 if reused is None else len(reused)
    spans = (((swa_evicted_seqlen, len(ids)),),) if live is None else live
    own = ledger.take(len(ids) - own_from, own_from, spans)
    slots = own if reused is None else np.concatenate([reused, own])
    inserted = cache.insert(ids, slots, swa_evicted_seqlen, update_kv_after_len=own_from, live=live)
    ledger.move(inserted.window_targets, inserted.window_sources)
    ledger.free(inserted.freed, (inserted.freed,) * cache.levels)
    check(cache, ledger)
    return slots


def chain(cache: SWARadixCache, ledger: Ledger, num_pages: int) -> np.ndarray:
    """One live single-page node per page, each commit reusing the one before."""
    ids = tokens(num_pages)
    for end in range(PAGE, len(ids) + 1, PAGE):
        match = cache.match_prefix(ids[:end])
        insert(cache, ledger, ids[:end], reused=match.kv_indices)
    return ids


class MatchCase(NamedTuple):
    label: str
    page_size: int
    window: int
    # One commit of num_tokens whose first swa_evicted_seqlen tokens slid out of its window.
    num_tokens: int
    swa_evicted_seqlen: int
    query_len: int
    cached_len: int


MATCH_CASES = [
    MatchCase("live path shorter than the window", 4, 8, 4, 0, 4, 4),
    MatchCase("live path, query past the tree", 4, 8, 16, 0, 24, 16),
    MatchCase("live run after the tombstone covers the window", 4, 8, 16, 8, 16, 16),
    MatchCase("live run after the tombstone is short", 4, 8, 16, 8, 12, 0),
    MatchCase("query ends in the tombstone", 4, 8, 16, 8, 8, 0),
    MatchCase("token pages, run of exactly the window", 1, 4, 10, 4, 8, 8),
    MatchCase("token pages, run one short of the window", 1, 4, 10, 4, 7, 0),
    MatchCase("unaligned query is matched by whole pages", 4, 8, 16, 0, 15, 12),
]


def test_match_truncates_to_a_windowed_safe_boundary() -> None:
    for case in MATCH_CASES:
        cache, ledger = SWARadixCache(case.page_size, case.window), Ledger()
        ids = tokens(case.num_tokens // case.page_size, page_size=case.page_size)
        slots = insert(cache, ledger, ids, case.swa_evicted_seqlen)
        query = np.concatenate([ids, tokens(4, 50, case.page_size)])[: case.query_len]
        match = cache.match_prefix(query)
        assert match.cached_len == case.cached_len, case.label
        assert match.kv_indices.tolist() == slots[: case.cached_len].tolist(), case.label
        check(cache, ledger)


def test_the_run_before_a_tombstone_commits_at_its_parent() -> None:
    """A: 3 live pages, B: 1 tombstoned page, C: 2 live pages. A covers the window on its own,
    so a match past B keeps A even when C's run is short."""
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = tokens(6)
    insert(cache, ledger, ids)
    cache.match_prefix(ids[: 4 * PAGE])  # node boundaries at 4 pages
    head = cache.match_prefix(ids[: 3 * PAGE])  # and at 3
    lock = cache.inc_lock(head.node)  # spares A from the trim
    ledger.free_rows(cache.trim_head_swa(ids, 4 * PAGE))
    cache.dec_lock(head.node, *lock)
    assert tombstones(cache) == [PAGE]
    check(cache, ledger)

    assert cache.match_prefix(ids).cached_len == 6 * PAGE
    assert cache.match_prefix(ids[: 5 * PAGE]).cached_len == 3 * PAGE
    assert cache.match_prefix(ids[: 4 * PAGE]).cached_len == 3 * PAGE
    check(cache, ledger)


def test_insert_tombstones_the_out_of_window_head() -> None:
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    insert(cache, ledger, tokens(3), swa_evicted_seqlen=PAGE)
    assert tombstones(cache) == [PAGE]
    assert (cache.full_evictable, cache.swa_evictable) == (3 * PAGE, 2 * PAGE)


def test_insert_revives_a_tombstone_whole_or_from_the_frontier() -> None:
    # Whole: the request's window slots are live over the tombstone.
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = chain(cache, ledger, 3)
    cache.match_prefix(ids)  # stamps the root-side page oldest
    ledger.free(*cache.evict_swa(1))
    head = node_at(cache, ids, PAGE)
    stale = head.value.tolist()
    assert head.swa_tombstone
    fresh = insert(cache, ledger, ids, swa_evicted_seqlen=0)
    assert not head.swa_tombstone and head.value.tolist() == fresh[:PAGE].tolist()
    assert set(stale) <= set(ledger.freed)
    assert set(fresh[PAGE:].tolist()) <= set(ledger.freed)

    # From the frontier: the head stays a tombstone, the tail past the frontier is revived.
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = tokens(4)
    first = insert(cache, ledger, ids, swa_evicted_seqlen=3 * PAGE)
    second = insert(cache, ledger, ids, swa_evicted_seqlen=2 * PAGE)
    assert tombstones(cache) == [2 * PAGE]
    tail = node_at(cache, ids, 3 * PAGE)
    assert not tail.swa_tombstone and tail.value.tolist() == second[2 * PAGE : 3 * PAGE].tolist()
    assert set(first[2 * PAGE : 3 * PAGE].tolist()) <= set(ledger.freed)


def test_a_tombstone_below_the_frontier_is_not_revived() -> None:
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = chain(cache, ledger, 4)
    cache.match_prefix(ids)
    ledger.free(*cache.evict_swa(2 * PAGE))
    assert tombstones(cache) == [PAGE, PAGE]
    stale = node_at(cache, ids, PAGE).value.tolist()
    fresh = insert(cache, ledger, ids, swa_evicted_seqlen=PAGE)  # page 0 is below it
    assert tombstones(cache) == [PAGE]
    assert node_at(cache, ids, PAGE).value.tolist() == stale
    assert set(fresh[:PAGE].tolist()) <= set(ledger.freed)


def test_a_full_locked_tombstone_keeps_its_full_slots_and_takes_the_window() -> None:
    """A running request reads the tombstones' full slots: the insert revives them with the
    request's window slots moved behind them and frees only the request's full copies."""
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = chain(cache, ledger, 4)
    held = cache.match_prefix(ids)
    lock = cache.inc_lock(held.node)  # swa-locks the last two pages, full-locks all four
    ledger.free(*cache.evict_swa(10 * PAGE))
    assert tombstones(cache) == [PAGE, PAGE]
    locked = node_at(cache, ids, 2 * PAGE).value.tolist()
    fresh = insert(cache, ledger, ids, swa_evicted_seqlen=PAGE)
    assert tombstones(cache) == [PAGE]  # page 0 is behind the request's frontier
    assert node_at(cache, ids, 2 * PAGE).value.tolist() == locked
    assert [ledger.window[0][slot] for slot in locked] == (
        WINDOW_BASE + fresh[PAGE : 2 * PAGE]
    ).tolist()
    assert set(fresh.tolist()) <= set(ledger.freed)
    cache.dec_lock(held.node, *lock)
    check(cache, ledger)

    # The request's frontier inside a locked tombstone: the head stays one, the tail keeps
    # its full slots and takes the window.
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = tokens(4)
    first = insert(cache, ledger, ids, swa_evicted_seqlen=3 * PAGE)
    leaf = node_at(cache, ids, 4 * PAGE)
    lock = cache.inc_lock(leaf)  # a reader whose window is past the tombstone
    second = insert(cache, ledger, ids, swa_evicted_seqlen=PAGE)
    assert tombstones(cache) == [PAGE]
    tail = node_at(cache, ids, 3 * PAGE)
    assert tail.value.tolist() == first[PAGE : 3 * PAGE].tolist()
    window = [ledger.window[0][slot] for slot in tail.value.tolist()]
    assert window == (WINDOW_BASE + second[PAGE : 3 * PAGE]).tolist()
    assert set(second.tolist()) <= set(ledger.freed)
    cache.dec_lock(leaf, *lock)
    check(cache, ledger)


def test_insert_within_the_reused_prefix_frees_nothing() -> None:
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = chain(cache, ledger, 3)
    match = cache.match_prefix(ids)
    lock = cache.inc_lock(match.node)
    inserted = cache.insert(ids, match.kv_indices, 0, update_kv_after_len=len(ids))
    assert (inserted.prefix_len, inserted.freed.tolist()) == (len(ids), [])
    cache.dec_lock(match.node, *lock)
    check(cache, ledger)


def test_a_split_keeps_the_tombstone_and_moves_the_lock_boundary() -> None:
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = tokens(3)
    insert(cache, ledger, ids, swa_evicted_seqlen=2 * PAGE)
    other = np.concatenate([ids[:PAGE], tokens(1, 9)])
    assert cache.match_prefix(other).cached_len == 0  # splits the tombstone
    assert tombstones(cache) == [PAGE, PAGE]
    check(cache, ledger)

    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = tokens(3)
    insert(cache, ledger, ids)
    held = cache.match_prefix(ids)
    lock = cache.inc_lock(held.node)
    assert lock[0] is not None and cache.swa_protected == 3 * PAGE
    cache.match_prefix(other)  # splits the locked node at page 1
    assert len(nodes(cache)) == 2
    cache.dec_lock(held.node, *lock)
    assert (cache.full_protected, cache.swa_protected) == (0, 0)
    check(cache, ledger)


def test_a_window_lock_pins_one_window_and_releases_only_its_own() -> None:
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = chain(cache, ledger, 4)
    short = cache.match_prefix(ids[:PAGE])
    # The live path is shorter than the window; one tier has no inner lock.
    assert cache.inc_lock(short.node) == (None, None)
    assert cache.swa_protected == PAGE
    cache.dec_lock(short.node, None)

    deep = cache.match_prefix(ids)
    shallow = cache.match_prefix(ids[: 2 * PAGE])
    (deep_uuid, _), (shallow_uuid, _) = cache.inc_lock(deep.node), cache.inc_lock(shallow.node)
    assert None not in (deep_uuid, shallow_uuid) and deep_uuid != shallow_uuid
    assert (cache.full_protected, cache.swa_protected) == (4 * PAGE, 4 * PAGE)
    cache.dec_lock(deep.node, deep_uuid)
    assert (cache.full_protected, cache.swa_protected) == (2 * PAGE, 2 * PAGE)
    cache.dec_lock(shallow.node, shallow_uuid)
    assert (cache.full_protected, cache.swa_protected) == (0, 0)
    check(cache, ledger)


def test_evict_full_takes_unlocked_leaves_and_cascades_through_tombstones() -> None:
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = chain(cache, ledger, 3)
    held = cache.match_prefix(ids)
    lock = cache.inc_lock(held.node)
    ledger.free(*cache.evict_full(100))
    assert ledger.freed == []  # the only leaf is locked
    cache.dec_lock(held.node, *lock)

    cache.match_prefix(ids[:PAGE])  # the root-side node is the newest, still the leaf goes
    ledger.free(*cache.evict_full(PAGE))
    assert cache.full_evictable == 2 * PAGE
    check(cache, ledger)

    ids = chain(cache, ledger, 3)
    cache.match_prefix(ids)
    ledger.free(*cache.evict_swa(2 * PAGE))  # tombstones the two internal nodes
    assert tombstones(cache) == [PAGE, PAGE]
    ledger.free(*cache.evict_full(PAGE))  # the leaf, then the tombstones it exposes
    assert nodes(cache) == []
    check(cache, ledger)


def test_evict_swa_tombstones_internal_nodes_in_place_and_frees_leaves() -> None:
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = chain(cache, ledger, 3)
    cache.match_prefix(ids)
    ledger.free(*cache.evict_swa(1))
    assert tombstones(cache) == [PAGE] and ledger.freed == []
    match = cache.match_prefix(ids)  # the live tail covers the window: the KV is still served
    assert match.cached_len == 3 * PAGE
    check(cache, ledger)

    # Match recency, not insert order: the stale node goes, not the freshly matched head.
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = chain(cache, ledger, 4)
    cache.match_prefix(ids[: 2 * PAGE])
    ledger.free(*cache.evict_swa(1))
    assert node_at(cache, ids, 3 * PAGE).swa_tombstone
    check(cache, ledger)

    # A free leaf goes with its full KV, and the tombstone it exposes after it.
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = chain(cache, ledger, 2)
    cache.match_prefix(ids)
    ledger.free(*cache.evict_swa(2 * PAGE))
    assert nodes(cache) == []
    check(cache, ledger)


def test_trim_head_swa_keeps_the_window_and_skips_what_it_must() -> None:
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = chain(cache, ledger, 4)
    held = cache.match_prefix(ids)
    lock = cache.inc_lock(held.node)
    assert cache.trim_head_swa(ids, 0).tolist() == []
    # Asked for the whole path: the locked window and the leaf stay live.
    ledger.free_rows(cache.trim_head_swa(ids, 4 * PAGE))
    assert tombstones(cache) == [PAGE, PAGE]
    assert cache.trim_head_swa(ids, 4 * PAGE).tolist() == []  # tombstones are skipped
    cache.dec_lock(held.node, *lock)
    check(cache, ledger)
    match = cache.match_prefix(ids)
    assert match.cached_len == 4 * PAGE and cache.full_evictable == 4 * PAGE


def test_pressure_returns_every_slot_exactly_once() -> None:
    cache, ledger = SWARadixCache(PAGE, WINDOW), Ledger()
    ids = chain(cache, ledger, 6)
    insert(cache, ledger, np.concatenate([ids[: 2 * PAGE], tokens(3, 20)]), PAGE)
    cache.match_prefix(ids)
    for _ in range(40):
        if cache.swa_evictable == 0:
            break
        ledger.free(*cache.evict_swa(PAGE))
        check(cache, ledger)
    for _ in range(40):
        if cache.full_evictable == 0:
            break
        ledger.free(*cache.evict_full(PAGE))
        check(cache, ledger)
    assert nodes(cache) == [] and ledger.window == [{}]


def both(lo: int, hi: int, state_lo: int) -> LiveSpans:
    """Window K/V live over [lo, hi), state rows over [state_lo, hi)."""
    return (((lo, hi),), ((state_lo, hi),))


class TierMatchCase(NamedTuple):
    label: str
    # One commit of four pages with these live spans.
    live: LiveSpans
    query_len: int
    cached_len: int


TIER_MATCH_CASES = [
    TierMatchCase("both tiers live back to the root", both(0, 16, 0), 8, 8),
    TierMatchCase("state rows on the last page only", both(0, 16, 12), 16, 16),
    TierMatchCase("no state rows behind the cut", both(0, 16, 12), 12, 0),
    TierMatchCase("state window covered, K/V window short", both(12, 16, 12), 16, 0),
    TierMatchCase("both windows covered after a tombstone", both(8, 16, 12), 16, 16),
]


def test_a_match_needs_every_tier_window_behind_it() -> None:
    for case in TIER_MATCH_CASES:
        cache, ledger = SWARadixCache(PAGE, (WINDOW, STATE)), Ledger(levels=2)
        ids = tokens(4)
        slots = insert(cache, ledger, ids, live=case.live)
        match = cache.match_prefix(ids[: case.query_len])
        assert match.cached_len == case.cached_len, case.label
        assert match.kv_indices.tolist() == slots[: case.cached_len].tolist(), case.label
        check(cache, ledger)


def test_insert_raises_an_unlocked_node_where_the_request_holds_more_tiers() -> None:
    cache, ledger = SWARadixCache(PAGE, (WINDOW, STATE)), Ledger(levels=2)
    ids = tokens(4)
    first = insert(cache, ledger, ids, live=both(0, 16, 12))
    assert path_levels(cache, ids) == [(3 * PAGE, 1), (PAGE, 2)]
    second = insert(cache, ledger, ids, live=both(0, 16, 8))
    # Split at the request's level change: the head keeps its slots, the tail adopts.
    assert path_levels(cache, ids) == [(2 * PAGE, 1), (PAGE, 2), (PAGE, 2)]
    assert node_at(cache, ids, 2 * PAGE).value.tolist() == first[: 2 * PAGE].tolist()
    assert node_at(cache, ids, 3 * PAGE).value.tolist() == second[2 * PAGE : 3 * PAGE].tolist()
    assert set(first[2 * PAGE : 3 * PAGE].tolist()) <= set(ledger.freed)
    assert set(second[: 2 * PAGE].tolist()) | set(second[3 * PAGE :].tolist()) <= set(ledger.freed)


def test_a_full_locked_node_takes_the_rows_of_the_tiers_it_lacks() -> None:
    # A locked tombstone under a request at levels 0, 1 and 2: one piece per level, each
    # keeping the tree's full slots and taking the request's rows of the missing tiers.
    cache, ledger = SWARadixCache(PAGE, (WINDOW, STATE)), Ledger(levels=2)
    ids = tokens(4)
    first = insert(cache, ledger, ids, live=both(12, 16, 12))
    leaf = node_at(cache, ids, 4 * PAGE)
    lock = cache.inc_lock(leaf)
    second = insert(cache, ledger, ids, live=both(4, 16, 8))
    assert path_levels(cache, ids) == [(PAGE, 0), (PAGE, 1), (PAGE, 2), (PAGE, 2)]
    assert np.concatenate([node.value for node in path(cache, ids)]).tolist() == first.tolist()
    for tier, span in ((0, slice(PAGE, 3 * PAGE)), (1, slice(2 * PAGE, 3 * PAGE))):
        rows = [ledger.window[tier][slot] for slot in first[span].tolist()]
        assert rows == (WINDOW_BASE * (tier + 1) + second[span]).tolist()
    assert set(second.tolist()) <= set(ledger.freed)
    cache.dec_lock(leaf, *lock)
    check(cache, ledger)

    # A window-locked node that has its K/V: only the state rows move, its own K/V stays.
    cache, ledger = SWARadixCache(PAGE, (WINDOW, STATE)), Ledger(levels=2)
    first = insert(cache, ledger, ids, live=both(0, 16, 12))
    leaf = node_at(cache, ids, 4 * PAGE)
    lock = cache.inc_lock(leaf)
    assert lock[0] is not None and cache.window_protected == [4 * PAGE, PAGE]
    second = insert(cache, ledger, ids, live=both(0, 16, 8))
    assert path_levels(cache, ids) == [(2 * PAGE, 1), (PAGE, 2), (PAGE, 2)]
    raised = first[2 * PAGE : 3 * PAGE]
    assert node_at(cache, ids, 3 * PAGE).value.tolist() == raised.tolist()
    assert [ledger.window[0][slot] for slot in raised.tolist()] == (WINDOW_BASE + raised).tolist()
    moved = (2 * WINDOW_BASE + second[2 * PAGE : 3 * PAGE]).tolist()
    assert [ledger.window[1][slot] for slot in raised.tolist()] == moved
    # The lock holds the state rows of its own window only: the raised page's can go.
    assert cache.window_protected == [4 * PAGE, PAGE]
    assert cache.window_evictable == [0, PAGE]
    cache.dec_lock(leaf, *lock)
    assert cache.window_protected == [0, 0]
    check(cache, ledger)


def test_evict_window_drops_a_tier_in_place_and_unlinks_a_leaf_that_resumes_nowhere() -> None:
    cache, ledger = SWARadixCache(PAGE, (WINDOW, STATE)), Ledger(levels=2)
    ids = tokens(4)
    insert(cache, ledger, ids, live=both(0, 16, 0))
    for end in (PAGE, 2 * PAGE, 3 * PAGE):
        cache.match_prefix(ids[:end])  # one node per page
    cache.match_prefix(ids)  # stamps the root-side page oldest

    ledger.free(*cache.evict_window(2, 1))  # the state rows of the oldest node, nothing else
    assert path_levels(cache, ids) == [(PAGE, 1), (PAGE, 2), (PAGE, 2), (PAGE, 2)]
    assert ledger.freed == [] and len(ledger.window[0]) == 4 * PAGE
    check(cache, ledger)
    assert cache.match_prefix(ids[:PAGE]).cached_len == 0  # no state rows behind this cut
    assert cache.match_prefix(ids).cached_len == 4 * PAGE

    ledger.free(*cache.evict_swa(1))  # the K/V tier takes the shorter tiers with it
    assert path_levels(cache, ids)[0] == (PAGE, 0)
    check(cache, ledger)

    # Internal nodes drop the tier; the free leaf goes whole, and so does every node it
    # exposes, none of which resumes.
    ledger.free(*cache.evict_window(2, 100))
    assert nodes(cache) == [] and ledger.window == [{}, {}]
    check(cache, ledger)


def test_pressure_on_two_tiers_returns_every_row_exactly_once() -> None:
    cache, ledger = SWARadixCache(PAGE, (WINDOW, STATE)), Ledger(levels=2)
    ids = tokens(6)
    insert(cache, ledger, ids, live=both(8, 24, 20))
    branch = np.concatenate([ids[: 2 * PAGE], tokens(3, 20)])
    insert(cache, ledger, branch, live=both(4, 20, 16))
    cache.match_prefix(ids)
    for level in (2, 1):
        for _ in range(40):
            if cache.window_evictable[level - 1] == 0:
                break
            ledger.free(*cache.evict_window(level, PAGE))
            check(cache, ledger)
    for _ in range(40):
        if cache.full_evictable == 0:
            break
        ledger.free(*cache.evict_full(PAGE))
        check(cache, ledger)
    assert nodes(cache) == [] and ledger.window == [{}, {}]


def test_a_lock_pins_the_state_rows_of_its_own_window_only() -> None:
    """Three resume points inside one K/V window, as short turns leave them: a lock on the
    last holds the K/V of all eight pages and the state rows behind itself alone, so the older
    points' rows can be evicted while it runs; two locks ending in one node, one of them taken
    before the node split, each release their own."""
    cache, ledger = SWARadixCache(PAGE, (4 * WINDOW, STATE)), Ledger(levels=2)
    ids = tokens(8)
    points = ((PAGE, 2 * PAGE), (3 * PAGE, 4 * PAGE), (6 * PAGE, 8 * PAGE))
    insert(cache, ledger, ids, live=(((0, 8 * PAGE),), points))
    old = [(PAGE, 1), (PAGE, 2), (PAGE, 1), (PAGE, 2), (2 * PAGE, 1)]
    assert path_levels(cache, ids) == [*old, (2 * PAGE, 2)]
    leaf = node_at(cache, ids, 8 * PAGE)
    first = cache.inc_lock(leaf)
    assert cache.window_protected == [8 * PAGE, 2 * PAGE]
    assert cache.window_evictable == [0, 2 * PAGE]

    ledger.free(*cache.evict_window(2, 100))
    assert ledger.freed == [] and len(ledger.window[0]) == 8 * PAGE
    assert path_levels(cache, ids) == [*[(length, 1) for length, _ in old], (2 * PAGE, 2)]
    assert cache.match_prefix(ids).cached_len == 8 * PAGE
    check(cache, ledger)

    cache.match_prefix(ids[: 7 * PAGE])  # splits the locked node
    second = cache.inc_lock(leaf)
    assert leaf.length == PAGE and cache.window_protected == [8 * PAGE, 2 * PAGE]
    cache.dec_lock(leaf, *first)
    assert cache.window_protected == [8 * PAGE, PAGE]
    cache.dec_lock(leaf, *second)
    assert cache.window_protected == [0, 0]
    check(cache, ledger)
