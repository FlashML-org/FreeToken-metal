"""SWA radix prefix cache: KV pages plus the window rows behind them.

Port of FreeToken kvcache/swa_radix_cache.py (SWARadixCache, SWACacheHandle). A node's value
(full-pool slots) is canonical; its window rows sit behind the pools' full->row mappings and
are freed on their own as tokens slide out of a window. A model may keep several windows:
windows lists them longest first, tier k holds the rows a resume needs for the last
windows[k] tokens (tier 0 is the window K/V, the later ones window states), and tiers nest,
so a node carries one swa_level, the number of its live tiers; level 0 is a tombstone that
keeps only its full KV. A match is reusable up to the deepest node that has, for every tier,
that tier's window of live tokens behind it, or a path live in that tier back to the root.
Two-tier lock (full ref >= swa ref; the swa lock covers the longest window and ends at the
swa_uuid node) and two-tier eviction (full: unlocked leaves; window: unlocked nodes holding
the tier, internal ones dropped to the level below in place, a free leaf unlinked). A match
stamps its path with timestamps decreasing toward the root, so the
window pass takes root-side nodes first. The cache stores slot ids only; the caller frees
and moves the rows in the pools. Divergences: host numpy arrays; dec_lock has no skip_swa
and there is no revive counter (neither has a caller); check_integrity recomputes the size
counters; a node whose full KV a running request locks is revived too, keeping its full
slots and taking over the incoming request's rows of the tiers it lacks, and is split where
the request's level changes (SGLang's _recover_tombstone_keeping_locked_full, per tier),
where FreeToken leaves it as it is and skips the prefill commit (has_locked_tombstone); the
swa lock holds the first tier only, and the tiers past it are locked over the second window
behind the locked node (swa ref >= inner ref, ending at the swa_inner_uuid node), the rows a
resume reads, where FreeToken locks every tier over the longest window: there every resume
point of a conversation's last window keeps its state rows from eviction while a turn runs,
and short turns exhaust a pool sized by a resume point's share of the window.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ftmetal.kvcache.radix_cache import EMPTY_IDS, RadixTreeNode, align_down, page_key
from ftmetal.kvcache.window_spans import LiveSpans, level_at, segments

# A match or insert event's clock reading is scaled by this, leaving room below it for the
# per-depth offsets of one path stamp.
EVENT_STRIDE = 1 << 24


@dataclass
class SWACacheHandle:
    """A locked matched prefix: the lock target node, the KV slots of [0, cached_len) and the
    two lock boundaries CacheManager.lock records for the unlock."""

    cached_len: int
    node: RadixTreeNode
    kv_indices: np.ndarray
    swa_uuid: int | None = None
    inner_uuid: int | None = None


class SWAMatch(NamedTuple):
    # KV slots of [0, cached_len).
    kv_indices: np.ndarray
    # Truncated to the deepest windowed-safe boundary on the matched path.
    cached_len: int
    # The matched node (lock target); the root on a miss.
    node: RadixTreeNode


class SWAInsertResult(NamedTuple):
    # Length already cached before the insert.
    prefix_len: int
    # Full slots the caller frees in every pool: the tree's displaced slots and the request's
    # duplicates.
    freed: np.ndarray
    # Per tier: the caller first moves the rows behind window_sources (request slots, among
    # freed) to window_targets (the tree's full slots of a locked node the insert revived).
    window_targets: tuple[np.ndarray, ...]
    window_sources: tuple[np.ndarray, ...]


class SWAEvictResult(NamedTuple):
    # Full slots that left the tree; their pages return to the free list.
    kv_indices: np.ndarray
    # Per tier: full slots whose rows return to that tier's pool.
    window_indices: tuple[np.ndarray, ...]

    @property
    def swa_indices(self) -> np.ndarray:
        return self.window_indices[0]


def concat(parts: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(parts) if parts else EMPTY_IDS


class SWARadixCache:
    def __init__(self, page_size: int, sliding_window: int | tuple[int, ...]) -> None:
        windows = (sliding_window,) if isinstance(sliding_window, int) else sliding_window
        assert windows and all(window > 0 for window in windows), (
            "the SWA radix cache needs a sliding window"
        )
        assert all(longer > shorter for longer, shorter in zip(windows, windows[1:])), (
            f"windows must be longest first: {windows}"
        )
        self.page_size = page_size
        self.windows = windows
        self.levels = len(windows)
        self.sliding_window = windows[0]
        self.root = RadixTreeNode(page_size)
        self.root.ref_count = 1  # the root is always protected
        self.full_evictable = 0
        self.full_protected = 0
        # Per tier: tokens of the nodes holding it, unlocked and window-locked.
        self.window_evictable = [0] * self.levels
        self.window_protected = [0] * self.levels
        # A logical clock, so stamps never tie.
        self.clock = 0
        self.last_swa_uuid = 0

    @property
    def swa_evictable(self) -> int:
        return self.window_evictable[0]

    @property
    def swa_protected(self) -> int:
        return self.window_protected[0]

    def match_prefix(self, input_ids: np.ndarray) -> SWAMatch:
        """The matched prefix, truncated to the deepest node end where every tier has its
        window of live tokens behind it (any depth while the path is live in that tier)."""
        node = self.root
        values: list[np.ndarray] = []
        runs = [math.inf] * self.levels
        best_count, best_node = 0, self.root
        prefix_len = 0
        while prefix_len < len(input_ids):
            child = node.children.get(page_key(input_ids[prefix_len:], self.page_size))
            if child is None:
                break
            # The key lookup matched a whole page, so match_len >= page_size.
            match_len = align_down(child.get_match_len(input_ids[prefix_len:]), self.page_size)
            partial = match_len < child.length
            if partial:
                child = child.split_at(match_len)
            values.append(child.value)
            for tier in range(self.levels):
                runs[tier] = runs[tier] + child.length if child.swa_level > tier else 0
            if all(run >= window for run, window in zip(runs, self.windows)):
                best_count, best_node = len(values), child
            node = child
            prefix_len += match_len
            if partial:
                break
        self.stamp_path(best_node)
        kv_indices = concat(values[:best_count])
        return SWAMatch(kv_indices, len(kv_indices), best_node)

    def insert(
        self,
        input_ids: np.ndarray,
        kv_indices: np.ndarray,
        swa_evicted_seqlen: int = 0,
        update_kv_after_len: int = 0,
        live: LiveSpans | None = None,
    ) -> SWAInsertResult:
        """Insert the page-aligned prefix with the request's full slots kv_indices.

        Nodes past update_kv_after_len (the request's reused prefix) meet the request's own
        slots, whose window slots are live from swa_evicted_seqlen on (the request freed the
        ones below); a tree with window states takes live instead, the page-aligned spans
        where the request's rows are live in each tier. A node there below the request's
        level is revived, split where the request's level changes: by adopting the request's
        slots, or, while a running request reads the node's full slots, by moving the
        request's rows of the missing tiers behind them. The new suffix gets the request's
        level; with swa_evicted_seqlen its last page stays live.
        """
        insert_len = align_down(len(input_ids), self.page_size)
        input_ids, kv_indices = input_ids[:insert_len], kv_indices[:insert_len]
        frontier = live is None
        if live is None:
            assert self.levels == 1, "a tree with window states takes the request's live spans"
            live = (((swa_evicted_seqlen, insert_len),),)
        assert len(live) == self.levels, f"live spans of {len(live)} tiers, tree has {self.levels}"
        freed: list[np.ndarray] = []
        targets: list[list[np.ndarray]] = [[] for _ in range(self.levels)]
        sources: list[list[np.ndarray]] = [[] for _ in range(self.levels)]
        node = self.root
        total = 0
        while total < insert_len:
            child = node.children.get(page_key(input_ids[total:], self.page_size))
            if child is None:
                break
            match_len = align_down(child.get_match_len(input_ids[total:]), self.page_size)
            partial = match_len < child.length
            if partial:
                child = child.split_at(match_len)
            if update_kv_after_len < total + match_len:
                for piece, start in self.split_at(child, total, live):
                    incoming = kv_indices[start : start + piece.length].copy()
                    level = level_at(start, live)
                    if level <= piece.swa_level:
                        # The tree's slots are canonical and hold every tier the request
                        # has here: drop the request's copy.
                        freed.append(incoming)
                        continue
                    if piece.ref_count > 0:
                        for tier in range(piece.swa_level, level):
                            targets[tier].append(piece.value)
                            sources[tier].append(incoming)
                        freed.append(incoming)
                    else:
                        freed.append(piece.value)
                        piece.set_key_value(piece.key, incoming)
                    self.set_level(piece, level)
                    piece.timestamp = self.tick()
            total += match_len
            node = child
            if partial:
                break
        if total < insert_len:
            suffix_ids, suffix_kv = input_ids[total:].copy(), kv_indices[total:].copy()
            if frontier:
                # A leaf is never a tombstone: the frees' page margin leaves a live last page.
                boundary = max(0, min(swa_evicted_seqlen, insert_len) - total)
                boundary = min(boundary, max(0, len(suffix_ids) - self.page_size))
                live = (((total + boundary, insert_len),),)
            for lo, hi, level in segments(total, insert_len, live):
                piece = slice(lo - total, hi - total)
                node = self.add_child(node, suffix_ids[piece], suffix_kv[piece], level)
        return SWAInsertResult(
            total,
            concat(freed),
            tuple(concat(tier) for tier in targets),
            tuple(concat(tier) for tier in sources),
        )

    def split_at(
        self, node: RadixTreeNode, start: int, live: LiveSpans
    ) -> list[tuple[RadixTreeNode, int]]:
        """Split node, which covers [start, start + length) below the top level, where the
        request's level changes, so each piece meets one request level. Returns (piece,
        piece start) root-side first; the last piece is node itself."""
        pieces: list[tuple[RadixTreeNode, int]] = []
        if node.swa_level < self.levels:
            for lo, _, _ in segments(start, start + node.length, live)[1:]:
                assert lo % self.page_size == 0, f"live span edge {lo} is not page aligned"
                pieces.append((node.split_at(lo - start), start))
                start = lo
        pieces.append((node, start))
        return pieces

    def add_child(
        self, parent: RadixTreeNode, ids: np.ndarray, kv_indices: np.ndarray, level: int
    ) -> RadixTreeNode:
        child = RadixTreeNode(self.page_size, self.tick())
        child.set_key_value(ids, kv_indices)
        child.set_parent(parent)
        child.swa_level = 0
        self.full_evictable += child.length
        self.set_level(child, level)
        return child

    def set_level(
        self, node: RadixTreeNode, level: int, drops: list[list[np.ndarray]] | None = None
    ) -> None:
        """Move node to level, keeping the tier counters; the tiers it loses go to drops."""
        old = node.swa_level
        for tier in range(min(old, level), max(old, level)):
            counts = self.window_protected if self.tier_refs(node, tier) else self.window_evictable
            counts[tier] += node.length if level > old else -node.length
            if level < old and drops is not None:
                drops[tier].append(node.value)
        node.swa_level = level

    def tier_refs(self, node: RadixTreeNode, tier: int) -> int:
        """The locks on node's rows of tier."""
        return node.swa_ref_count if tier == 0 else node.swa_inner_ref_count

    def inc_lock(self, node: RadixTreeNode) -> tuple[int | None, int | None]:
        """Pin the KV of root..node, the first tier's live window behind node and, of the
        tiers past it, the second window behind node while the path holds them.

        Returns the uuids stamped where the two locks stop: on the node where the window lock
        is complete, None when the live path is shorter than the window, and on the last node
        the inner lock holds, None when it holds none.
        """
        swa_uuid: int | None = None
        swa_locked = 0
        inner_open = self.levels > 1
        inner_locked = 0
        inner_end: RadixTreeNode | None = None
        while not node.is_root():
            if node.ref_count == 0:
                self.full_evictable -= node.length
                self.full_protected += node.length
            node.ref_count += 1
            if swa_locked < self.sliding_window and not node.swa_tombstone:
                if node.swa_ref_count == 0:
                    self.window_evictable[0] -= node.length
                    self.window_protected[0] += node.length
                node.swa_ref_count += 1
                swa_locked += node.length
                if swa_locked >= self.sliding_window:
                    if node.swa_uuid is None:
                        self.last_swa_uuid += 1
                        node.swa_uuid = self.last_swa_uuid
                    swa_uuid = node.swa_uuid
            inner_open = inner_open and node.swa_level > 1 and inner_locked < self.windows[1]
            if inner_open:
                if node.swa_inner_ref_count == 0:
                    for tier in range(1, node.swa_level):
                        self.window_evictable[tier] -= node.length
                        self.window_protected[tier] += node.length
                node.swa_inner_ref_count += 1
                inner_locked += node.length
                inner_end = node
            node = node.parent
        if inner_end is None:
            return swa_uuid, None
        if inner_end.swa_inner_uuid is None:
            self.last_swa_uuid += 1
            inner_end.swa_inner_uuid = self.last_swa_uuid
        return swa_uuid, inner_end.swa_inner_uuid

    def dec_lock(
        self, node: RadixTreeNode, swa_uuid: int | None, inner_uuid: int | None = None
    ) -> None:
        """Undo inc_lock; the window unlock stops at the node stamped swa_uuid, the inner
        tiers' at the one stamped inner_uuid (None: it held none)."""
        dec_swa = True
        dec_inner = inner_uuid is not None
        while not node.is_root():
            node.ref_count -= 1
            assert node.ref_count >= 0
            if node.ref_count == 0:
                self.full_evictable += node.length
                self.full_protected -= node.length
            if dec_inner:
                node.swa_inner_ref_count -= 1
                assert node.swa_inner_ref_count >= 0 and node.swa_level > 1
                if node.swa_inner_ref_count == 0:
                    for tier in range(1, node.swa_level):
                        self.window_evictable[tier] += node.length
                        self.window_protected[tier] -= node.length
                dec_inner = node.swa_inner_uuid != inner_uuid
            if dec_swa and not node.swa_tombstone and node.swa_ref_count > 0:
                node.swa_ref_count -= 1
                if node.swa_ref_count == 0:
                    self.window_evictable[0] += node.length
                    self.window_protected[0] -= node.length
                if swa_uuid is not None and node.swa_uuid == swa_uuid:
                    dec_swa = False
            node = node.parent

    def evict_full(self, num_tokens: int) -> SWAEvictResult:
        """Evict KV by LRU over unlocked leaves, with their window rows and the leaves they
        expose that resume nowhere."""
        leaves = [node for node in self.leaves() if node.ref_count == 0]
        heapq.heapify(leaves)
        kv: list[np.ndarray] = []
        drops: list[list[np.ndarray]] = [[] for _ in range(self.levels)]
        freed = 0
        while freed < num_tokens and leaves:
            node = heapq.heappop(leaves)
            if node.ref_count != 0 or not node.is_leaf() or node.is_root():
                continue
            freed += self.remove_leaf(node, kv, drops)
            parent, cascaded = self.cascade_dead_leaves(self.unlink(node), kv, drops)
            freed += cascaded
            # The cascade may have unlinked node's parent: push the survivor it returned.
            if parent.is_leaf() and parent.ref_count == 0 and not parent.is_root():
                heapq.heappush(leaves, parent)
        return SWAEvictResult(concat(kv), tuple(concat(tier) for tier in drops))

    def evict_swa(self, num_tokens: int) -> SWAEvictResult:
        return self.evict_window(1, num_tokens)

    def evict_window(self, level: int, num_tokens: int) -> SWAEvictResult:
        """Evict the rows of tier level - 1 by LRU over the nodes holding it that no lock of
        that tier pins, internal ones included.

        An internal (or full-locked) node drops that tier and the shorter ones in place: its
        KV and children stay. An unlocked leaf frees its KV too, then the leaves it exposes
        upward that resume nowhere.
        """
        tier = level - 1
        candidates = [
            node
            for node in self.all_nodes()
            if node.swa_level >= level and self.tier_refs(node, tier) == 0
        ]
        heapq.heapify(candidates)
        kv: list[np.ndarray] = []
        drops: list[list[np.ndarray]] = [[] for _ in range(self.levels)]
        freed = 0
        while freed < num_tokens and candidates:
            node = heapq.heappop(candidates)
            if node.swa_level < level or self.tier_refs(node, tier) != 0 or node.is_root():
                continue
            freed += node.length
            if node.is_leaf() and node.ref_count == 0:
                self.remove_leaf(node, kv, drops)
                self.cascade_dead_leaves(self.unlink(node), kv, drops)
            else:
                self.set_level(node, level - 1, drops)
        return SWAEvictResult(concat(kv), tuple(concat(tier) for tier in drops))

    def trim_head_swa(self, input_ids: np.ndarray, keep_from: int) -> np.ndarray:
        """Tombstone the path below the page-aligned keep_from, keeping its full KV; returns
        the full slots whose rows the caller frees in every tier. Locked, tombstoned and leaf
        nodes are left alone."""
        if keep_from <= 0:
            return EMPTY_IDS
        self.match_prefix(input_ids[:keep_from])  # splits a node boundary at keep_from
        freed: list[np.ndarray] = []
        node, prefix_len = self.root, 0
        while prefix_len < keep_from:
            child = node.children.get(page_key(input_ids[prefix_len:], self.page_size))
            if child is None or prefix_len + child.length > keep_from:
                break
            if not child.swa_tombstone and child.swa_ref_count == 0 and not child.is_leaf():
                freed.append(child.value)
                self.set_level(child, 0)
            node, prefix_len = child, prefix_len + child.length
        return concat(freed)

    @property
    def full_evictable_size(self) -> int:
        return self.full_evictable

    @property
    def swa_evictable_size(self) -> int:
        return self.window_evictable[0]

    def check_integrity(self) -> None:
        full_evictable, full_protected = 0, 0
        window_evictable = [0] * self.levels
        window_protected = [0] * self.levels
        for node in self.all_nodes():
            assert node.ref_count >= node.swa_ref_count >= 0, "full ref must be >= swa ref"
            assert node.swa_ref_count >= node.swa_inner_ref_count >= 0, (
                "swa ref must be >= inner ref"
            )
            assert 0 <= node.swa_level <= self.levels, f"level {node.swa_level} out of range"
            if node.swa_tombstone:
                assert node.swa_ref_count == 0, "a tombstone holds no window lock"
                assert not node.is_leaf(), "a leaf is never a tombstone"
            if node.swa_level <= 1:
                assert node.swa_inner_ref_count == 0, "an inner lock holds a node of its tiers"
            if node.ref_count == 0:
                full_evictable += node.length
            else:
                full_protected += node.length
            for tier in range(node.swa_level):
                counts = window_protected if self.tier_refs(node, tier) else window_evictable
                counts[tier] += node.length
        sizes = (full_evictable, full_protected, window_evictable, window_protected)
        counters = (
            self.full_evictable,
            self.full_protected,
            self.window_evictable,
            self.window_protected,
        )
        assert counters == sizes, f"size counters {counters} drifted from the nodes {sizes}"

    def remove_leaf(
        self, node: RadixTreeNode, kv_out: list[np.ndarray], drops: list[list[np.ndarray]]
    ) -> int:
        """Account a leaf about to be unlinked: its full KV to kv_out, its live rows to drops."""
        kv_out.append(node.value)
        self.full_evictable -= node.length
        self.set_level(node, 0, drops)
        return node.length

    def unlink(self, node: RadixTreeNode) -> RadixTreeNode:
        parent = node.parent
        parent.children.pop(page_key(node.key, self.page_size))
        return parent

    def cascade_dead_leaves(
        self, parent: RadixTreeNode, kv_out: list[np.ndarray], drops: list[list[np.ndarray]]
    ) -> tuple[RadixTreeNode, int]:
        """Free the unlocked leaves exposed upward from parent that resume nowhere (below the
        top level), so a leaf always resumes.

        Returns the highest surviving ancestor and the tokens freed.
        """
        freed = 0
        while (
            parent.swa_level < self.levels
            and parent.is_leaf()
            and parent.ref_count == 0
            and not parent.is_root()
        ):
            freed += self.remove_leaf(parent, kv_out, drops)
            parent = self.unlink(parent)
        return parent, freed

    def stamp_path(self, node: RadixTreeNode) -> None:
        """Stamp root..node newest at node, older toward the root."""
        self.clock += 1
        base = self.clock * EVENT_STRIDE
        depth = 0
        while not node.is_root():
            node.timestamp = base - depth
            depth += 1
            node = node.parent

    def tick(self) -> int:
        self.clock += 1
        return self.clock * EVENT_STRIDE

    def leaves(self) -> list[RadixTreeNode]:
        out: list[RadixTreeNode] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            if node.is_leaf():
                if not node.is_root():
                    out.append(node)
            else:
                stack.extend(node.children.values())
        return out

    def all_nodes(self) -> list[RadixTreeNode]:
        out: list[RadixTreeNode] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            if not node.is_root():
                out.append(node)
            stack.extend(node.children.values())
        return out


__all__ = [
    "EVENT_STRIDE",
    "SWACacheHandle",
    "SWAEvictResult",
    "SWAInsertResult",
    "SWAMatch",
    "SWARadixCache",
]
