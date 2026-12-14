"""Where a request's window rows are live, per tier, as half-open token spans.

Port of the span helpers of FreeToken kvcache/swa_radix_cache.py (_level_at, _segments) and
scheduler/cache.py (_spans_add, _spans_and, _spans_sub). A tier is one sliding window of the
SWA radix cache, longest first: tier 0 is the window K/V, the later ones a model's window
states. Tiers nest, so a position's level is the number of leading tiers live there.
"""

from __future__ import annotations

# The [lo, hi) token spans of one tier, and one such tuple per tier.
Spans = tuple[tuple[int, int], ...]
LiveSpans = tuple[Spans, ...]


def spans_add(spans: Spans, lo: int, hi: int) -> Spans:
    """spans with [lo, hi), sorted and merged."""
    out: list[tuple[int, int]] = []
    for start, end in sorted([*spans, (lo, hi)]):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        elif end > start:
            out.append((start, end))
    return tuple(out)


def spans_and(spans: Spans, keep: Spans) -> Spans:
    """The parts of spans inside keep."""
    out: Spans = ()
    for start, end in spans:
        for lo, hi in keep:
            if max(start, lo) < min(end, hi):
                out = spans_add(out, max(start, lo), min(end, hi))
    return out


def spans_sub(spans: Spans, cut: Spans) -> Spans:
    """The parts of spans outside cut."""
    out = spans
    for lo, hi in cut:
        pieces = [
            piece for start, end in out for piece in ((start, min(end, lo)), (max(start, hi), end))
        ]
        out = tuple(piece for piece in pieces if piece[1] > piece[0])
    return out


def level_at(pos: int, live: LiveSpans) -> int:
    """The request's level at pos: a shorter tier counts only inside the longer ones."""
    level = 0
    for tier in live:
        if not any(lo <= pos < hi for lo, hi in tier):
            break
        level += 1
    return level


def segments(lo: int, hi: int, live: LiveSpans) -> list[tuple[int, int, int]]:
    """[lo, hi) cut where the request's level changes: (start, end, level) runs."""
    edges = {edge for tier in live for span in tier for edge in span if lo < edge < hi}
    cuts = sorted({lo, hi, *edges})
    runs: list[tuple[int, int, int]] = []
    for start, end in zip(cuts, cuts[1:]):
        level = level_at(start, live)
        if runs and runs[-1][2] == level:
            runs[-1] = (runs[-1][0], end, level)
        else:
            runs.append((start, end, level))
    return runs


__all__ = ["LiveSpans", "Spans", "level_at", "segments", "spans_add", "spans_and", "spans_sub"]
