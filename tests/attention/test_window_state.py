"""Window state metadata: each token's taps name the token itself and the window tokens before
it, as a row of the pool before its request's chunk and as a batch row inside it; a prefill
chunk writes only the tokens that hold a row, a decode step every token, a padded request's
into the trash row."""

from __future__ import annotations

from typing import Literal, NamedTuple

import mlx.core as mx
import numpy as np
import pytest

from ftmetal.attention.metadata import AttnType
from ftmetal.attention.window_state import WindowStateBackend, WindowStateMetadata
from ftmetal.core import Batch, Req, SamplingParams
from ftmetal.kvcache.window_state_pool import SENTINEL_ROW, TRASH_ROW, WindowStatePool
from ftmetal.models.config import KVCacheGroupSpec

WINDOW = 3
TABLE_WIDTH = 16
SPEC = KVCacheGroupSpec(
    name="conv",
    attn_type=AttnType.WINDOW_STATE,
    layer_ids=(0,),
    sliding_window=WINDOW,
    row_parts=(("k", 8),),
    outer_window=16,
)


class Case(NamedTuple):
    name: str
    phase: Literal["prefill", "decode"]
    # Per request: (cached_len, extend_len, the first token that holds a state row).
    reqs: tuple[tuple[int, int, int], ...]
    # Dummy requests after them, as a replayed decode batch is padded.
    num_padded: int = 0


CASES = [
    Case("prefill-from-start", "prefill", ((0, 5, 0),)),
    Case("prefill-rows-of-the-tail-only", "prefill", ((0, 7, 4),)),
    Case("prefill-resume", "prefill", ((6, 4, 3),)),
    Case("prefill-resume-short-prefix", "prefill", ((2, 3, 0),)),
    Case("prefill-two-requests", "prefill", ((0, 4, 1), (5, 2, 2))),
    Case("decode", "decode", ((4, 1, 1),)),
    Case("decode-short-prefix", "decode", ((1, 1, 0),)),
    Case("decode-batch", "decode", ((9, 1, 6), (2, 1, 0), (5, 1, 2))),
    Case("decode-padded", "decode", ((3, 1, 0), (7, 1, 4)), num_padded=2),
]


def build(case: Case) -> tuple[WindowStatePool, np.ndarray, Batch]:
    """The pool with a row for every held token, the page table (page size 1: a row holds its
    request's full slots, the last row the dummy's zeros) and the batch."""
    num_tokens = sum(cached + extend for cached, extend, _ in case.reqs)
    pool = WindowStatePool(SPEC, num_rows=num_tokens + 2, num_full_tokens=64, dtype=mx.float32)
    page_table = np.zeros((len(case.reqs) + 1, TABLE_WIDTH), dtype=np.int32)
    reqs: list[Req] = []
    next_slot = 1
    for i, (cached, extend, first_held) in enumerate(case.reqs):
        seq_len = cached + extend
        page_table[i, :seq_len] = np.arange(next_slot, next_slot + seq_len)
        next_slot += seq_len
        pool.alloc(page_table[i, first_held:seq_len])
        reqs.append(
            Req(
                input_ids=np.zeros(seq_len, dtype=np.int32),
                table_idx=i,
                cached_len=cached,
                output_len=1,
                uid=i,
                sampling_params=SamplingParams(),
            )
        )
    batch = Batch(reqs=reqs, phase=case.phase)
    dummy = Req(
        input_ids=np.zeros(1, dtype=np.int32),
        table_idx=len(case.reqs),
        cached_len=0,
        output_len=1,
        uid=-1,
        sampling_params=SamplingParams(),
    )
    batch.padded_reqs = reqs + [dummy] * case.num_padded
    return pool, page_table, batch


def check(case: Case) -> None:
    pool, page_table, batch = build(case)
    WindowStateBackend(pool, page_table).prepare_metadata(batch)
    metadata = batch.attn_metadata[AttnType.WINDOW_STATE]
    assert isinstance(metadata, WindowStateMetadata)
    shapes = [*case.reqs, *[(0, 1, 1)] * case.num_padded]
    prev_rows = np.array(metadata.prev_rows)
    tap_index = np.array(metadata.tap_index)
    num_prev = len(shapes) * WINDOW
    assert prev_rows.shape == (num_prev,)
    assert (
        np.array(metadata.cu_seqlens).tolist()
        == np.cumsum([0, *[extend for _, extend, _ in shapes]]).tolist()
    )

    # A tap is a pool row (before the chunk) or a batch row (inside it).
    start = 0
    for i, (cached, extend, _) in enumerate(shapes):
        table_row = page_table[min(i, len(case.reqs))]
        for j in range(extend):
            for lag in range(WINDOW + 1):
                tap = int(tap_index[start + j, lag])
                position = cached + j - lag
                if j >= lag:
                    assert tap == num_prev + start + j - lag, (case.name, i, j, lag)
                elif position < 0:
                    assert prev_rows[tap] == SENTINEL_ROW, (case.name, i, j, lag)
                else:
                    assert tap < num_prev, (case.name, i, j, lag)
                    row = int(pool.translate(table_row[position : position + 1])[0])
                    assert row != SENTINEL_ROW and prev_rows[tap] == row, (case.name, i, j, lag)
        start += extend

    # The written rows: the tokens that hold one, or every token of a decode step.
    rows, index, start = [], [], 0
    for i, (cached, extend, _) in enumerate(shapes):
        table_row = page_table[min(i, len(case.reqs))]
        for j, row in enumerate(pool.translate(table_row[cached : cached + extend]).tolist()):
            if case.phase == "decode":
                rows.append(TRASH_ROW if row == SENTINEL_ROW else row)
            elif row != SENTINEL_ROW:
                rows.append(row)
                index.append(start + j)
        start += extend
    assert np.array(metadata.write_rows).tolist() == rows
    if case.phase == "decode":
        assert metadata.write_index is None
    else:
        assert metadata.write_index is not None
        assert np.array(metadata.write_index).tolist() == index


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_window_state_metadata(case: Case) -> None:
    check(case)
