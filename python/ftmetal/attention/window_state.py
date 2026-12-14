"""A model's window state: metadata only; the model reads and writes the state pool's rows.

Port of the window-state plan FreeToken's models read through the triton backend's
metadata (models/inkling2/state.py's row_map with attention/triton.py's indices and
prefix_lens): where the rows of the window tokens before each request's queries lie, and
which rows this step's tokens write. Divergences: the builder is a backend with the shared
prepare_metadata entry, as LINEAR's is; the rows are translated on the host into step
inputs, so no kernel walks the full slot -> row mapping; a token's taps are named as rows of
[the window rows gathered from the pool, the step's tokens], which an eager MLX gather or a
kernel reads alike; a prefill chunk writes only the tokens that hold a row, a decode step
every token, the padded rows' into the trash row. A decode batch's metadata already has its
bucket's shapes, so a replay keeps it.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from ftmetal.attention.base import BaseAttnBackend
from ftmetal.attention.metadata import AttnType, BaseAttnMetadata
from ftmetal.core import Batch
from ftmetal.kvcache.base import BasePool
from ftmetal.kvcache.window_state_pool import SENTINEL_ROW, TRASH_ROW, WindowStatePool


@dataclass
class WindowStateMetadata(BaseAttnMetadata):
    # Query index pointer over the flattened batch, int32 [size + 1].
    cu_seqlens: mx.array
    # The state rows of the window tokens before each request's queries, oldest first, int32
    # [size * window]; the zero sentinel row before a sequence's start.
    prev_rows: mx.array
    # int32 [num_tokens, window + 1]: each token's taps, by backward lag from the token itself,
    # as rows of [the pool rows at prev_rows, the step's tokens].
    tap_index: mx.array
    # The state row each written token's parts go to, int32 [num_written].
    write_rows: mx.array
    # The batch rows of the written tokens, int32 [num_written]; None: every token, in order.
    write_index: mx.array | None

    def get_last_indices(self, bs: int) -> mx.array:
        return self.cu_seqlens[1 : 1 + bs] - 1

    def step_inputs(self) -> list[mx.array]:
        return [self.prev_rows, self.write_rows]


class WindowStateBackend(BaseAttnBackend):
    def __init__(self, pool: BasePool, page_table: np.ndarray) -> None:
        assert isinstance(pool, WindowStatePool), "a window state lives in its state pool"
        self.pool = pool
        self.page_table_host = page_table
        self.capture_bs: list[int] = []

    def init_capture_graph(self, max_seq_len: int, bs_list: list[int]) -> None:
        self.capture_bs = sorted(bs_list)

    def prepare_for_replay(self, batch: Batch) -> None:
        assert batch.is_decode and batch.padded_size in self.capture_bs

    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs
        pool, window = self.pool, self.pool.window
        lens = [req.extend_len for req in reqs]
        cu = np.zeros(len(lens) + 1, dtype=np.int32)
        np.cumsum(lens, out=cu[1:])
        num_prev = len(reqs) * window
        prev_rows = np.full((len(reqs), window), SENTINEL_ROW, dtype=np.int32)
        tap_index = np.empty((int(cu[-1]), window + 1), dtype=np.int32)
        lags = np.arange(window + 1, dtype=np.int32)
        written: list[np.ndarray] = []
        for i, req in enumerate(reqs):
            table_row = self.page_table_host[req.table_idx]
            known = min(window, req.cached_len)
            if known > 0:
                rows = pool.translate(table_row[req.cached_len - known : req.cached_len])
                assert SENTINEL_ROW not in rows, f"{req} resumes without its window state rows"
                prev_rows[i, window - known :] = rows
            # Token j of the chunk at lag l: the chunk's token j - l, or the request's window
            # row window + j - l before it.
            offsets = np.arange(lens[i], dtype=np.int32)[:, None] - lags[None, :]
            in_chunk = num_prev + cu[i] + offsets
            tap_index[cu[i] : cu[i + 1]] = np.where(
                offsets >= 0, in_chunk, i * window + window + offsets
            )
            written.append(pool.translate(table_row[req.cached_len : req.device_len]))
        rows = np.concatenate(written)
        if batch.is_decode:
            write_index = None
            write_rows = np.where(rows == SENTINEL_ROW, TRASH_ROW, rows).astype(np.int32)
        else:
            held = np.flatnonzero(rows != SENTINEL_ROW).astype(np.int32)
            write_index = mx.array(held)
            write_rows = rows[held]
        batch.attn_metadata[AttnType.WINDOW_STATE] = WindowStateMetadata(
            cu_seqlens=mx.array(cu),
            prev_rows=mx.array(prev_rows.reshape(-1)),
            tap_index=mx.array(tap_index),
            write_rows=mx.array(write_rows),
            write_index=write_index,
        )


__all__ = ["WindowStateBackend", "WindowStateMetadata"]
