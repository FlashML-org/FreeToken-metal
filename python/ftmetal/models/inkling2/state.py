"""A visit's short-convolution inputs in the window state pool.

Port of FreeToken models/inkling2/state.py (ConvState). Divergences: the pool keeps one
array per visit and convolution, so there are no column views to cache; the rows a step
reads and writes come translated in the batch's window-state metadata, which short_conv
reads its taps by.
"""

from __future__ import annotations

import mlx.core as mx

from ftmetal.attention.metadata import AttnType
from ftmetal.attention.window_state import WindowStateMetadata
from ftmetal.context import get_global_ctx
from ftmetal.core import Batch


def conv_state(
    x: mx.array, visit: int, part: str, batch: Batch
) -> tuple[mx.array, mx.array, mx.array]:
    """x [T, C], a convolution's input rows, stored for the tokens that hold a state row;
    returns what short_conv reads the taps before a chunk by: (the part's pool rows, the rows
    of the tokens before each request's chunk, each token's taps)."""
    pool = get_global_ctx().window_state_pool
    assert pool is not None, "inkling2 keeps its convolution inputs in a window state pool"
    metadata = batch.attn_metadata[AttnType.WINDOW_STATE]
    assert isinstance(metadata, WindowStateMetadata)
    if metadata.write_rows.size > 0:
        written = x if metadata.write_index is None else x[metadata.write_index]
        pool.store(visit, part, written, metadata.write_rows)
    return pool.part_rows(visit, part), metadata.prev_rows, metadata.tap_index


__all__ = ["conv_state"]
