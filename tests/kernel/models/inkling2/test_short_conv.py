"""short_conv against the op chain it fuses: the taps gathered from the pool rows and the
step's rows, weighted by lag, plus the input, scaled, then the epilogue.

Inkling 2's convolutions (kernel 4): the key and value ones over 8 heads of 128 (window
layers with static taps and the clip or the norm, global layers with per-token taps too) and
the sublayer outputs' over 2304 channels with the residual; prefill chunks whose first tokens
read the pool, decode steps that read nothing else, a sequence's first tokens reading the zero
row, and a channel count that fills no whole simdgroup.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
import pytest

from ftmetal.kernel.models.inkling2.short_conv import (
    EPI_L2_CLIP,
    EPI_NONE,
    EPI_RESIDUAL,
    EPI_RMS_NORM,
    short_conv,
)

BF16 = mx.bfloat16
F32 = mx.float32
KERNEL = 4
WINDOW = KERNEL - 1
NUM_ROWS = 64
TOLERANCE = {F32: 2e-5, BF16: 1e-2}


@dataclass(frozen=True)
class Case:
    # Each request's (tokens cached before the chunk, chunk length).
    reqs: tuple[tuple[int, int], ...]
    channels: int
    head_dim: int = 128
    epilogue: int = EPI_NONE
    is_dynamic: bool = False
    residuals: int = 0
    dtype: mx.Dtype = BF16


DECODE = ((40, 1), (2, 1), (0, 1))
CHUNKS = ((0, 9), (5, 1), (1, 6))
CASES = [
    Case(DECODE, 1024, epilogue=EPI_L2_CLIP),  # a window layer's keys
    Case(CHUNKS, 1024, epilogue=EPI_RMS_NORM),  # and values
    Case(DECODE, 1024, epilogue=EPI_L2_CLIP, is_dynamic=True),  # a global layer's keys
    Case(CHUNKS, 1024, epilogue=EPI_RMS_NORM, is_dynamic=True, dtype=F32),
    Case(DECODE, 2304, epilogue=EPI_RESIDUAL, residuals=2),  # a sublayer output
    Case(CHUNKS, 2304, epilogue=EPI_RESIDUAL, residuals=1),
    Case(CHUNKS, 2304),
    Case(CHUNKS, 128, head_dim=64, epilogue=EPI_L2_CLIP, is_dynamic=True, dtype=F32),
    Case(CHUNKS, 200, epilogue=EPI_RESIDUAL, residuals=2, dtype=F32),
]


def taps_of(reqs: tuple[tuple[int, int], ...]) -> tuple[np.ndarray, np.ndarray]:
    """(prev_rows, tap_index) as the window state backend builds them: request i's cached
    tokens sit in pool rows of its own, the zero row 0 before its sequence."""
    num_prev = len(reqs) * WINDOW
    prev_rows = np.zeros((len(reqs), WINDOW), dtype=np.int32)
    taps = []
    start = 0
    for i, (cached, length) in enumerate(reqs):
        known = min(WINDOW, cached)
        if known > 0:
            prev_rows[i, WINDOW - known :] = 2 + i * WINDOW + np.arange(known)
        offsets = np.arange(length)[:, None] - np.arange(KERNEL)[None, :]
        taps.append(
            np.where(offsets >= 0, num_prev + start + offsets, i * WINDOW + WINDOW + offsets)
        )
        start += length
    return prev_rows.reshape(-1), np.concatenate(taps).astype(np.int32)


def short_conv_ref(
    taps: mx.array, weight: mx.array, dynamic: mx.array | None, scale: float
) -> mx.array:
    """taps [T, K, C] by backward lag: the convolution under the static (and per-head)
    weights plus its input, scaled."""
    num_tokens, kernel, channels = taps.shape
    out = (taps * weight.T).sum(axis=1) + taps[:, 0]
    if dynamic is not None:
        heads = dynamic.shape[1]
        by_head = taps.reshape(num_tokens, kernel, heads, channels // heads)
        per_head = dynamic.swapaxes(1, 2)[..., None]
        out = out + (by_head * per_head).sum(axis=1).reshape(num_tokens, channels)
    return out * scale


@pytest.mark.parametrize("case", CASES, ids=str)
def test_short_conv(case: Case) -> None:
    mx.random.seed(case.channels + len(case.reqs) + case.epilogue)
    num_tokens = sum(length for _, length in case.reqs)
    heads = case.channels // case.head_dim
    x = mx.random.normal((num_tokens, case.channels)).astype(case.dtype)
    rows = mx.random.normal((NUM_ROWS, case.channels)).astype(case.dtype)
    rows[0] = 0
    weight = 0.5 * mx.random.normal((case.channels, KERNEL))
    dynamic = 0.5 * mx.random.normal((num_tokens, heads, KERNEL)) if case.is_dynamic else None
    residuals = [
        mx.random.normal((num_tokens, case.channels)).astype(case.dtype)
        for _ in range(case.residuals)
    ]
    prev_rows, tap_index = taps_of(case.reqs)
    scale = 1 / math.sqrt((2 if case.is_dynamic else 1) * KERNEL + 1)
    sources = mx.concatenate([rows[mx.array(prev_rows)], x]).astype(F32)
    expected = short_conv_ref(sources[mx.array(tap_index)], weight, dynamic, scale)
    epi_arg = 0.0
    if case.epilogue == EPI_L2_CLIP:
        by_head = expected.reshape(num_tokens, heads, case.head_dim)
        norm = mx.sqrt(mx.square(by_head).sum(axis=-1, keepdims=True))
        # A clip that scales the longer half of the heads down and leaves the others.
        epi_arg = mx.sort(norm.flatten())[norm.size // 2].item()
        factor = mx.minimum(epi_arg / (norm + 1e-6), 1.0)
        assert 0 < (factor < 1).sum().item() < factor.size
        expected = (by_head * factor).reshape(expected.shape)
    elif case.epilogue == EPI_RMS_NORM:
        epi_arg = 1e-6
        by_head = expected.reshape(num_tokens, heads, case.head_dim)
        expected = mx.fast.rms_norm(by_head, None, epi_arg).reshape(expected.shape)
    got = short_conv(
        x,
        weight,
        rows,
        mx.array(prev_rows),
        mx.array(tap_index),
        scale,
        dynamic=dynamic,
        head_dim=case.head_dim,
        epilogue=case.epilogue,
        epi_arg=epi_arg,
        residual=residuals[0] if residuals else None,
        residual2=residuals[1] if len(residuals) > 1 else None,
    )
    for residual in residuals:
        expected = expected + residual.astype(F32)
    assert got.shape == expected.shape and got.dtype == case.dtype
    error = mx.abs(got.astype(F32) - expected).max().item()
    assert error <= TOLERANCE[case.dtype] * mx.abs(expected).max().item()
