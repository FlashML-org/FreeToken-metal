"""short_conv: a short causal convolution over each request's tokens plus its input, whose
taps before a chunk come from the window state rows.

    out[t, c] = (sum_lag w[c, lag] * x[t - lag, c] + x[t, c]) * scale

Port of FreeToken kernel/triton/inkling2.py (short_conv) on mx.fast.metal_kernel; fp32
throughout, rounded once at the store. Divergences: a token's taps are named by the window
state metadata (rows of [the pool rows at prev_rows, the step's rows]) instead of walked
through the slot -> row mapping; the kernel only reads the state, the pool's scatter writes it;
the epilogue takes the fp32 convolution, where FreeToken rounds it to bf16 first.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from ftmetal.kernel._ext import metal_source
from ftmetal.kernel.custom import metal_kernel

SIMD_WIDTH = 32
# Channels a simdgroup takes when no epilogue reduces over a head.
DEFAULT_CHUNK = 128
EPI_NONE = 0
EPI_L2_CLIP = 1
EPI_RMS_NORM = 2
EPI_RESIDUAL = 3

KERNEL = metal_kernel(
    name="short_conv",
    input_names=[
        "x",
        "weight",
        "dynamic",
        "rows",
        "prev_rows",
        "tap_index",
        "residual",
        "residual2",
        "scale",
        "epi_arg",
    ],
    output_names=["out"],
    source=metal_source(Path(__file__).with_name("short_conv.metal")),
)


def short_conv(
    x: mx.array,
    weight: mx.array,
    rows: mx.array,
    prev_rows: mx.array,
    tap_index: mx.array,
    scale: float,
    *,
    dynamic: mx.array | None = None,
    head_dim: int = DEFAULT_CHUNK,
    epilogue: int = EPI_NONE,
    epi_arg: float = 0.0,
    residual: mx.array | None = None,
    residual2: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """(sum_lag w[c, lag] * x[t - lag, c] + x[t, c]) * scale for each row of x [T, C].

    weight [C, K] is indexed by backward lag (lag 0 the current row). dynamic [T, C //
    head_dim, K] adds per-row taps shared by the head_dim channels of a head. Tap lag of token
    t is row tap_index[t, lag] (int32 [T, K]) of [rows[prev_rows], x]: rows [num_rows, C] in
    x's dtype are the state pool's, prev_rows int32 the rows of the tokens before each
    request's chunk, the zero row before a sequence. The result then goes through epilogue: a
    per-head L2 clip to epi_arg, a per-head RMS norm with eps epi_arg, or residual (+
    residual2) added; stored in out_dtype (x's by default).
    """
    num_tokens, channels = x.shape
    kernel = weight.shape[1]
    assert weight.shape == (channels, kernel) and tap_index.shape == (num_tokens, kernel)
    assert rows.shape[1] == channels and rows.dtype == x.dtype
    assert prev_rows.dtype == tap_index.dtype == mx.int32
    is_per_head = dynamic is not None or epilogue in (EPI_L2_CLIP, EPI_RMS_NORM)
    chunk = head_dim if is_per_head else DEFAULT_CHUNK
    assert chunk % SIMD_WIDTH == 0 and (not is_per_head or channels % chunk == 0)
    assert dynamic is None or dynamic.size == num_tokens * (channels // chunk) * kernel
    assert (epilogue == EPI_RESIDUAL) == (residual is not None)
    assert residual2 is None or residual is not None
    num_chunks = -(-channels // chunk)
    out_dtype = out_dtype or x.dtype
    (out,) = KERNEL(
        inputs=[
            x,
            weight,
            x if dynamic is None else dynamic,
            rows,
            prev_rows,
            tap_index,
            x if residual is None else residual,
            x if residual2 is None else residual2,
            scale,
            epi_arg,
        ],
        template=[
            ("T", x.dtype),
            ("OutT", out_dtype),
            ("C", channels),
            ("K", kernel),
            ("CHUNK", chunk),
            ("DYNAMIC", dynamic is not None),
            ("EPI", epilogue),
            ("HAS_RES2", residual2 is not None),
        ],
        grid=(SIMD_WIDTH * num_chunks, num_tokens, 1),
        threadgroup=(SIMD_WIDTH, 1, 1),
        output_shapes=[(num_tokens, channels)],
        output_dtypes=[out_dtype],
    )
    return out


__all__ = ["EPI_L2_CLIP", "EPI_NONE", "EPI_RESIDUAL", "EPI_RMS_NORM", "short_conv"]
