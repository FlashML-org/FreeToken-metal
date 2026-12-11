"""attn_res: the attention residual, a softmax mix of RMS-normalized sources per learned query.

    n_s = rmsnorm(source_s)                       no weight
    out[q] = softmax_s(query_q . n_s / sqrt(H)) @ n_s

Port of FreeToken kernel/triton/inkling2.py (attn_res) on mx.fast.metal_kernel; fp32
throughout, rounded once at the store. Divergences: the blocks come as separate arrays, an MLX
array not being written in place, up to MAX_BLOCKS of them; a row's sources are read once for
all the queries.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import mlx.core as mx

from ftmetal.kernel._ext import metal_kernel_header, metal_source
from ftmetal.kernel.custom import metal_kernel
from ftmetal.kernel.norm.offset_rms_norm import SIMD_WIDTH, norm_threadgroup

MAX_BLOCKS = 6
# One lane of the first simdgroup adds up each of a row's sums: a sum of squares per source and
# a dot per source and query.
MAX_SUMS = SIMD_WIDTH

KERNEL = metal_kernel(
    name="attn_res",
    input_names=[
        *(f"b{i}" for i in range(MAX_BLOCKS)),
        "partial",
        "partial2",
        "queries",
        "norm_weight",
        "eps",
        "norm_eps",
    ],
    output_names=["out"],
    source=metal_source(Path(__file__).with_name("attn_res.metal")),
    header=metal_kernel_header(Path(__file__).with_name("row_sums.h")),
)


def attn_res(
    blocks: Sequence[mx.array],
    partial: mx.array,
    queries: mx.array,
    *,
    partial2: mx.array | None = None,
    eps: float = 1e-6,
    norm_weight: mx.array | None = None,
    norm_eps: float = 1e-6,
    out_dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """[NQ, T, H]: per row, softmax_s(q . n_s / sqrt(H)) @ n_s over n_s = rmsnorm(source_s).

    The sources are blocks, each [T, H], and the partial row partial (+ partial2), summed in
    fp32. queries [NQ, H]. With norm_weight [NQ, H] each mixed row also goes through a weighted
    RMS norm (norm_eps) before it is stored in out_dtype.
    """
    num_tokens, hidden = partial.shape
    num_queries = queries.shape[0]
    num_sums = (len(blocks) + 1) * (num_queries + 1)
    assert len(blocks) <= MAX_BLOCKS and num_sums <= MAX_SUMS, (len(blocks), num_queries)
    assert queries.shape == (num_queries, hidden)
    assert norm_weight is None or norm_weight.shape == queries.shape
    threads = norm_threadgroup(hidden)
    unused = [partial] * (MAX_BLOCKS - len(blocks))
    (out,) = KERNEL(
        inputs=[
            *blocks,
            *unused,
            partial,
            partial if partial2 is None else partial2,
            queries,
            queries if norm_weight is None else norm_weight,
            eps,
            norm_eps,
        ],
        template=[
            ("OutT", out_dtype),
            ("H", hidden),
            ("NB", len(blocks)),
            ("NQ", num_queries),
            ("HAS_PART2", partial2 is not None),
            ("NORM", norm_weight is not None),
            ("SIMDGROUPS", threads // SIMD_WIDTH),
        ],
        grid=(num_tokens * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(num_queries, num_tokens, hidden)],
        output_dtypes=[out_dtype],
    )
    return out


__all__ = ["MAX_BLOCKS", "attn_res"]
