"""Exact greedy LM head through a quantized recall pass and BF16 verification.

For greedy decoding the argmax of x @ W.T only needs the BF16 logits of a few candidates: a
quantized shadow of W proposes the top-K candidates with a fast GEMV (qmv_rows), then the
same BF16 GEMV scores those candidate rows (x @ W[candidates].T, each entry bit-equal to
the full head's logit) and the verified argmax is returned as a full logits row with -inf
everywhere else, so the greedy sampler picks it unchanged. Non-greedy sampling needs the
true full logits and must use the unmodified head (FTMETAL_FAST_LM_HEAD=0 or a non-greedy
request, which the engine runs eagerly with the full head).
"""

from __future__ import annotations

import mlx.core as mx

from ftmetal.kernel.gemm.affine.affine_qmv_rows import qmv_rows, supports_qmv_rows

DEFAULT_GROUP_SIZE = 64
DEFAULT_BITS = 4
DEFAULT_CANDIDATES = 32


def quantize_shadow(
    weight: mx.array, *, group_size: int = DEFAULT_GROUP_SIZE, bits: int = DEFAULT_BITS
) -> tuple[mx.array, mx.array, mx.array]:
    """Affine quantize a [V, H] table to a shadow for recall (never used for exact values)."""
    w_q, scales, biases = mx.quantize(weight, group_size=group_size, bits=bits, mode="affine")
    mx.eval(w_q, scales, biases)
    return w_q, scales, biases


def exact_top1_logits(
    x: mx.array,
    weight: mx.array,
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    bits: int = DEFAULT_BITS,
    candidates: int = DEFAULT_CANDIDATES,
) -> mx.array:
    """x [1, H] -> [1, V] logits that are -inf except the verified BF16 argmax (bf16 value).

    Requires supports_qmv_rows(x, w_q, scales, group_size, bits). The top-K candidates come
    from the quantized shadow; each candidate logit is then computed by the same BF16 GEMV
    as the full head and the argmax is taken over ascending vocab ids, so the returned
    argmax is the full head's whenever the candidate set contains it.
    """
    vocab, hidden = weight.shape
    assert x.ndim == 2 and x.shape == (1, hidden), (x.shape, weight.shape)
    assert supports_qmv_rows(x, w_q, scales, group_size, bits), (x.shape, w_q.shape, bits)
    k = min(candidates, vocab)
    recall = qmv_rows(x, w_q, scales, biases, group_size=group_size, bits=bits)
    ids = mx.argpartition(-recall.astype(mx.float32), kth=k - 1, axis=-1)[:, :k]  # [1, k]
    # Ascending vocab ids make argmax tie-breaking (lowest index) match the full head.
    ids = mx.sort(ids.astype(mx.int32), axis=-1)
    # The candidate rows through the same BF16 GEMV as the full head: bit-equal entries.
    exact = (x[:, None, :] @ weight[ids].swapaxes(-1, -2))[:, 0, :]  # [1, k] bf16
    best_pos = mx.argmax(exact, axis=-1)  # [1]
    best_ids = mx.take_along_axis(ids, best_pos[:, None], axis=-1)  # [1, 1]
    best_val = mx.take_along_axis(exact, best_pos[:, None], axis=-1)  # [1, 1] bf16
    out = mx.full((1, vocab), -mx.inf, dtype=x.dtype)
    return mx.put_along_axis(out, best_ids, best_val, axis=-1)


__all__ = [
    "DEFAULT_BITS",
    "DEFAULT_CANDIDATES",
    "DEFAULT_GROUP_SIZE",
    "exact_top1_logits",
    "quantize_shadow",
]
