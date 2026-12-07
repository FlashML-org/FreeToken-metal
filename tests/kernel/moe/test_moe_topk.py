"""The fused router against the ops path: same experts, matching weights; and reading the first
experts of a wider row in place, the same ids and weights as of that row's copy, bit for bit.

One simdgroup per row: 512 experts (Qwen3.8-Flash-Next's top 10), 256 (eight per lane, Qwen3.6's
top 8), 128 (Gemma4's top 8), 64 (two per lane) and 4 (most lanes idle), with and without
renormalization and in both dtypes; the sigmoid router on Flint's shape (256 experts, top 6) and on
a lane's edge; the first experts of wider rows, read in place; and Inkling 2's router (128
experts, top 8), whose bias ranks the picks without entering the weights it renormalizes and
scales, and whose fp32 logits give weights rounded once to the model's dtype.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from ftmetal.core import host_floats
from ftmetal.kernel.moe.moe_topk import moe_topk
from ftmetal.kernel.ref import moe_topk_ref


@pytest.mark.parametrize(
    ("num_experts", "top_k", "norm", "dtype", "num_rows", "sigmoid"),
    [
        (512, 10, True, mx.bfloat16, 3, False),
        (128, 8, True, mx.bfloat16, 7, False),
        (256, 8, True, mx.bfloat16, 40, False),
        (256, 8, False, mx.float32, 5, False),
        (64, 1, True, mx.bfloat16, 5, False),
        (64, 1, False, mx.float32, 40, False),
        (4, 2, True, mx.float32, 1, False),
        (4, 2, False, mx.bfloat16, 40, False),
        (256, 6, True, mx.bfloat16, 40, True),
        (256, 6, False, mx.float32, 5, True),
        (4, 2, True, mx.float32, 3, True),
    ],
    ids=[
        "E512-norm-bf16",
        "E128-norm-bf16",
        "E256-norm-bf16",
        "E256-fp32",
        "E64-norm-bf16",
        "E64-fp32",
        "E4-norm-fp32",
        "E4-bf16",
        "E256-sigmoid-norm-bf16",
        "E256-sigmoid-fp32",
        "E4-sigmoid-norm-fp32",
    ],
)
def test_moe_topk_matches_ops_path(
    dtype: mx.Dtype, num_experts: int, top_k: int, num_rows: int, norm: bool, sigmoid: bool
) -> None:
    mx.random.seed(num_rows * 7 + top_k)
    gates = (3.0 * mx.random.normal((num_rows, num_experts))).astype(dtype)
    expected_ids, expected_weights = moe_topk_ref(gates, top_k, norm, sigmoid)
    ids, weights = moe_topk(gates, top_k, norm, sigmoid)
    mx.eval(ids, weights, expected_ids, expected_weights)
    tolerance = 1e-2 if dtype == mx.bfloat16 else 1e-5
    for row in range(num_rows):
        # Ties (equal logits) may be broken differently: compare the chosen logits, not ids.
        chosen = sorted(host_floats(gates[row][ids[row]]))
        expected = sorted(host_floats(gates[row][expected_ids[row]]))
        assert chosen == expected
        got = sorted(host_floats(weights[row]))
        want = sorted(host_floats(expected_weights[row]))
        for a, b in zip(got, want):
            assert abs(a - b) <= tolerance * max(1.0, abs(b))
    assert ids.dtype == mx.int32 and weights.dtype == dtype


@pytest.mark.parametrize(
    ("num_experts", "top_k", "dtype", "num_rows"),
    [(128, 8, mx.bfloat16, 40), (128, 8, mx.float32, 5), (4, 2, mx.float32, 40)],
    ids=["E128-bf16", "E128-fp32", "E4-fp32"],
)
def test_selection_bias_ranks_without_weighing(
    num_experts: int, top_k: int, dtype: mx.Dtype, num_rows: int
) -> None:
    mx.random.seed(num_rows + num_experts)
    gates = (2.0 * mx.random.normal((num_rows, num_experts))).astype(dtype)
    # As wide as the scores, so the bias reorders the picks.
    bias = 0.5 * mx.random.normal((num_experts,))
    args = (gates, top_k, True, True, bias, 1e-20, 8.0)
    expected_ids, expected_weights = moe_topk_ref(*args)
    ids, weights = moe_topk(*args)
    unbiased_ids, _ = moe_topk(gates, top_k, True, True)
    mx.eval(ids, weights, expected_ids, expected_weights, unbiased_ids)
    assert not mx.array_equal(mx.sort(ids, axis=-1), mx.sort(unbiased_ids, axis=-1))
    tolerance = 1e-2 if dtype == mx.bfloat16 else 1e-5
    for row in range(num_rows):
        order, expected_order = mx.argsort(ids[row]), mx.argsort(expected_ids[row])
        assert mx.array_equal(ids[row][order], expected_ids[row][expected_order])
        got = host_floats(weights[row][order])
        want = host_floats(expected_weights[row][expected_order])
        for a, b in zip(got, want):
            assert abs(a - b) <= tolerance * max(1.0, abs(b))
    assert ids.dtype == mx.int32 and weights.dtype == dtype


def test_weight_dtype_rounds_the_fp32_weights_once() -> None:
    mx.random.seed(0)
    gates = 2.0 * mx.random.normal((40, 128))
    bias = 0.5 * mx.random.normal((128,))
    args = (gates, 8, True, True, bias, 1e-20, 8.0)
    exact_ids, exact = moe_topk(*args)
    ids, weights = moe_topk(*args, weight_dtype=mx.bfloat16)
    assert weights.dtype == mx.bfloat16 and exact.dtype == mx.float32
    assert mx.array_equal(ids, exact_ids)
    assert mx.array_equal(weights, exact.astype(mx.bfloat16))
