"""bf16_linear against the fp32 matmul of its inputs, at the shape of Inkling 2's router (128
outputs of 2304 inputs) and at widths that leave lanes a short or an empty run."""

from __future__ import annotations

import mlx.core as mx
import pytest

from ftmetal.kernel.gemm.unquantized.bf16_linear import bf16_linear

BF16 = mx.bfloat16
F32 = mx.float32

# (tokens, outputs, inputs)
CASES = [(5, 128, 2304), (2, 16, 80)]


@pytest.mark.parametrize(("tokens", "outputs", "inputs"), CASES)
def test_bf16_linear(tokens: int, outputs: int, inputs: int) -> None:
    mx.random.seed(tokens + outputs + inputs)
    x = mx.random.normal((tokens, inputs)).astype(BF16)
    weight = (mx.random.normal((outputs, inputs)) * inputs**-0.5).astype(BF16)
    y = bf16_linear(x, weight)
    expected = x.astype(F32) @ weight.astype(F32).T
    assert y.shape == (tokens, outputs) and y.dtype == F32
    assert mx.abs(y - expected).max().item() <= 2e-5
