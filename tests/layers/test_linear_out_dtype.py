"""An unquantized Linear with an fp32 output: bf16 inputs summed in fp32, a few rows by the
bf16_linear kernel and many by MLX's matmul, the same values; an fp32 layer is its plain
product."""

from __future__ import annotations

import mlx.core as mx
import pytest

from ftmetal.layers.linear import Linear
from ftmetal.layers.quantization.linear import BF16_LINEAR_MAX_ROWS

# (rows, dtype)
CASES = [
    (1, mx.bfloat16),
    (BF16_LINEAR_MAX_ROWS, mx.bfloat16),
    (BF16_LINEAR_MAX_ROWS + 1, mx.bfloat16),
    (3, mx.float32),
]


@pytest.mark.parametrize(("rows", "dtype"), CASES)
def test_linear_out_dtype(rows: int, dtype: mx.Dtype) -> None:
    inputs, outputs = 96, 20
    mx.random.seed(rows)
    layer = Linear(inputs, outputs, dtype=dtype, out_dtype=mx.float32)
    layer.weight = (mx.random.normal((outputs, inputs)) * inputs**-0.5).astype(dtype)
    x = mx.random.normal((rows, inputs)).astype(dtype)
    y = layer.forward(x)
    expected = x.astype(mx.float32) @ layer.weight.astype(mx.float32).T
    assert y.shape == (rows, outputs) and y.dtype == mx.float32
    assert mx.abs(y - expected).max().item() <= 2e-5
