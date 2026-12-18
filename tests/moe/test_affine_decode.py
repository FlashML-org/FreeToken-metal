"""affine_glu against the ops it fuses, and the resident affine decode path against apply_slots,
exactly: one-token decode of quantized MoE layers with and without a gated shared expert."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from ftmetal.kernel.moe.affine.affine_glu import affine_glu
from ftmetal.layers.activation import gelu_tanh_and_mul, silu_and_mul
from ftmetal.layers.moe import MoELayer
from ftmetal.layers.quantization.config import AffineScheme
from ftmetal.layers.quantization.moe import ExpertSchemes


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
@pytest.mark.parametrize(
    "hidden,intermediate,group_size,dtype",
    [
        (1024, 128, 64, mx.bfloat16),
        (256, 32, 32, mx.float16),
        (192, 16, 32, mx.float32),
    ],
)
def test_affine_glu_matches_gather_qmm(
    bits: int, activation: str, hidden: int, intermediate: int, group_size: int, dtype: mx.Dtype
) -> None:
    rng = np.random.default_rng(hidden + intermediate + bits)
    num_slots, top_k, tokens = 8, 4, 2
    weight = 0.05 * rng.standard_normal((num_slots, 2 * intermediate, hidden), dtype=np.float32)
    w, scales, biases = mx.quantize(mx.array(weight).astype(dtype), group_size, bits)
    indices = mx.array(rng.integers(0, num_slots, (tokens, top_k), dtype=np.int32))
    x = mx.array(rng.standard_normal((tokens, 1, 1, hidden), dtype=np.float32)).astype(dtype)
    expected = mx.gather_qmm(
        x,
        w,
        scales,
        biases,
        rhs_indices=indices,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode="affine",
        sorted_indices=False,
    )
    expected = (silu_and_mul if activation == "silu" else gelu_tanh_and_mul)(expected)
    got = affine_glu(
        x, w, scales, biases, indices, group_size=group_size, bits=bits, activation=activation
    )
    mx.eval(got, expected)
    assert got.shape == expected.shape and got.dtype == expected.dtype
    assert (got != expected).sum().item() == 0


def make_layer(
    bits: int, activation: str, shared: str | None
) -> tuple[MoELayer, mx.array, mx.array, mx.array, np.random.Generator]:
    num_experts, top_k, hidden, intermediate = 28, 14, 1024, 128
    scheme = AffineScheme(bits, 64)
    layer = MoELayer(
        num_experts,
        top_k,
        hidden,
        intermediate,
        schemes=ExpertSchemes.uniform(scheme),
        activation=activation,
        dtype=mx.bfloat16,
    )
    rng = np.random.default_rng(bits * 100 + num_experts)
    projections = (
        ("gate_up_proj", 2 * intermediate, hidden),
        ("down_proj", hidden, intermediate),
    )
    for projection, rows, cols in projections:
        weight = 0.05 * rng.standard_normal((num_experts, rows, cols), dtype=np.float32)
        w, scales, biases = mx.quantize(mx.array(weight).astype(mx.bfloat16), 64, bits)
        layer[projection] = {"weight": w, "scales": scales, "biases": biases}
    x = mx.array(rng.standard_normal((1, hidden), dtype=np.float32)).astype(mx.bfloat16)
    ids = mx.array(rng.permutation(num_experts)[:top_k].reshape(1, top_k).astype(np.int32))
    weights = mx.softmax(
        mx.array(rng.standard_normal((1, top_k), dtype=np.float32)), axis=-1
    ).astype(mx.bfloat16)
    return layer, x, ids, weights, rng


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("shared", [None, "plain", "gated"])
def test_resident_decode_matches_apply_slots(
    bits: int, activation: str, shared: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    layer, x, ids, weights, rng = make_layer(bits, activation, shared)
    shared_out = shared_gate = None
    shared_expert = None
    if shared is not None:
        shared_out = mx.array(rng.standard_normal((1, 1024), dtype=np.float32))
        shared_out = shared_out.astype(mx.bfloat16)
        if shared == "gated":
            shared_gate = mx.array(rng.standard_normal((1, 1), dtype=np.float32))
            shared_gate = shared_gate.astype(mx.bfloat16)
        shared_expert = lambda _x: (shared_out, shared_gate)  # noqa: E731

    monkeypatch.setenv("FTMETAL_MOE_AFFINE_DECODE", "0")
    expected = layer.forward(x, weights, ids, shared_expert)
    monkeypatch.setenv("FTMETAL_MOE_AFFINE_DECODE", "1")
    got = layer.forward(x, weights, ids, shared_expert)
    mx.eval(got, expected)
    assert got.shape == expected.shape and got.dtype == expected.dtype
    assert (got != expected).sum().item() == 0


def test_resident_decode_falls_back_on_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    layer, x, ids, weights, _ = make_layer(4, "silu", None)
    banks = dict(tree_flatten(layer.parameters()))
    from ftmetal.layers.quantization.moe_resident import supports_resident_decode

    method = layer.quant_method
    monkeypatch.setenv("FTMETAL_MOE_AFFINE_DECODE", "1")
    assert supports_resident_decode(method, banks, x, weights, ids)
    # A batched decode with 32 or more pairs takes the sorted path.
    xs = mx.concatenate([x, x, x])
    assert not supports_resident_decode(
        method,
        banks,
        xs,
        mx.concatenate([weights, weights, weights]),
        mx.concatenate([ids, ids, ids]),
    )
    # Pair-code banks are an offload pool's, not resident scales and biases.
    assert not supports_resident_decode(
        method, {**banks, "gate_up_proj.codes": banks["gate_up_proj.scales"]}, x, weights, ids
    )
