"""Gated activations and gated adds as compiled elementwise leaves.

Port of FreeToken layers/activation.py; silu, gelu_tanh and the softcapped silu
(FreeToken's softcap_swiglu) are served. The compiled leaves take the halves separately
because a shapeless compile cannot split; a fused output whose rows interleave gate and up
(FreeToken's interleaved flag) is taken apart by element instead.
"""

from __future__ import annotations

from functools import partial

import mlx.core as mx
import mlx.nn as nn


def gate_and_up(gate_up: mx.array, is_interleaved: bool = False) -> tuple[mx.array, mx.array]:
    """The gate and up outputs of a fused projection's last axis: its two halves, or its even
    and odd elements when the projection's rows interleave them."""
    if is_interleaved:
        return gate_up[..., 0::2], gate_up[..., 1::2]
    else:
        gate, up = mx.split(gate_up, 2, axis=-1)
        return gate, up


@partial(mx.compile, shapeless=True)
def silu_mul(gate: mx.array, up: mx.array) -> mx.array:
    """silu(gate) * up in fp32, cast back to the input dtype."""
    return (nn.silu(gate.astype(mx.float32)) * up.astype(mx.float32)).astype(gate.dtype)


def silu_and_mul(gate_up: mx.array, is_interleaved: bool = False) -> mx.array:
    """silu(gate) * up over the two halves of the last axis (gate_and_up)."""
    return silu_mul(*gate_and_up(gate_up, is_interleaved))


@partial(mx.compile, shapeless=True)
def gelu_tanh_mul(gate: mx.array, up: mx.array) -> mx.array:
    """gelu_tanh(gate) * up in fp32, cast back to the input dtype."""
    return (nn.gelu_approx(gate.astype(mx.float32)) * up.astype(mx.float32)).astype(gate.dtype)


def gelu_tanh_and_mul(gate_up: mx.array, is_interleaved: bool = False) -> mx.array:
    """gelu_tanh(gate) * up over the two halves of the last axis (gate_and_up)."""
    return gelu_tanh_mul(*gate_and_up(gate_up, is_interleaved))


@partial(mx.compile, shapeless=True)
def softcap_silu_mul(
    gate: mx.array, up: mx.array, gate_cap: mx.array, up_cap: mx.array
) -> mx.array:
    """softcap(gate) * sigmoid(gate) * softcap(up) in fp32, softcap(x) = cap * tanh(x / cap),
    cast back to the input dtype."""
    gate32, up32 = gate.astype(mx.float32), up.astype(mx.float32)
    capped_gate = gate_cap * mx.tanh(gate32 / gate_cap) * mx.sigmoid(gate32)
    return (capped_gate * up_cap * mx.tanh(up32 / up_cap)).astype(gate.dtype)


def softcap_silu_and_mul(
    gate_up: mx.array, gate_cap: float, up_cap: float, is_interleaved: bool = False
) -> mx.array:
    """softcap_silu_mul over the two halves of the last axis (gate_and_up)."""
    gate, up = gate_and_up(gate_up, is_interleaved)
    return softcap_silu_mul(gate, up, mx.array(gate_cap), mx.array(up_cap))


@partial(mx.compile, shapeless=True)
def sigmoid_gate(x: mx.array, gate: mx.array) -> mx.array:
    """x * sigmoid(gate), the gate broadcast over the last axis."""
    return (x.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype)


@partial(mx.compile, shapeless=True)
def sigmoid_gated_add(base: mx.array, x: mx.array, gate: mx.array) -> mx.array:
    """base + x * sigmoid(gate) in one launch."""
    out = base.astype(mx.float32) + x.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))
    return out.astype(base.dtype)


__all__ = [
    "gate_and_up",
    "gelu_tanh_and_mul",
    "gelu_tanh_mul",
    "sigmoid_gate",
    "sigmoid_gated_add",
    "silu_and_mul",
    "silu_mul",
    "softcap_silu_and_mul",
    "softcap_silu_mul",
]
