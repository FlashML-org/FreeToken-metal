"""Linear methods: a Linear's weight arrays for its scheme, and its product.

Port of FreeToken layers/quantization/linear/ (LinearConfig, LinearMethod and its unquantized
method). Divergences: linear_method picks the method instead of the (kind, layer kind)
registry, and a method has no kernel table or finalize step, MLX's op being each kind's only
kernel; MLX affine and float block modes take the place of FreeToken's fp8 / fp4 / GGUF kinds;
apply reads the arrays
by role from a mapping (the layer itself) rather than the layer's attributes, and the layer adds
its bias after apply, MLX's quantized matmul taking none. The affine method runs one token as
qmv_rows (kernel/gemm/affine/affine_qmv_rows: MLX's qmv_fast at one output row per simdgroup, the
same values) where it takes the shape (FTMETAL_QMV_ROWS), else MLX's quantized matmul. An
unquantized linear with a wider output dtype (FreeToken's bf16_linear with an fp32 output) runs a
few rows as kernel/gemm/unquantized/bf16_linear, else MLX's matmul of its inputs in that dtype.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache, partial

import mlx.core as mx

from ftmetal.env import read_env
from ftmetal.kernel.gemm.affine.affine_qmv_rows import qmv_rows, supports_qmv_rows
from ftmetal.kernel.gemm.unquantized.bf16_linear import bf16_linear
from ftmetal.layers.base import BaseOP
from ftmetal.layers.quantization.config import AffineScheme, FpBlockScheme, QuantScheme


@cache
def qmv_rows_min_rows() -> int | None:
    """FTMETAL_QMV_ROWS: from how many output rows an affine linear runs one token as qmv_rows;
    1 (default) wherever it takes the shape, 0 never (None)."""
    value = read_env("QMV_ROWS") or "1"
    if not value.isdigit():
        raise ValueError(f"FTMETAL_QMV_ROWS must be a whole number, got {value!r}")
    elif value == "0":
        return None
    else:
        return int(value)


# Up to how many rows a linear with an fp32 output runs as bf16_linear. Measured on the M4 Pro at
# Inkling 2's router (128 outputs of 2304 bf16 inputs): ahead of MLX's fp32 matmul of the cast
# inputs up to 16 rows, behind from 32.
BF16_LINEAR_MAX_ROWS = 16


@partial(mx.compile, shapeless=True)
def scale_output(y: mx.array, output_scale: mx.array) -> mx.array:
    """y times its float32 output scale, broadcast, in y's dtype."""
    return (y * output_scale).astype(y.dtype)


@dataclass(frozen=True, kw_only=True)
class LinearConfig:
    """What a linear method sizes and computes by: the shape, the scheme and the float dtype;
    out_dtype, when given, is an unquantized product's wider dtype (summed in it)."""

    in_features: int
    out_features: int
    scheme: QuantScheme | None
    dtype: mx.Dtype
    out_dtype: mx.Dtype | None = None


class LinearMethod(ABC):
    def __init__(self, cfg: LinearConfig) -> None:
        self.cfg = cfg

    @abstractmethod
    def create_weights(self, layer: BaseOP) -> None:
        """Set the layer's weight arrays: placeholders the loader replaces."""

    @abstractmethod
    def apply(self, weights: Mapping[str, mx.array], x: mx.array) -> mx.array:
        """x @ W.T."""


class UnquantizedLinearMethod(LinearMethod):
    def create_weights(self, layer: BaseOP) -> None:
        cfg = self.cfg
        layer.weight = mx.zeros((cfg.out_features, cfg.in_features), dtype=cfg.dtype)

    def apply(self, weights: Mapping[str, mx.array], x: mx.array) -> mx.array:
        weight = weights["weight"]
        out_dtype = self.cfg.out_dtype
        if out_dtype is None or out_dtype == weight.dtype:
            return x @ weight.T
        elif self.uses_bf16_linear(weight, x):
            return bf16_linear(x, weight)
        else:
            return x.astype(out_dtype) @ weight.astype(out_dtype).T

    def uses_bf16_linear(self, weight: mx.array, x: mx.array) -> bool:
        """Whether apply runs x as bf16_linear: a few rows in the weight's dtype, for fp32."""
        return (
            self.cfg.out_dtype == mx.float32
            and x.ndim == 2
            and x.shape[0] <= BF16_LINEAR_MAX_ROWS
            and x.dtype == weight.dtype
        )


class AffineLinearMethod(LinearMethod):
    def __init__(self, cfg: LinearConfig, scheme: AffineScheme) -> None:
        """scheme: cfg's, as its kind."""
        super().__init__(cfg)
        self.scheme = scheme

    def create_weights(self, layer: BaseOP) -> None:
        cfg = self.cfg
        for role, spec in self.scheme.layout(cfg.in_features, cfg.out_features, cfg.dtype).items():
            setattr(layer, role, mx.zeros(spec.shape, dtype=spec.dtype))

    def apply(self, weights: Mapping[str, mx.array], x: mx.array) -> mx.array:
        if self.uses_qmv_rows(weights, x):
            return qmv_rows(
                x,
                weights["weight"],
                weights["scales"],
                weights["biases"],
                group_size=self.scheme.group_size,
                bits=self.scheme.bits,
            )
        else:
            return self.matmul(x, weights["weight"], weights["scales"], weights["biases"])

    def uses_qmv_rows(self, weights: Mapping[str, mx.array], x: mx.array) -> bool:
        """Whether apply runs x as qmv_rows: one token of a shape it takes, from
        qmv_rows_min_rows() output rows."""
        weight = weights["weight"]
        min_rows = qmv_rows_min_rows()
        return (
            min_rows is not None
            and weight.shape[0] >= min_rows
            and supports_qmv_rows(
                x, weight, weights["scales"], self.scheme.group_size, self.scheme.bits
            )
        )

    def apply_rows(
        self, weights: Mapping[str, mx.array], x: mx.array, start: int, stop: int
    ) -> mx.array:
        """x through the output rows start..stop alone (MLX's quantized matmul)."""
        rows = slice(start, stop)
        return self.matmul(
            x, weights["weight"][rows], weights["scales"][rows], weights["biases"][rows]
        )

    def matmul(self, x: mx.array, w: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
        return mx.quantized_matmul(
            x,
            w,
            scales,
            biases,
            transpose=True,
            group_size=self.scheme.group_size,
            bits=self.scheme.bits,
            mode="affine",
        )


class FpBlockLinearMethod(LinearMethod):
    """An output_scale is one float32 per output row, [out, 1]: the parts of a fused Linear
    each bring their own."""

    def __init__(self, cfg: LinearConfig, scheme: FpBlockScheme) -> None:
        """scheme: cfg's, as its kind."""
        super().__init__(cfg)
        self.scheme = scheme

    def create_weights(self, layer: BaseOP) -> None:
        cfg = self.cfg
        for role, spec in self.scheme.layout(cfg.in_features, cfg.out_features, cfg.dtype).items():
            setattr(layer, role, mx.zeros(spec.shape, dtype=spec.dtype))
        if self.scheme.has_output_scale:
            layer.output_scale = mx.zeros((cfg.out_features, 1), dtype=mx.float32)

    def apply(self, weights: Mapping[str, mx.array], x: mx.array) -> mx.array:
        y = mx.quantized_matmul(
            x,
            weights["weight"],
            weights["scales"],
            transpose=True,
            group_size=self.scheme.group_size,
            bits=self.scheme.bits,
            mode=self.scheme.mode,
        )
        if self.scheme.has_output_scale:
            return scale_output(y, weights["output_scale"].T)
        else:
            return y


def linear_method(cfg: LinearConfig) -> LinearMethod:
    if cfg.scheme is None:
        return UnquantizedLinearMethod(cfg)
    elif isinstance(cfg.scheme, AffineScheme):
        return AffineLinearMethod(cfg, cfg.scheme)
    else:
        return FpBlockLinearMethod(cfg, cfg.scheme)


__all__ = [
    "AffineLinearMethod",
    "FpBlockLinearMethod",
    "LinearConfig",
    "LinearMethod",
    "UnquantizedLinearMethod",
    "linear_method",
    "scale_output",
]
