"""Token embedding whose table, lookup and tied LM head product are its scheme's embedding
method's.

Port of FreeToken layers/embedding.py. Divergences: no vocab parallelism, so
VocabParallelEmbedding is Embedding; an untied head is a plain Linear and the tied
head is as_linear here (ParallelLMHead is gone); the layer takes its scheme rather than the
quant config and prefix it would be looked up by.
"""

from __future__ import annotations

import mlx.core as mx

from ftmetal.kernel.gemm.affine.affine_qmv_rows import QMV_FAST_INPUT_STEP
from ftmetal.layers.base import BaseOP
from ftmetal.layers.exact_lm_head import (
    DEFAULT_BITS,
    DEFAULT_CANDIDATES,
    DEFAULT_GROUP_SIZE,
    exact_top1_logits,
    exact_top1_logits_affine,
    quantize_affine_shadow,
    quantize_shadow,
)
from ftmetal.layers.quantization.config import QuantScheme
from ftmetal.layers.quantization.embedding import (
    AffineEmbeddingMethod,
    EmbeddingConfig,
    UnquantizedEmbeddingMethod,
    embedding_method,
)


class Embedding(BaseOP):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        scheme: QuantScheme | None = None,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        cfg = EmbeddingConfig(
            num_embeddings=num_embeddings, embedding_dim=embedding_dim, scheme=scheme, dtype=dtype
        )
        self.quant_method = embedding_method(cfg)
        self.quant_method.create_weights(self)

    def forward(self, input_ids: mx.array) -> mx.array:
        return self.quant_method.embed(self, input_ids)

    def as_linear(self, x: mx.array) -> mx.array:
        """x @ weight.T: the tied LM head."""
        return self.quant_method.logits(self, x)

    def prepare_exact_lm_head(
        self,
        *,
        bits: int | None = None,
        group_size: int = DEFAULT_GROUP_SIZE,
        candidates: int | None = None,
    ) -> bool:
        """Build the quantized recall shadow for exact greedy decoding (exact_lm_head).
        The base table (BF16 or affine, and its scales/biases) stays untouched for embedding
        lookup and candidate verification. Returns whether the fast head is available."""
        if isinstance(self.quant_method, UnquantizedEmbeddingMethod):
            weight = self.weight
            use_bits = DEFAULT_BITS if bits is None else bits
            if (
                weight.dtype != mx.bfloat16
                or use_bits not in QMV_FAST_INPUT_STEP
                or group_size not in (32, 64, 128)
            ):
                self._exact_ready = False
                return False
            self.fast_weight, self.fast_scales, self.fast_biases = quantize_shadow(
                weight, group_size=group_size, bits=use_bits
            )
            self._exact_kind = "bf16"
            self._exact_bits = use_bits
            self._exact_group_size = group_size
            self._exact_candidates = DEFAULT_CANDIDATES if candidates is None else candidates
            self._exact_ready = True
            return True
        if isinstance(self.quant_method, AffineEmbeddingMethod):
            scheme = self.quant_method.scheme
            base_bits = scheme.bits
            base_group = scheme.group_size
            # The int4 base head is already a 4-bit qmv: a recall shadow adds overhead without
            # a net speedup (measured slower at 2- and 3-bit shadows), so only int8 opts in.
            if base_bits != 8 or base_group not in (32, 64, 128):
                self._exact_ready = False
                return False
            # A 2-bit recall shadow with 128 candidates was verified top-1-exact over 336
            # real decode hidden states and beats a 4-bit shadow (+13.3% vs +6.5% at 2048).
            use_bits = 2 if bits is None else bits
            if use_bits not in QMV_FAST_INPUT_STEP or group_size not in (32, 64, 128):
                self._exact_ready = False
                return False
            use_candidates = (
                (128 if use_bits == 2 else DEFAULT_CANDIDATES) if candidates is None else candidates
            )
            self.fast_weight, self.fast_scales, self.fast_biases = quantize_affine_shadow(
                self.weight,
                self.scales,
                self.biases,
                base_bits=base_bits,
                base_group_size=base_group,
                bits=use_bits,
                group_size=group_size,
            )
            self._exact_kind = "affine"
            self._exact_bits = use_bits
            self._exact_group_size = group_size
            self._base_bits = base_bits
            self._base_group_size = base_group
            self._exact_candidates = use_candidates
            self._exact_ready = True
            return True
        self._exact_ready = False
        return False

    def as_linear_exact(self, x: mx.array) -> mx.array:
        """Tied LM head for greedy decoding: -inf logits except the exact argmax."""
        if self._exact_kind == "affine":
            return exact_top1_logits_affine(
                x,
                self.weight,
                self.scales,
                self.biases,
                base_group_size=self._base_group_size,
                base_bits=self._base_bits,
                shadow_weight=self.fast_weight,
                shadow_scales=self.fast_scales,
                shadow_biases=self.fast_biases,
                shadow_group_size=self._exact_group_size,
                shadow_bits=self._exact_bits,
                candidates=self._exact_candidates,
            )
        return exact_top1_logits(
            x,
            self.weight,
            self.fast_weight,
            self.fast_scales,
            self.fast_biases,
            group_size=self._exact_group_size,
            bits=self._exact_bits,
            candidates=self._exact_candidates,
        )


__all__ = ["Embedding"]
