"""Token embedding whose table, lookup and tied LM head product are its scheme's embedding
method's.

Port of FreeToken layers/embedding.py. Divergences: no vocab parallelism, so
VocabParallelEmbedding is Embedding; an untied head is a plain Linear and the tied
head is as_linear here (ParallelLMHead is gone); the layer takes its scheme rather than the
quant config and prefix it would be looked up by.
"""

from __future__ import annotations

import mlx.core as mx

from ftmetal.layers.base import BaseOP
from ftmetal.layers.exact_lm_head import (
    DEFAULT_BITS,
    DEFAULT_CANDIDATES,
    DEFAULT_GROUP_SIZE,
    exact_top1_logits,
    quantize_shadow,
)
from ftmetal.layers.quantization.config import QuantScheme
from ftmetal.layers.quantization.embedding import (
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
        bits: int = DEFAULT_BITS,
        group_size: int = DEFAULT_GROUP_SIZE,
        candidates: int = DEFAULT_CANDIDATES,
    ) -> bool:
        """Build the quantized recall shadow for exact greedy decoding (exact_lm_head).
        The BF16 table stays untouched for embedding lookup and candidate verification.
        Returns whether the fast head is available for this table."""
        if not isinstance(self.quant_method, UnquantizedEmbeddingMethod):
            self._exact_ready = False
            return False
        weight = self.weight
        if weight.dtype != mx.bfloat16 or bits not in (4, 8):
            self._exact_ready = False
            return False
        self.fast_weight, self.fast_scales, self.fast_biases = quantize_shadow(
            weight, group_size=group_size, bits=bits
        )
        self._exact_bits = bits
        self._exact_group_size = group_size
        self._exact_candidates = candidates
        self._exact_ready = True
        return True

    def as_linear_exact(self, x: mx.array) -> mx.array:
        """Tied LM head for greedy decoding: -inf logits except the verified BF16 argmax."""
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
