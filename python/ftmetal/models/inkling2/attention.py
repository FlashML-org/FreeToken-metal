"""Inkling 2 attention for one visit of a window or global layer.

    q = l2clip(Wq xq * q_scale)            (* log_scale(position) on global layers)
    k = l2clip(conv(Wk xk))                 static taps, plus per-token taps on global layers
    v = rmsnorm(conv(Wv xv))                per head, no weight
    bias[t, h, d] = l2clip(Wr xq * rel_scale)[t, h] @ rel_proj[:, d]   for d < rel_extent
    o = Wo(sigmoid(Wg xq) * softmax([q.k * scale + bias, sink(xq)]) v)

The sink is one more logit per token and head, with no value behind it.

Port of FreeToken models/inkling2/attention.py. Divergences: the four projections of the
query input are one fused Linear and the key and value ones their own (their inputs differ on
global layers and on a loop layer's later passes), a global layer's tap projections Linears
beside them, each in the scheme its checkpoint stores it in (an mlx-vlm conversion's affine
ones); prefill and decode run the same kernels (q_prep, short_conv), where FreeToken
fuses a decode step's into one (attention_prologue); the attention is the paged backend's,
handed the sinks and the bias by distance of each query (FreeToken's extend_attention and
decode_attention kernels), and its output gate a launch of its own.
"""

from __future__ import annotations

import math

import mlx.core as mx

from ftmetal.attention.base import AttentionSpec
from ftmetal.attention.full.common import FullAttnBackend
from ftmetal.attention.metadata import AttnType
from ftmetal.context import get_global_ctx
from ftmetal.core import Batch
from ftmetal.kernel.models.inkling2.output_gate import output_gate
from ftmetal.kernel.models.inkling2.q_prep import q_prep
from ftmetal.kernel.models.inkling2.short_conv import EPI_L2_CLIP, EPI_RMS_NORM, short_conv
from ftmetal.layers.base import BaseOP
from ftmetal.layers.linear import Linear, LinearMerged
from ftmetal.models.config import ModelConfig, scheme_of, schemes_of
from ftmetal.models.inkling2.config import Inkling2Args
from ftmetal.models.inkling2.state import conv_state
from ftmetal.models.inkling2.weight import Q_PARTS


class Inkling2Attention(BaseOP):
    def __init__(
        self,
        config: ModelConfig,
        args: Inkling2Args,
        layer_id: int,
        *,
        prefix: str,
        dtype: mx.Dtype,
    ) -> None:
        """prefix: the attention's checkpoint module, which names its projections' schemes."""
        super().__init__()
        self.layer_id = layer_id
        self.is_swa = args.is_swa(layer_id)
        self.attn_type = AttnType.SWA if self.is_swa else AttnType.FULL
        self.num_heads = args.num_heads
        self.num_kv = args.num_kv_heads
        self.head_dim = args.head_dim
        self.d_rel = args.d_rel
        self.rel_extent = args.sliding_window if self.is_swa else args.rel_extent
        self.qk_clip = args.qk_clip
        self.rel_clip = args.rel_clip
        self.eps = args.rms_norm_eps
        self.log_scaling = (
            None if self.is_swa else (args.log_scaling_n_floor, args.log_scaling_alpha)
        )
        hidden, kernel = args.hidden_size, args.conv_kernel
        q_dim, kv_dim = self.num_heads * self.head_dim, self.num_kv * self.head_dim
        # The fused projection's columns: the queries, then these.
        self.rel_off = q_dim
        self.gate_off = self.rel_off + self.num_heads * self.d_rel
        self.sink_off = self.gate_off + q_dim
        self.q_proj = LinearMerged(
            hidden,
            [q_dim, self.num_heads * self.d_rel, q_dim, self.num_heads],
            schemes=schemes_of(config, prefix, Q_PARTS),
            part_names=Q_PARTS,
            dtype=dtype,
        )

        def linear(name: str, input_size: int, output_size: int) -> Linear:
            scheme = scheme_of(config, f"{prefix}.{name}")
            return Linear(input_size, output_size, scheme=scheme, dtype=dtype)

        self.wk_dv = linear("wk_dv", hidden, kv_dim)
        self.wv_dv = linear("wv_dv", hidden, kv_dim)
        self.wo_ud = linear("wo_ud", q_dim, hidden)
        # Static taps by backward lag; a global layer adds each token's own, per head.
        self.k_conv = mx.zeros((kv_dim, kernel), dtype=mx.float32)
        self.v_conv = mx.zeros((kv_dim, kernel), dtype=mx.float32)
        if not self.is_swa:
            self.k_taps = linear("k_taps", hidden, self.num_kv * kernel)
            self.v_taps = linear("v_taps", hidden, self.num_kv * kernel)
        self.conv_scale = 1.0 / math.sqrt((kernel if self.is_swa else 2 * kernel) + 1)
        self.q_scale = mx.ones((self.num_heads, self.head_dim), dtype=dtype)
        self.rel_scale = mx.ones((self.num_heads, self.d_rel), dtype=dtype)
        self.rel_proj = mx.zeros((self.d_rel, self.rel_extent), dtype=mx.float32)

    def conv(
        self,
        x: mx.array,
        x_in: mx.array,
        part: str,
        epilogue: int,
        epi_arg: float,
        visit: int,
        batch: Batch,
    ) -> mx.array:
        """The key or value convolution of the projection x of x_in, under its epilogue: [T,
        num_kv, D]."""
        dynamic = None if self.is_swa else self[f"{part}_taps"].forward(x_in)
        out = short_conv(
            x,
            self[f"{part}_conv"],
            *conv_state(x, visit, part, batch),
            self.conv_scale,
            dynamic=dynamic,
            head_dim=self.head_dim,
            epilogue=epilogue,
            epi_arg=epi_arg,
        )
        return out.reshape(x.shape[0], self.num_kv, self.head_dim)

    def forward(
        self, xq: mx.array, xk: mx.array, xv: mx.array, visit: int, batch: Batch
    ) -> mx.array:
        """xq / xk / xv [T, hidden], the layer's normed query, key and value inputs."""
        num_tokens = xq.shape[0]
        qs = self.q_proj.forward(xq)
        q, rel, sinks = q_prep(
            qs,
            self.q_scale,
            self.rel_scale,
            batch.positions,
            rel_off=self.rel_off,
            sink_off=self.sink_off,
            q_clip=self.qk_clip,
            rel_clip=self.rel_clip,
            log_scaling=self.log_scaling,
        )
        k = self.conv(self.wk_dv.forward(xk), xk, "k", EPI_L2_CLIP, self.qk_clip, visit, batch)
        v = self.conv(self.wv_dv.forward(xv), xv, "v", EPI_RMS_NORM, self.eps, visit, batch)
        backend = get_global_ctx().attn_backends[self.attn_type]
        assert isinstance(backend, FullAttnBackend)
        rel_bias = rel.reshape(num_tokens * self.num_heads, self.d_rel) @ self.rel_proj
        rel_bias = rel_bias.reshape(num_tokens, self.num_heads, self.rel_extent)
        spec = AttentionSpec(sinks=sinks, rel_bias=rel_bias)
        out = backend.forward(q, k, v, visit, batch, spec)
        return self.wo_ud.forward(output_gate(out, qs, self.gate_off))


__all__ = ["Inkling2Attention"]
