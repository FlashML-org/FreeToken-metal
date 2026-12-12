# Copyright 2026 Nace.AI. Apache-2.0.
"""Text decoder adapted from nace-ai/Hy4-flash-MLX-4bit, revision 5f41b03.

Uses disk-backed routed experts and Engram tables. Omits vision and speculative decoding.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np


class KVCache:
    """Request-local latent keys, rotary keys and sparse index state."""

    offset = 0

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        if self.offset:
            keys = mx.concatenate([self.keys, keys], axis=2)
            values = mx.concatenate([self.values, values], axis=2)
        self.keys, self.values = keys, values
        self.offset = keys.shape[2]
        return keys, values


# The fused norm uses fp32 epsilon even for bf16 inputs.
TORCH_RMS_EPS = float(np.finfo(np.float32).eps)
FP8_E4M3_MAX = 448.0


@dataclass
class TextArgs:
    vocab_size: int = 120832
    hidden_size: int = 3072
    intermediate_size: int = 13824
    moe_intermediate_size: int = 1536
    num_hidden_layers: int = 42
    num_attention_heads: int = 32
    swa_num_attention_heads: int = 64
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    swa_qk_nope_head_dim: int = 192
    swa_qk_rope_head_dim: int = 64
    swa_v_head_dim: int = 256
    q_lora_rank: int = 1024
    kv_lora_rank: int = 512
    rms_norm_eps: float = 1e-5
    n_routed_experts: int = 512
    num_experts_per_tok: int = 16
    n_shared_experts: int = 1
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 3.998
    routed_expert_hidden_size: int = 1536
    swiglu_limit: float = 10.0
    hc_mult: int = 4
    hc_magnitude: float = 2.0
    hc_eps: float = 1e-6
    sliding_window: int = 512
    layer_types: Optional[List[str]] = None
    mlp_layer_types: Optional[List[str]] = None
    rope_parameters: Optional[Dict[str, Any]] = None
    compressed_indexer_compress_ratio: int = 4
    compressed_indexer_num_attention_heads: int = 16
    compressed_indexer_head_dim: int = 128
    compressed_indexer_group_topk: int = 512
    engram_layer_ids: Optional[List[int]] = None
    engram_max_ngram_size: int = 3
    engram_n_head_per_ngram: int = 8
    engram_n_embed_per_ngram: int = 768
    engram_layer_head_vocab_sizes: Optional[Dict[str, Any]] = None
    engram_pad_id: int = 120002
    engram_fp8_embedding: bool = True
    engram_seed: int = 0
    engram_lookup_table_size: int = 120818

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = [
                "indexed_attention" if i < 2 or (i - 1) % 4 == 0 else "sliding_attention"
                for i in range(self.num_hidden_layers)
            ]
        # Legacy spellings ("deepseek_sparse_attention", ...) all mean the indexed layers.
        self.layer_types = [
            "sliding_attention" if t == "sliding_attention" else "indexed_attention"
            for t in self.layer_types
        ]
        if self.mlp_layer_types is None:
            self.mlp_layer_types = ["dense"] + ["sparse"] * (self.num_hidden_layers - 1)
        rp = self.rope_parameters or {}
        self.rope_theta = {"sliding_attention": 10000.0, "indexed_attention": 10000000.0}
        for k, v in rp.items():
            kind = "sliding_attention" if k == "sliding_attention" else "indexed_attention"
            if isinstance(v, dict) and "rope_theta" in v:
                self.rope_theta[kind] = float(v["rope_theta"])

    @property
    def candidate_topk(self) -> int:
        return self.compressed_indexer_group_topk * self.compressed_indexer_compress_ratio


@dataclass
class ModelArgs:
    text: TextArgs
    image_token_id: int
    video_token_id: int
    model_type: str = "hy_v4_flash"

    @classmethod
    def from_dict(cls, config: dict) -> ModelArgs:
        text = config["text_config"]
        args = TextArgs(**{f.name: text[f.name] for f in fields(TextArgs) if f.name in text})
        return cls(args, config.get("image_token_id", 120120), config.get("video_token_id", 120124))


def rms_norm_like_torch(x: mx.array, weight: Optional[mx.array], eps: float) -> mx.array:
    """Normalize in fp32, round to the input dtype, then scale."""
    xf = x.astype(mx.float32)
    y = (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(x.dtype)
    return y if weight is None else weight * y


class TorchRMSNorm(nn.Module):
    """torch.nn.RMSNorm(dims) with eps=None, as the Engram layers use it."""

    def __init__(self, dims: int):
        super().__init__()
        self.weight = mx.ones((dims,))

    def __call__(self, x):
        return torch_rms_norm(x, self.weight)


def torch_rms_norm(x: mx.array, weight: Optional[mx.array]) -> mx.array:
    xf = x.astype(mx.float32)
    y = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + TORCH_RMS_EPS)
    if weight is not None:
        y = y * weight.astype(mx.float32)
    return y.astype(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x):
        return rms_norm_like_torch(x, self.weight, self.eps)


def rope_like_torch(x: mx.array, positions: mx.array, inv_freq: mx.array) -> mx.array:
    """Interleaved-pair RoPE on the whole last axis, as the reference computes it for text: cos/sin
    from fp32 frequencies rounded to the activation dtype, the rotation itself in fp32."""
    freqs = positions.astype(mx.float32)[:, None] * inv_freq[None, :]  # [T, D/2]
    cos = mx.cos(freqs).astype(x.dtype).astype(mx.float32)
    sin = mx.sin(freqs).astype(x.dtype).astype(mx.float32)
    xf = x.astype(mx.float32)
    shape = xf.shape
    pairs = xf.reshape(*shape[:-1], shape[-1] // 2, 2)
    x0, x1 = pairs[..., 0], pairs[..., 1]
    out = mx.stack([x0 * cos - x1 * sin, x1 * cos + x0 * sin], axis=-1)
    return out.reshape(shape).astype(x.dtype)


def sink_attention_like_torch(q, k, v, scale, mask, sinks):
    """Include a sink in fp32 softmax, then drop it before the value product."""
    dt = q.dtype
    w = (q @ k.transpose(0, 1, 3, 2)) * mx.array(scale, dt)
    w = mx.where(mask, w, mx.array(mx.finfo(dt).min, dt)).astype(mx.float32)
    B, H, T, S = w.shape
    sink = mx.broadcast_to(sinks.astype(mx.float32).reshape(1, H, 1, 1), (B, H, T, 1))
    w = mx.concatenate([w, sink], axis=-1)
    w = w - mx.max(w, axis=-1, keepdims=True)
    p = mx.softmax(w, axis=-1)[..., :S].astype(v.dtype)
    return p @ v


class HyperConnection(nn.Module):
    """hc_attn_layer.hc_pre / hc_mlp_layer.hc_pre: fn [2N, N*D], base [2N], scale [2]; all fp32."""

    def __init__(self, a: TextArgs):
        super().__init__()
        n = a.hc_mult
        self.hc_fn = mx.zeros((2 * n, n * a.hidden_size), dtype=mx.float32)
        self.hc_base = mx.zeros((2 * n,), dtype=mx.float32)
        self.hc_scale = mx.zeros((2,), dtype=mx.float32)
        self.n = n
        self.eps = a.rms_norm_eps
        self.hc_eps = a.hc_eps
        self.magnitude = a.hc_magnitude

    def __call__(self, streams: mx.array):
        B, T, N, D = streams.shape
        flat = streams.reshape(B, T, N * D).astype(mx.float32)
        rs = mx.rsqrt(mx.mean(flat * flat, axis=-1, keepdims=True) + self.eps)
        mixes = (flat @ self.hc_fn.astype(mx.float32).T) * rs
        base = self.hc_base.astype(mx.float32)
        scale = self.hc_scale.astype(mx.float32)
        pre = mx.sigmoid(mixes[..., : self.n] * scale[0] + base[: self.n]) + self.hc_eps
        post = (
            self.magnitude * mx.sigmoid(mixes[..., self.n :] * scale[1] + base[self.n :])
            + self.hc_eps
        )
        out = mx.sum(pre[..., None] * streams.astype(mx.float32), axis=2)
        return post, out.astype(streams.dtype)


class HCWrap(nn.Module):
    def __init__(self, a: TextArgs):
        super().__init__()
        self.hc_pre = HyperConnection(a)


class HyperHead(nn.Module):
    def __init__(self, a: TextArgs):
        super().__init__()
        n = a.hc_mult
        self.hc_head_fn = mx.zeros((n, n * a.hidden_size), dtype=mx.float32)
        self.hc_head_base = mx.zeros((n,), dtype=mx.float32)
        self.hc_head_scale = mx.zeros((1,), dtype=mx.float32)
        self.eps = a.rms_norm_eps
        self.hc_eps = a.hc_eps

    def __call__(self, x: mx.array) -> mx.array:
        B, T, N, D = x.shape
        flat = x.reshape(B, T, N * D).astype(mx.float32)
        rs = mx.rsqrt(mx.mean(flat * flat, axis=-1, keepdims=True) + self.eps)
        mixes = (flat @ self.hc_head_fn.astype(mx.float32).T) * rs
        pre = mx.sigmoid(
            mixes * self.hc_head_scale.astype(mx.float32) + self.hc_head_base.astype(mx.float32)
        )
        pre = pre + self.hc_eps
        return mx.sum(pre[..., None] * x.astype(mx.float32), axis=2).astype(x.dtype)


class CompressedIndexer(nn.Module):
    """Recall each query's own group and the highest scoring earlier groups."""

    def __init__(self, a: TextArgs):
        super().__init__()
        h, d = a.compressed_indexer_num_attention_heads, a.compressed_indexer_head_dim
        self.query_projection = nn.Linear(a.q_lora_rank, h * d, bias=False)
        self.head_weight_projection = nn.Linear(a.hidden_size, h, bias=False)
        self.token_key_projection = nn.Linear(a.hidden_size, d, bias=False)
        self.token_key_norm = RMSNorm(d, a.rms_norm_eps)
        self.key_value_projection = nn.Linear(d, d, bias=False)
        self.key_gate_projection = nn.Linear(d, d, bias=False)
        self.key_norm = RMSNorm(d, a.rms_norm_eps)
        self.intra_group_ape = mx.zeros((a.compressed_indexer_compress_ratio, d), dtype=mx.float32)
        self.ratio = a.compressed_indexer_compress_ratio
        self.n_heads, self.head_dim = h, d
        self.group_topk = a.compressed_indexer_group_topk
        self.rope = a.qk_rope_head_dim
        theta = a.rope_theta["indexed_attention"]
        self._inv_freq = 1.0 / (theta ** (mx.arange(0, self.rope, 2, dtype=mx.float32) / self.rope))

    def _rope_tail(self, x, positions):
        """_apply_partial_rotary_pos_emb: rotate the trailing rope channels at positions."""
        r = self.rope
        return mx.concatenate(
            [x[..., :-r], rope_like_torch(x[..., -r:], positions, self._inv_freq)], axis=-1
        )

    def token_keys(self, x: mx.array) -> mx.array:
        return self.token_key_norm(self.token_key_projection(x))

    def pool(self, token_keys: mx.array, g0: int) -> mx.array:
        """[B, G * ratio, d] token keys of groups g0, g0 + 1, ... -> [B, G, d] roped group keys."""
        B, n, d = token_keys.shape
        G = n // self.ratio
        x = token_keys.reshape(B, G, self.ratio, d).astype(mx.float32)
        gates = mx.softmax(
            self.key_gate_projection(x) + self.intra_group_ape.astype(mx.float32), axis=2
        )
        pooled = mx.sum(self.key_value_projection(x) * gates, axis=2)
        keys = self.key_norm(pooled).astype(token_keys.dtype)
        return self._rope_tail(keys, (g0 + mx.arange(G)) * self.ratio)

    def group_logits(self, x, q_resid, group_keys, positions) -> mx.array:
        """[B, T, G] fp32 scores; a query's own group and later ones are -inf (never scored)."""
        B, T, _ = x.shape
        H, d = self.n_heads, self.head_dim
        q = self.query_projection(q_resid).reshape(B, T, H, d).transpose(0, 2, 1, 3)
        q = self._rope_tail(q, positions).astype(mx.float32)  # [B, H, T, d]
        hw = self.head_weight_projection(x).astype(mx.float32) * (H**-0.5 * d**-0.5)  # [B, T, H]
        scores = mx.maximum(
            q @ group_keys.astype(mx.float32)[:, None].transpose(0, 1, 3, 2), 0.0
        )  # [B, H, T, G]
        logits = (hw[:, :, None, :] @ scores.transpose(0, 2, 1, 3)).squeeze(-2)
        G = group_keys.shape[1]
        return mx.where(
            mx.arange(G)[None, :] >= (positions // self.ratio)[:, None], -mx.inf, logits
        )

    def recall(self, x, q_resid, group_keys, positions, n_keys: int) -> mx.array:
        """Return recalled keys for each query before applying the causal mask."""
        B, T, _ = x.shape
        r, G = self.ratio, group_keys.shape[1]
        logits = self.group_logits(x, q_resid, group_keys, positions)
        qg = positions // r  # the query's own group: recalled always
        k = min(self.group_topk - 1, G)
        picked = mx.argpartition(-logits, k - 1, axis=-1)[..., :k]
        n_groups = (n_keys + r - 1) // r
        sel = mx.put_along_axis(
            mx.zeros((B, T, n_groups), dtype=mx.bool_), picked, mx.array(True), axis=-1
        )
        sel = sel | (mx.arange(n_groups)[None, :] == qg[:, None])
        return mx.take(sel, mx.arange(n_keys) // r, axis=-1)


class Attention(nn.Module):
    def __init__(self, a: TextArgs, layer_idx: int):
        super().__init__()
        self.sliding = a.layer_types[layer_idx] == "sliding_attention"
        s = self.sliding
        self.num_heads = a.swa_num_attention_heads if s else a.num_attention_heads
        self.nope = a.swa_qk_nope_head_dim if s else a.qk_nope_head_dim
        self.rope = a.swa_qk_rope_head_dim if s else a.qk_rope_head_dim
        self.v_dim = a.swa_v_head_dim if s else a.v_head_dim
        self.qk_dim = self.nope + self.rope
        self.kv_lora_rank = a.kv_lora_rank
        self.scale = self.qk_dim**-0.5
        self.window = a.sliding_window
        self.candidate_topk = a.candidate_topk
        H = self.num_heads

        self.q_a_proj = nn.Linear(a.hidden_size, a.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(a.q_lora_rank, a.rms_norm_eps)
        self.q_b_proj = nn.Linear(a.q_lora_rank, H * self.qk_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(a.hidden_size, a.kv_lora_rank + self.rope, bias=False)
        self.kv_a_layernorm = RMSNorm(a.kv_lora_rank, a.rms_norm_eps)
        self.kv_b_proj = nn.Linear(a.kv_lora_rank, H * (self.nope + self.v_dim), bias=False)
        self.linear_gate = nn.Linear(a.hidden_size, H * self.v_dim, bias=False)
        self.o_proj = nn.Linear(H * self.v_dim, a.hidden_size, bias=False)
        self.post_proj_norm = RMSNorm(a.hidden_size, a.rms_norm_eps)
        self.learnable_sink_param = mx.zeros((H,), dtype=mx.float32)
        if not s:
            self.compressed_indexer = CompressedIndexer(a)
        theta = a.rope_theta["sliding_attention" if s else "indexed_attention"]
        self._inv_freq = 1.0 / (theta ** (mx.arange(0, self.rope, 2, dtype=mx.float32) / self.rope))

    def __call__(self, x: mx.array, positions: mx.array, cache: Optional[KVCache]):
        B, T, _ = x.shape
        H = self.num_heads
        gate = self.linear_gate(x).reshape(B, T, H, self.v_dim)

        q_resid = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(q_resid).reshape(B, T, H, self.qk_dim).transpose(0, 2, 1, 3)
        q_pass, q_rot = q[..., : self.nope], q[..., self.nope :]

        ckv = self.kv_a_proj_with_mqa(x)
        k_pass = self.kv_a_layernorm(ckv[..., : self.kv_lora_rank]).reshape(
            B, 1, T, self.kv_lora_rank
        )
        k_rot = ckv[..., self.kv_lora_rank :].reshape(B, 1, T, self.rope)

        q_rot = rope_like_torch(q_rot, positions, self._inv_freq)
        k_rot = rope_like_torch(k_rot, positions, self._inv_freq)

        offset = cache.offset if cache is not None else 0
        if cache is not None:
            k_pass, k_rot = cache.update_and_fetch(k_pass, k_rot)
        S = k_pass.shape[2]
        recall = keep = None
        if not self.sliding:
            recall, keep = self._indexer_recall(x, q_resid, positions, cache, offset, S)

        start = 0
        if self.sliding:
            start = max(0, offset - (self.window - 1))
            k_pass, k_rot = k_pass[:, :, start:], k_rot[:, :, start:]
            S = k_pass.shape[2]

        kv = self.kv_b_proj(k_pass).reshape(B, S, H, self.nope + self.v_dim).transpose(0, 2, 1, 3)
        k_nope, values = kv[..., : self.nope], kv[..., self.nope :]
        keys = mx.concatenate([k_nope, mx.broadcast_to(k_rot, (B, H, S, self.rope))], axis=-1)
        queries = mx.concatenate([q_pass, q_rot], axis=-1)

        qpos = mx.arange(offset, offset + T)[:, None]
        kpos = mx.arange(start, start + S)[None, :]
        mask = kpos <= qpos
        if self.sliding:
            mask = mask & (kpos > qpos - self.window)
        if recall is not None:
            mask = mask & recall[:, None]

        out = sink_attention_like_torch(
            queries, keys, values, self.scale, mask, self.learnable_sink_param
        )
        out = out.transpose(0, 2, 1, 3) * mx.sigmoid(gate)
        out = self.post_proj_norm(self.o_proj(out.reshape(B, T, H * self.v_dim)))
        return out if keep is None else mx.depends(out, keep)

    def _indexer_recall(self, x, q_resid, positions, cache, offset: int, S: int):
        """Pool completed groups once the context exceeds the dense attention limit."""
        ci = self.compressed_indexer
        r = ci.ratio
        tk = ci.token_keys(x)
        G = S // r
        if cache is None:
            if S <= self.candidate_topk:
                return None, None
            return ci.recall(x, q_resid, ci.pool(tk[:, : G * r], 0), positions, S), None
        buf = getattr(cache, "hy_index_tk", None)
        if offset > 0 and (buf is None or buf.shape[1] < offset):
            raise ValueError(
                "This cache has no indexer token keys for its earlier positions; Hy4-flash "
                "caches are not restorable from mlx-lm prompt-cache files."
            )
        if buf is None or buf.shape[1] < S:
            grown = mx.zeros((x.shape[0], cache.keys.shape[2], tk.shape[-1]), tk.dtype)
            if offset:
                grown[:, :offset] = buf[:, :offset]
            buf = grown
        buf[:, offset:S] = tk
        cache.hy_index_tk = buf
        valid = min(getattr(cache, "hy_index_groups", 0), offset // r)
        cache.hy_index_groups = valid
        if S <= self.candidate_topk:
            return None, buf
        gbuf = getattr(cache, "hy_index_gk", None)
        if gbuf is None or gbuf.shape[1] < G:
            grown = mx.zeros((x.shape[0], buf.shape[1] // r, tk.shape[-1]), tk.dtype)
            if valid:
                grown[:, :valid] = gbuf[:, :valid]
            gbuf = grown
        if G > valid:
            gbuf[:, valid:G] = ci.pool(buf[:, valid * r : G * r], valid)
        cache.hy_index_gk, cache.hy_index_groups = gbuf, G
        return ci.recall(x, q_resid, gbuf[:, :G], positions, S), buf


class MLP(nn.Module):
    def __init__(self, a: TextArgs, intermediate: int, residual_sublayer: bool):
        super().__init__()
        self.gate_proj = nn.Linear(a.hidden_size, intermediate, bias=False)
        self.up_proj = nn.Linear(a.hidden_size, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, a.hidden_size, bias=False)
        if residual_sublayer:
            self.post_fc2_norm = RMSNorm(a.hidden_size, a.rms_norm_eps)
        self.residual_sublayer = residual_sublayer

    def __call__(self, x):
        y = self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.post_fc2_norm(y) if self.residual_sublayer else y


class ClampedSwiGLU(nn.Module):
    def __init__(self, limit: float):
        super().__init__()
        self.limit = limit

    def __call__(self, up, gate):
        gate = mx.minimum(gate, self.limit)
        up = mx.clip(up, -self.limit, self.limit)
        return nn.silu(gate) * up


class Router(nn.Module):
    def __init__(self, a: TextArgs):
        super().__init__()
        self.weight = mx.zeros((a.n_routed_experts, a.hidden_size))
        self.e_score_correction_bias = mx.zeros((a.n_routed_experts,), dtype=mx.float32)
        self.top_k = a.num_experts_per_tok
        self.n_group = a.n_group
        self.topk_group = a.topk_group
        self.norm = a.norm_topk_prob
        self.scaling = a.routed_scaling_factor
        self.n_experts = a.n_routed_experts

    def __call__(self, x):
        logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        scores = mx.sigmoid(logits)
        choice = scores + self.e_score_correction_bias.astype(mx.float32)
        if self.n_group > 1 and self.topk_group < self.n_group:
            g = choice.reshape(*choice.shape[:-1], self.n_group, -1)
            gscore = mx.sum(mx.topk(g, 2, axis=-1), axis=-1)
            drop = mx.argpartition(gscore, self.n_group - self.topk_group - 1, axis=-1)[
                ..., : self.n_group - self.topk_group
            ]
            g = mx.put_along_axis(g, drop[..., None], mx.array(-mx.inf, g.dtype), axis=-2)
            choice = g.reshape(*choice.shape)
        inds = mx.argpartition(-choice, self.top_k - 1, axis=-1)[..., : self.top_k]
        w = mx.take_along_axis(scores, inds, axis=-1)
        if self.norm:
            w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20)
        return inds, w * self.scaling


class MoE(nn.Module):
    def __init__(self, a: TextArgs):
        super().__init__()
        self.gate = Router(a)
        latent = a.routed_expert_hidden_size
        self.shared_experts = MLP(
            a, a.moe_intermediate_size * a.n_shared_experts, residual_sublayer=False
        )
        self.routed_expert_down_proj = nn.Linear(a.hidden_size, latent, bias=False)
        self.routed_expert_up_proj = nn.Linear(latent, a.hidden_size, bias=False)
        self.combine_output_norm = RMSNorm(a.hidden_size, a.rms_norm_eps)

    def __call__(self, x):
        inds, w = self.gate(x)
        y = self.switch_mlp(self.routed_expert_down_proj(x), inds)
        y = mx.sum(y * w[..., None], axis=-2).astype(x.dtype)
        y = self.routed_expert_up_proj(y) + self.shared_experts(x)
        return self.combine_output_norm(y)


def fp8_e4m3_round_trip(x: mx.array) -> mx.array:
    """_fp8_round_trip in the activation dtype: per-row amax/448 scale, round to e4m3 (nearest even,
    subnormals below 2^-6), back, times scale; then x + (q - x) as the reference writes it."""
    dt = x.dtype
    scale = mx.maximum(mx.max(mx.abs(x), axis=-1, keepdims=True), mx.array(1e-12, dt)) / mx.array(
        FP8_E4M3_MAX, dt
    )
    v = mx.clip(x / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX).astype(mx.float32)
    a = mx.abs(v)
    e = mx.floor(mx.log2(mx.maximum(a, 2.0**-6)))
    step = mx.power(2.0, e - 3)
    r = mx.round(a / step) * step  # round half to even
    r = mx.minimum(r, FP8_E4M3_MAX)
    q = (mx.sign(v) * r).astype(dt) * scale
    return x + (q - x)


class EngramLayer(nn.Module):
    def __init__(self, a: TextArgs, layer_id: int):
        super().__init__()
        self.layer_id = layer_id  # 1-based, as in the checkpoint config
        sizes = [s for order in a.engram_layer_head_vocab_sizes[str(layer_id)] for s in order]
        self.head_sizes = np.array(sizes, dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.head_sizes)[:-1]]).astype(np.int64)
        self.n_heads = len(sizes)
        self.n_head_per_ngram = a.engram_n_head_per_ngram
        self.max_ngram = a.engram_max_ngram_size
        head_dim = a.engram_n_embed_per_ngram // a.engram_n_head_per_ngram
        self.head_dim = head_dim
        engram_size = (a.engram_max_ngram_size - 1) * a.engram_n_embed_per_ngram
        D = a.hidden_size
        self.hidden = D
        self.hc_mult = a.hc_mult
        self.fp8 = a.engram_fp8_embedding
        self.seed = a.engram_seed
        self.pad_id = a.engram_pad_id

        self.lookup_table = mx.zeros((a.engram_lookup_table_size,), dtype=mx.int32)
        self.lookup_per_head_norms = [TorchRMSNorm(head_dim) for _ in range(self.n_heads)]
        self.value_proj = nn.Linear(engram_size, D)
        self.key_projs = [nn.Linear(engram_size, D) for _ in range(a.hc_mult)]
        self.norm_key = [TorchRMSNorm(D) for _ in range(a.hc_mult)]
        self.norm_query = [TorchRMSNorm(D) for _ in range(a.hc_mult)]
        self.unified_pre_gamma = mx.ones((D,))
        self.unified_per_hc_scales = [mx.zeros((D,)) for _ in range(a.hc_mult)]
        self._np_table = None
        self._mult = None

    def _hash_state(self):
        if self._np_table is None:
            table = np.array(self.lookup_table.astype(mx.int32), dtype=np.int64)
            compressed_vocab = int(table.max()) + 1
            half_bound = max(1, np.iinfo(np.int64).max // compressed_vocab // 2)
            gen = np.random.default_rng(self.seed + 10007 * self.layer_id)
            drawn = gen.integers(0, half_bound, size=self.max_ngram, dtype=np.int64)
            self._mult = drawn * 2 + 1
            self._np_table = table
        return self._np_table, self._mult

    def rows(self, ngram_tokens: np.ndarray) -> np.ndarray:
        """[B, T, max_ngram] token ids -> [B, T, n_heads] rows of the shared table."""
        table, mult = self._hash_state()
        n = table.shape[0]
        comp = table[np.minimum(ngram_tokens, n - 1)]
        comp = np.where(ngram_tokens < n, comp, table[self.pad_id])
        mixed = comp.astype(np.int64) * mult
        ids = []
        for size in range(2, self.max_ngram + 1):
            mix = mixed[..., 0]
            for off in range(1, size):
                mix = np.bitwise_xor(mix, mixed[..., off])
            start = (size - 2) * self.n_head_per_ngram
            moduli = self.head_sizes[start : start + self.n_head_per_ngram]
            ids.append(mix[..., None] % moduli)
        hash_ids = np.concatenate(ids, axis=-1)
        return hash_ids + self.offsets

    def __call__(self, h: mx.array, rows: mx.array, keep: mx.array) -> mx.array:
        B, T = rows.shape[:2]
        emb = self.embedding(rows).astype(h.dtype)  # [B, T, heads, head_dim]
        if self.fp8:
            emb = fp8_e4m3_round_trip(emb)
        emb = mx.stack(
            [norm(emb[:, :, i]) for i, norm in enumerate(self.lookup_per_head_norms)], axis=2
        )
        emb = emb.reshape(B, T, self.n_heads * self.head_dim)

        gates = []
        for c in range(self.hc_mult):
            key = self.norm_key[c](self.key_projs[c](emb))
            query = self.norm_query[c](h[:, :, c])
            g = mx.sum((key * query).astype(mx.float32), axis=-1).astype(h.dtype)
            g = (g.astype(mx.float32) * (self.hidden**-0.5)).astype(h.dtype)
            g = mx.sqrt(mx.maximum(mx.abs(g), mx.array(1e-6, g.dtype))) * mx.sign(g)
            gates.append(mx.sigmoid(g))
        gates = mx.stack(gates, axis=2)[..., None]  # [B, T, hc, 1]

        main = self.unified_pre_gamma * torch_rms_norm(self.value_proj(emb), None)
        branch = mx.stack([s * main for s in self.unified_per_hc_scales], axis=2)
        out = gates * main[:, :, None, :] + branch
        return mx.where(keep[:, :, None, None], out, mx.zeros_like(out))


class DecoderLayer(nn.Module):
    def __init__(self, a: TextArgs, idx: int):
        super().__init__()
        self.self_attn = Attention(a, idx)
        self.mlp = (
            MoE(a) if a.mlp_layer_types[idx] == "sparse" else MLP(a, a.intermediate_size, True)
        )
        self.input_layernorm = RMSNorm(a.hidden_size, a.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(a.hidden_size, a.rms_norm_eps)
        self.hc_attn_layer = HCWrap(a)
        self.hc_mlp_layer = HCWrap(a)
        self.has_engram = bool(a.engram_layer_ids) and (idx + 1) in a.engram_layer_ids
        if self.has_engram:
            self.engram_layer = EngramLayer(a, idx + 1)

    def __call__(self, h, positions, cache, engram_rows=None, engram_keep=None):
        dt = h.dtype
        if self.has_engram and engram_rows is not None:
            h = h + self.engram_layer(h, engram_rows, engram_keep)
        res = h
        post, x = self.hc_attn_layer.hc_pre(h)
        x = self.self_attn(self.input_layernorm(x), positions, cache)
        h = (post[..., None] * x.astype(mx.float32)[:, :, None, :] + res.astype(mx.float32)).astype(
            dt
        )
        res = h
        post, x = self.hc_mlp_layer.hc_pre(h)
        x = self.mlp(self.post_attention_layernorm(x))
        return (
            post[..., None] * x.astype(mx.float32)[:, :, None, :] + res.astype(mx.float32)
        ).astype(dt)


class HYModel(nn.Module):
    def __init__(self, a: TextArgs):
        super().__init__()
        self.args = a
        self.embed_tokens = nn.Embedding(a.vocab_size, a.hidden_size)
        self.layers = [DecoderLayer(a, i) for i in range(a.num_hidden_layers)]
        self.norm = RMSNorm(a.hidden_size, a.rms_norm_eps)
        self.hc_head = HyperHead(a)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        a = args.text
        self.text_args = a
        self.model = HYModel(a)
        self.lm_head = nn.Linear(a.hidden_size, a.vocab_size, bias=False)
        self.engram_layers = [i for i, layer in enumerate(self.model.layers) if layer.has_engram]
        self._skip_ids = (args.image_token_id, args.video_token_id, a.engram_pad_id)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [KVCache() for _ in self.model.layers]

    def _ngram_tokens(self, tokens: np.ndarray, cache) -> np.ndarray:
        """Build padded n-grams using only history before the current cache offset."""
        a = self.text_args
        n = a.engram_max_ngram_size
        B, T = tokens.shape
        offset = cache[0].offset if cache is not None else 0
        hist = getattr(cache[0], "hy_tokens", None) if cache is not None else None
        if hist is None or offset == 0:
            hist = np.zeros((B, 0), dtype=np.int64)
        hist = hist[:, :offset]
        full = np.concatenate([hist, tokens.astype(np.int64)], axis=1)
        if cache is not None:
            cache[0].hy_tokens = full
        base = full.shape[1] - T
        out = np.full((B, T, n), a.engram_pad_id, dtype=np.int64)
        for o in range(n):
            for t in range(T):
                p = base + t - o
                if p >= 0:
                    out[:, t, o] = full[:, p]
        return out

    def __call__(
        self, inputs: mx.array, cache=None, input_embeddings=None, return_hidden=False, **kwargs
    ):
        """Return fp32 logits and optionally normalized hidden states."""
        a = self.text_args
        B, T = inputs.shape
        offset = cache[0].offset if cache is not None else 0
        positions = mx.arange(offset, offset + T)

        engram_rows = engram_keep = None
        if self.engram_layers:
            tok = np.array(inputs.astype(mx.int64), dtype=np.int64)
            ngram = self._ngram_tokens(tok, cache)
            keep = np.ones_like(tok, dtype=bool)
            for s in self._skip_ids:
                keep &= tok != s
            engram_keep = mx.array(keep)
            engram_rows = {}
            for i in self.engram_layers:
                engram_rows[i] = mx.array(
                    self.model.layers[i].engram_layer.rows(ngram).astype(np.uint32)
                )

        x = input_embeddings if input_embeddings is not None else self.model.embed_tokens(inputs)
        h = mx.broadcast_to(x[:, :, None, :], (B, T, a.hc_mult, a.hidden_size))
        for i, layer in enumerate(self.model.layers):
            rows = engram_rows.get(i) if engram_rows is not None else None
            h = layer(h, positions, cache[i] if cache is not None else None, rows, engram_keep)
        h = self.model.norm(self.model.hc_head(h))
        logits = self._lm_head_fp32(h)
        return (logits, h) if return_hidden else logits

    def _lm_head_fp32(self, h: mx.array) -> mx.array:
        hf = h.astype(mx.float32)
        lm = self.lm_head
        if isinstance(lm, nn.QuantizedLinear):
            return mx.quantized_matmul(
                hf,
                lm.weight,
                lm.scales.astype(mx.float32),
                lm.biases.astype(mx.float32) if lm.biases is not None else None,
                transpose=True,
                group_size=lm.group_size,
                bits=lm.bits,
                mode=lm.mode,
            )
        return hf @ lm.weight.astype(mx.float32).T
