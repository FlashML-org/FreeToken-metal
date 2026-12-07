"""A tiny random Inkling 2 Mini (inkling2_loop) checkpoint and its plain reference forward.

The pinned mlx-lm predates the family, so reference_logits is the model's math written out over a
whole sequence in fp32, without caches: every layer input an attention residual over the block
states, a looped core whose later passes restart from the prelude and gate in messages from the
previous pass, attention without rope (a bias by backward distance from the query's relative
state, a sink logit per query and head, a sigmoid output gate, log scaling on the global layers),
short causal convolutions on the keys, the values and both sublayer outputs, and sigmoid-routed
softcapped SwiGLU experts whose bias only selects. random_weights names its tensors as the
release does, the experts unquantized, and save_checkpoint stores them so. An image's soft
tokens replace its rows after the embedding norm (image_rows); random_tower_weights is a tiny
vision tower under the release's names, with 4x4-pixel cells of 2x2-pixel patches.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np

from ftmetal.models.loader import config_dict, config_float, config_int

EOS_TOKEN_ID = 119
# Two blocks in the looped core, so a later pass reads two message sources as the release does.
TINY_INKLING2_TEXT_CONFIG: dict[str, object] = {
    "model_type": "inkling2_loop_text",
    "hidden_size": 128,
    "num_hidden_layers": 8,
    "vocab_size": 128,
    "unpadded_vocab_size": 120,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "swa_num_attention_heads": 4,
    "swa_num_key_value_heads": 2,
    "swa_head_dim": 64,
    "d_rel": 16,
    # Longer than the window, so the two layer kinds cut the bias at different distances.
    "rel_extent": 12,
    "sliding_window_size": 8,
    "local_layer_ids": [0, 2, 4, 6],
    # Low enough for the scaling to act within a test prompt.
    "log_scaling_n_floor": 16,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-6,
    "use_value_norm_no_gamma": True,
    # Near the typical row norms of random_weights, so some rows clip and some do not.
    "qk_l2_clip_threshold": 8.0,
    "rel_l2_clip_threshold": 4.0,
    "sconv_kernel_size": 4,
    "final_logit_softcapping": 30.0,
    "n_layers_per_attn_res_block": 2,
    "attn_res_normalize_values": True,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "n_shared_experts": 0,
    "intermediate_size": 64,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "use_gate_bias": True,
    "loop_config": {
        "core_start": 2,
        "core_end": 6,
        "num_passes": 3,
        "gate_rank": 8,
        "is_varloop": False,
    },
}
TINY_INKLING2_CONFIG: dict[str, object] = {
    "architectures": ["Inkling2LoopForConditionalGeneration"],
    "model_type": "inkling2_loop",
    "eos_token_id": EOS_TOKEN_ID,
    "text_config": TINY_INKLING2_TEXT_CONFIG,
}
# Among the stored rows past the real tokens.
IMAGE_TOKEN_ID = 124
# A position table of 4x4 for patch grids on both sides of it, two heads of 32.
TINY_INKLING2_VISION_CONFIG: dict[str, object] = {
    "model_type": "inkling2_vision",
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "mlp_ratio": 2.0,
    "native_patch_size": 2,
    "adapter_merge_size": 2,
    "temporal_patch_size": 2,
    "posemb_grid_size": 4,
    "projection_hidden_dim": 96,
    "projector_bias": False,
    "text_hidden_size": 128,
    "layer_norm_eps": 1e-5,
}
TINY_INKLING2_VL_CONFIG: dict[str, object] = {
    **TINY_INKLING2_CONFIG,
    "vision_config": TINY_INKLING2_VISION_CONFIG,
    "image_token_id": IMAGE_TOKEN_ID,
}
# The release's processor config, its cells the tiny tower's.
TINY_INKLING2_PROCESSOR_CONFIG: dict[str, object] = {
    "image_processor": {
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "image_mean": [0.5, 0.5, 0.5],
        "image_processor_type": "Inkling2ImageProcessor",
        "image_std": [0.5, 0.5, 0.5],
        "rescale_factor": 0.00392156862745098,
        "size": {"height": 4, "width": 4},
    },
    "processor_class": "Inkling2Processor",
}
LLM = "model.llm."
# NVFP4's global scale: an expert's largest weight over the largest value a block holds (the
# e2m1 element 6 times the e4m3 scale 448).
NVFP4_DENOMINATOR = 6.0 * 448.0
# The tiny model's last layers keep mxfp8 experts, as the release's last four do.
MXFP8_LAYERS = (6, 7)
TOWER = "model.visual."
# What the release stores in fp32 among its float tensors: the attention residual and message
# queries, the router bias and the expert scales' parts.
FP32_TENSORS = ("attn_res.", "cross_pass_", "mlp.gate.bias", "_amax", "_outer_scale_denominator")
ATTENTION_RESIDUAL_EPS = 1e-6
CLIP_EPS = 1e-6
ROUTE_EPS = 1e-20
NORM_NOISE = 0.1


def text_config(config: dict[str, object] | None) -> dict[str, object]:
    text = config_dict(TINY_INKLING2_CONFIG if config is None else config, "text_config")
    assert text is not None
    return text


def local_layer_ids(text: dict[str, object]) -> list[int]:
    raw = text["local_layer_ids"]
    assert isinstance(raw, list)
    return [layer_id for layer_id in raw if isinstance(layer_id, int)]


def loop_config(text: dict[str, object]) -> dict[str, object]:
    loop = config_dict(text, "loop_config")
    assert loop is not None
    return loop


def visit_layers(text: dict[str, object]) -> list[int]:
    """The decoder layer of each visit, in execution order."""
    loop = loop_config(text)
    start, end = config_int(loop, "core_start"), config_int(loop, "core_end")
    core = list(range(start, end)) * config_int(loop, "num_passes")
    return [*range(start), *core, *range(end, config_int(text, "num_hidden_layers"))]


def random_weights(seed: int, config: dict[str, object] | None = None) -> dict[str, mx.array]:
    """Random fp32 weights under the release's tensor names, every scale, norm, query and sink
    away from its initial value."""
    text = text_config(config)
    rng = np.random.default_rng(seed)
    hidden = config_int(text, "hidden_size")
    num_heads = config_int(text, "num_attention_heads")
    num_kv = config_int(text, "num_key_value_heads")
    head_dim = config_int(text, "head_dim")
    d_rel = config_int(text, "d_rel")
    taps = config_int(text, "sconv_kernel_size")
    experts = config_int(text, "n_routed_experts")
    intermediate = config_int(text, "intermediate_size")
    vocab = config_int(text, "vocab_size")
    loop = loop_config(text)
    core_start, core_end = config_int(loop, "core_start"), config_int(loop, "core_end")
    rank = config_int(loop, "gate_rank")
    local = local_layer_ids(text)
    q_dim, kv_dim = num_heads * head_dim, num_kv * head_dim

    def linear(out_size: int, in_size: int) -> np.ndarray:
        return rng.normal(0.0, 1.0 / math.sqrt(in_size), (out_size, in_size))

    def near_one(*shape: int) -> np.ndarray:
        return 1.0 + rng.normal(0.0, NORM_NOISE, shape)

    def conv(channels: int) -> np.ndarray:
        return rng.normal(0.0, 0.5, (channels, 1, taps))

    out: dict[str, np.ndarray] = {
        f"{LLM}embed.weight": rng.normal(0.0, 1.0, (vocab, hidden)),
        f"{LLM}embed_norm.weight": near_one(hidden),
        f"{LLM}norm.weight": near_one(hidden),
        f"{LLM}unembed.weight": linear(vocab, hidden),
        f"{LLM}attn_res.output_query": rng.normal(0.0, 1.0, (hidden,)),
        f"{LLM}middle_cycle_cross_pass_queries": rng.normal(
            0.0, 1.0, (2 * (core_end - core_start), hidden)
        ),
        f"{LLM}middle_cycle_cross_pass_kv_queries": rng.normal(
            0.0, 1.0, (2 * (core_end - core_start), hidden)
        ),
    }
    for layer_id in range(config_int(text, "num_hidden_layers")):
        is_sliding = layer_id in local
        p = f"{LLM}layers.{layer_id}."
        extent = config_int(text, "sliding_window_size" if is_sliding else "rel_extent")
        if layer_id > 0:
            query_shape = (hidden,) if is_sliding else (3, hidden)
            out[f"{LLM}attn_res.attn_queries.{layer_id - 1}"] = rng.normal(0.0, 1.0, query_shape)
        out[f"{LLM}attn_res.mlp_queries.{layer_id}"] = rng.normal(0.0, 1.0, (hidden,))
        out[f"{p}attn.wq_du.weight"] = linear(q_dim, hidden)
        out[f"{p}attn.wk_dv.weight"] = linear(kv_dim, hidden)
        out[f"{p}attn.wv_dv.weight"] = linear(kv_dim, hidden)
        out[f"{p}attn.wr_du.weight"] = linear(num_heads * d_rel, hidden)
        out[f"{p}attn.wo_ud.weight"] = linear(hidden, q_dim)
        out[f"{p}attn.gate_attn.weight"] = linear(q_dim, hidden)
        out[f"{p}attn.attn_sink_proj.weight"] = linear(num_heads, hidden)
        out[f"{p}attn.q_l2_clip.scale"] = near_one(num_heads, head_dim)
        out[f"{p}attn.rel_l2_clip.scale"] = near_one(num_heads, d_rel)
        out[f"{p}attn.rel_logits_proj.proj"] = rng.normal(0.0, 0.5, (d_rel, extent))
        if is_sliding:
            out[f"{p}attn.k_sconv.weight"] = conv(kv_dim)
            out[f"{p}attn.v_sconv.weight"] = conv(kv_dim)
            out[f"{p}attn_norm.weight"] = near_one(hidden)
        else:
            for part in "kv":
                out[f"{p}attn.{part}_sconv.static_w"] = rng.normal(0.0, 0.5, (taps, kv_dim))
                out[f"{p}attn.{part}_sconv.weight_proj"] = linear(num_kv * taps, hidden)
            for part in "qkv":
                out[f"{p}{part}_input_norm.weight"] = near_one(hidden)
        out[f"{p}attn_sconv.weight"] = conv(hidden)
        out[f"{p}mlp_sconv.weight"] = conv(hidden)
        out[f"{p}mlp_norm.weight"] = near_one(hidden)
        out[f"{p}mlp.gate.weight"] = linear(experts, hidden)
        out[f"{p}mlp.gate.bias"] = rng.normal(0.0, 0.1, (experts,))
        # Rows 2i and 2i + 1 are expert row i of the gate and of the up projection.
        out[f"{p}mlp.experts.w13_weight"] = rng.normal(
            0.0, 1.0 / math.sqrt(hidden), (experts, 2 * intermediate, hidden)
        )
        out[f"{p}mlp.experts.w2_weight"] = rng.normal(
            0.0, 1.0 / math.sqrt(intermediate), (experts, hidden, intermediate)
        )
        if core_start <= layer_id < core_end:
            for name in ("attn", "k", "v", "mlp"):
                out[f"{p}controllers.{name}.down_weight"] = linear(rank, 2 * hidden)
                out[f"{p}controllers.{name}.forget_weight"] = linear(hidden, rank)
                out[f"{p}controllers.{name}.gain_weight"] = linear(hidden, rank)
    return {name: mx.array(value.astype(np.float32)) for name, value in out.items()}


def random_tower_weights(
    seed: int, vision_config: dict[str, object] | None = None
) -> dict[str, mx.array]:
    """Random fp32 weights of a vision tower under the release's tensor names, every norm,
    bias and layer scale away from its initial value."""
    vision = TINY_INKLING2_VISION_CONFIG if vision_config is None else vision_config
    rng = np.random.default_rng(seed)
    hidden = config_int(vision, "hidden_size")
    intermediate = int(hidden * config_float(vision, "mlp_ratio"))
    patch_dim = 3 * config_int(vision, "native_patch_size") ** 2
    merged = config_int(vision, "adapter_merge_size") ** 2 * hidden
    projection = config_int(vision, "projection_hidden_dim")
    backbone = f"{TOWER}backbone."

    def linear(out_size: int, in_size: int) -> np.ndarray:
        return rng.normal(0.0, 1.0 / math.sqrt(in_size), (out_size, in_size))

    def norm(name: str) -> dict[str, np.ndarray]:
        return {
            f"{name}.weight": 1.0 + rng.normal(0.0, NORM_NOISE, hidden),
            f"{name}.bias": rng.normal(0.0, NORM_NOISE, hidden),
        }

    def biased(name: str, out_size: int, in_size: int) -> dict[str, np.ndarray]:
        return {
            f"{name}.weight": linear(out_size, in_size),
            f"{name}.bias": rng.normal(0.0, NORM_NOISE, out_size),
        }

    out: dict[str, np.ndarray] = {
        f"{backbone}embeddings.patch_embedding.weight": linear(hidden, patch_dim),
        f"{backbone}embeddings.position_embedding": rng.normal(
            0.0, 1.0, (config_int(vision, "posemb_grid_size") ** 2, hidden)
        ),
        f"{backbone}embeddings.class_embedding": rng.normal(0.0, 1.0, hidden),
        f"{backbone}embeddings.cls_position_embedding": rng.normal(0.0, 1.0, hidden),
        **norm(f"{backbone}ln_pre"),
        f"{TOWER}proj_in.weight": linear(projection, merged),
        f"{TOWER}proj_out.weight": linear(config_int(vision, "text_hidden_size"), projection),
    }
    for layer_id in range(config_int(vision, "num_hidden_layers")):
        p = f"{backbone}layers.{layer_id}."
        out |= norm(f"{p}ln_1") | norm(f"{p}ln_2")
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            out |= biased(f"{p}self_attn.{name}", hidden, hidden)
        out |= biased(f"{p}mlp.c_fc", intermediate, hidden)
        out |= biased(f"{p}mlp.c_proj", hidden, intermediate)
        out[f"{p}ls_1.gamma"] = rng.normal(0.5, NORM_NOISE, hidden)
        out[f"{p}ls_2.gamma"] = rng.normal(0.5, NORM_NOISE, hidden)
    return {name: mx.array(value.astype(np.float32)) for name, value in out.items()}


def rms_norm(x: mx.array, eps: float, weight: mx.array | None = None) -> mx.array:
    normed = x * mx.rsqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + eps)
    return normed if weight is None else normed * weight


def l2_clip(x: mx.array, threshold: float) -> mx.array:
    norm = mx.sqrt(mx.sum(mx.square(x), axis=-1, keepdims=True))
    return x * mx.minimum(threshold / (norm + CLIP_EPS), 1.0)


def attention_residual(states: list[mx.array], query: mx.array) -> mx.array:
    """states, each [length, hidden], mixed per query row: [length, queries, hidden]. A softmax
    over the RMS-normalized states, scored against the query, weights those normalized states."""
    keys = rms_norm(mx.stack(states, axis=-2), ATTENTION_RESIDUAL_EPS)
    hidden = keys.shape[-1]
    scores = (keys @ query.reshape(-1, hidden).T) * hidden**-0.5
    return mx.softmax(scores, axis=-2).swapaxes(-1, -2) @ keys


def lagged(x: mx.array, taps: int) -> list[mx.array]:
    """x [length, channels] delayed by 0 to taps - 1 rows, zeros before the sequence."""
    length = x.shape[0]
    padded = mx.concatenate([mx.zeros((taps - 1, x.shape[1])), x])
    return [padded[taps - 1 - lag : taps - 1 - lag + length] for lag in range(taps)]


def short_conv(x: mx.array, weight: mx.array) -> mx.array:
    """weight [channels, 1, taps], its last tap on the current row."""
    taps = weight.shape[-1]
    conv = sum(row * weight[:, 0, taps - 1 - lag] for lag, row in enumerate(lagged(x, taps)))
    return (conv + x) / math.sqrt(taps + 1)


def dynamic_conv(
    x: mx.array, taps_input: mx.array, static: mx.array, weight_proj: mx.array, num_kv: int
) -> mx.array:
    """static [taps, channels] by backward lag, plus taps per token and head projected from
    taps_input."""
    taps = static.shape[0]
    length, channels = x.shape
    dynamic = (taps_input @ weight_proj.T).reshape(length, num_kv, 1, taps)
    weights = (static.T.reshape(num_kv, -1, taps) + dynamic).reshape(length, channels, taps)
    conv = sum(row * weights[..., lag] for lag, row in enumerate(lagged(x, taps)))
    return (conv + x) / math.sqrt(2 * taps + 1)


def reference_logits(
    weights: dict[str, mx.array],
    tokens: list[int],
    config: dict[str, object] | None = None,
    image_rows: tuple[list[int], mx.array] | None = None,
) -> mx.array:
    """Logits [len(tokens), unpadded vocab] of one sequence; image_rows are the positions an
    image's soft tokens take and those tokens, whose ids are then not read."""
    text = text_config(config)
    hidden = config_int(text, "hidden_size")
    num_heads = config_int(text, "num_attention_heads")
    num_kv = config_int(text, "num_key_value_heads")
    head_dim = config_int(text, "head_dim")
    d_rel = config_int(text, "d_rel")
    window = config_int(text, "sliding_window_size")
    eps = config_float(text, "rms_norm_eps")
    qk_clip = config_float(text, "qk_l2_clip_threshold")
    rel_clip = config_float(text, "rel_l2_clip_threshold")
    gate_cap = config_float(text, "mlp_gate_softcap")
    up_cap = config_float(text, "mlp_up_softcap")
    top_k = config_int(text, "num_experts_per_tok")
    block_size = config_int(text, "n_layers_per_attn_res_block")
    softcap = config_float(text, "final_logit_softcapping")
    loop = loop_config(text)
    core_start, core_end = config_int(loop, "core_start"), config_int(loop, "core_end")
    local = local_layer_ids(text)
    length = len(tokens)
    positions = mx.arange(length)
    distance = positions[:, None] - positions[None, :]

    def w(name: str) -> mx.array:
        return weights[LLM + name].astype(mx.float32)

    def attention(layer_id: int, xq: mx.array, xk: mx.array, xv: mx.array) -> mx.array:
        p = f"layers.{layer_id}.attn."
        is_sliding = layer_id in local
        k = xk @ w(f"{p}wk_dv.weight").T
        v = xv @ w(f"{p}wv_dv.weight").T
        if is_sliding:
            k = short_conv(k, w(f"{p}k_sconv.weight"))
            v = short_conv(v, w(f"{p}v_sconv.weight"))
        else:
            k = dynamic_conv(k, xk, w(f"{p}k_sconv.static_w"), w(f"{p}k_sconv.weight_proj"), num_kv)
            v = dynamic_conv(v, xv, w(f"{p}v_sconv.static_w"), w(f"{p}v_sconv.weight_proj"), num_kv)
        q = (xq @ w(f"{p}wq_du.weight").T).reshape(length, num_heads, head_dim)
        rel = (xq @ w(f"{p}wr_du.weight").T).reshape(length, num_heads, d_rel)
        q = l2_clip(q * w(f"{p}q_l2_clip.scale"), qk_clip)
        k = l2_clip(k.reshape(length, num_kv, head_dim), qk_clip)
        v = rms_norm(v.reshape(length, num_kv, head_dim), eps)
        rel = l2_clip(rel * w(f"{p}rel_l2_clip.scale"), rel_clip)
        if not is_sliding:
            floor = config_int(text, "log_scaling_n_floor")
            alpha = config_float(text, "log_scaling_alpha")
            tau = 1.0 + alpha * mx.log(mx.maximum((positions + 1) / floor, 1.0))
            q = q * tau[:, None, None]
            rel = rel * tau[:, None, None]
        rel_proj = w(f"{p}rel_logits_proj.proj")
        extent = rel_proj.shape[1]
        by_distance = (rel @ rel_proj).transpose(1, 0, 2)
        index = mx.broadcast_to(mx.clip(distance, 0, extent - 1)[None], (num_heads, length, length))
        bias = mx.where(distance >= extent, 0.0, mx.take_along_axis(by_distance, index, axis=-1))
        is_hidden = (distance < 0) | (distance >= window) if is_sliding else distance < 0
        group = num_heads // num_kv
        keys = mx.repeat(k.transpose(1, 0, 2), group, axis=0)
        values = mx.repeat(v.transpose(1, 0, 2), group, axis=0)
        scores = (q.transpose(1, 0, 2) @ keys.swapaxes(-1, -2)) * head_dim**-0.5 + bias
        scores = mx.where(is_hidden, -mx.inf, scores)
        # The sink is one more logit per query and head, with no value behind it.
        sinks = (xq @ w(f"{p}attn_sink_proj.weight").T).T[..., None]
        probabilities = mx.softmax(mx.concatenate([scores, sinks], axis=-1), axis=-1)
        out = (probabilities[..., :length] @ values).transpose(1, 0, 2).reshape(length, -1)
        out = out * mx.sigmoid(xq @ w(f"{p}gate_attn.weight").T)
        return out @ w(f"{p}wo_ud.weight").T

    def moe(layer_id: int, x: mx.array) -> mx.array:
        p = f"layers.{layer_id}.mlp."
        scores = mx.sigmoid(x @ w(f"{p}gate.weight").T)
        chosen = mx.argsort(-(scores + w(f"{p}gate.bias")), axis=-1)[:, :top_k]
        routed = mx.take_along_axis(scores, chosen, axis=-1)
        routed = routed / (routed.sum(axis=-1, keepdims=True) + ROUTE_EPS)
        routed = routed * config_float(text, "route_scale")
        gate_up = w(f"{p}experts.w13_weight")
        gate = mx.einsum("th,eih->tei", x, gate_up[:, 0::2])
        up = mx.einsum("th,eih->tei", x, gate_up[:, 1::2])
        act = gate_cap * mx.tanh(gate / gate_cap) * mx.sigmoid(gate) * up_cap * mx.tanh(up / up_cap)
        expert_out = mx.einsum("tei,ehi->teh", act, w(f"{p}experts.w2_weight"))
        chosen_out = mx.take_along_axis(expert_out, chosen[..., None], axis=1)
        return (chosen_out * routed[..., None]).sum(axis=1)

    def controller(layer_id: int, name: str, x: mx.array, message: mx.array) -> mx.array:
        p = f"layers.{layer_id}.controllers.{name}."
        pair = mx.concatenate([rms_norm(x, eps), rms_norm(message, eps)], axis=-1)
        low = pair @ w(f"{p}down_weight").T
        forget = mx.tanh(low @ w(f"{p}forget_weight").T)
        gain = mx.tanh(low @ w(f"{p}gain_weight").T)
        return (1.0 - forget) * x + gain * message

    def layer(
        layer_id: int, x: mx.array, blocks: list[mx.array], messages: mx.array | None
    ) -> mx.array:
        p = f"layers.{layer_id}."
        is_sliding = layer_id in local
        is_boundary = layer_id % block_size == 0
        if layer_id == 0:
            mixed = x[:, None]
        else:
            mixed = attention_residual([*blocks, x], w(f"attn_res.attn_queries.{layer_id - 1}"))
        parts = [mixed[:, min(i, mixed.shape[1] - 1)] for i in range(3)]
        if messages is not None:
            parts = [
                controller(layer_id, name, part, messages[:, i])
                for i, (name, part) in enumerate(zip(("attn", "k", "v"), parts, strict=True))
            ]
        norm_names = ("attn_norm",) * 3 if is_sliding else tuple(f"{c}_input_norm" for c in "qkv")
        xq, xk, xv = (
            rms_norm(part, eps, w(f"{p}{name}.weight"))
            for part, name in zip(parts, norm_names, strict=True)
        )
        residual = short_conv(attention(layer_id, xq, xk, xv), w(f"{p}attn_sconv.weight"))
        if is_boundary:
            # A layer that opens a block moves its input into the block states.
            blocks.append(x)
        else:
            residual = residual + x
        hidden_in = attention_residual([*blocks, residual], w(f"attn_res.mlp_queries.{layer_id}"))
        hidden_in = hidden_in[:, 0]
        if messages is not None:
            hidden_in = controller(layer_id, "mlp", hidden_in, messages[:, 3])
        expert_out = moe(layer_id, rms_norm(hidden_in, eps, w(f"{p}mlp_norm.weight")))
        return short_conv(expert_out, w(f"{p}mlp_sconv.weight")) + residual

    # Per loop layer, the message queries of its query, key, value and MLP inputs.
    query_mlp = w("middle_cycle_cross_pass_queries").reshape(-1, 2, hidden)
    key_value = w("middle_cycle_cross_pass_kv_queries").reshape(-1, 2, hidden)
    message_queries = mx.concatenate([query_mlp[:, :1], key_value, query_mlp[:, 1:]], axis=1)

    vocab = w("embed.weight").shape[0]
    x = rms_norm(
        w("embed.weight")[mx.minimum(mx.array(tokens), vocab - 1)], eps, w("embed_norm.weight")
    )
    if image_rows is not None:
        x[mx.array(image_rows[0])] = image_rows[1].astype(mx.float32)
    blocks: list[mx.array] = []
    prelude, prelude_blocks = x, blocks
    bank: mx.array | None = None
    for visit, layer_id in enumerate(visit_layers(text)):
        if layer_id == core_start:
            if visit == core_start:
                prelude, prelude_blocks = x, list(blocks)
            else:
                # The first block the core appends is the prelude's output; a later pass reads
                # the blocks the previous pass closed after it, and that pass's output.
                sources = mx.stack([*blocks[len(prelude_blocks) + 1 :], x], axis=-2)
                bank = rms_norm(sources, ATTENTION_RESIDUAL_EPS)
                x, blocks = prelude, list(prelude_blocks)
        messages = None
        if bank is not None and layer_id < core_end:
            scores = (message_queries[layer_id - core_start] @ bank.swapaxes(-1, -2)) * (
                hidden**-0.5
            )
            messages = mx.softmax(scores, axis=-1) @ bank
        x = layer(layer_id, x, blocks, messages)
    final = attention_residual([*blocks, x], w("attn_res.output_query"))[:, 0]
    logits = rms_norm(final, eps, w("norm.weight")) @ w("unembed.weight").T
    logits = mx.tanh(logits / softcap) * softcap
    return logits[:, : config_int(text, "unpadded_vocab_size")]


def reference_greedy(
    weights: dict[str, mx.array],
    prompt: list[int],
    steps: int,
    config: dict[str, object] | None = None,
    image_rows: tuple[list[int], mx.array] | None = None,
) -> tuple[mx.array, list[int]]:
    """(the prompt's logits, steps greedy tokens), each step a whole-sequence forward."""
    tokens = list(prompt)
    prompt_logits = reference_logits(weights, tokens, config, image_rows)
    generated = [int(mx.argmax(prompt_logits[-1]))]
    for _ in range(steps - 1):
        tokens.append(generated[-1])
        logits = reference_logits(weights, tokens, config, image_rows)
        generated.append(int(mx.argmax(logits[-1])))
    return prompt_logits, generated


def float_block_experts(
    weights: dict[str, mx.array],
) -> tuple[dict[str, mx.array], dict[str, mx.array]]:
    """The weights with their experts in the release's float blocks, and the same weights with
    those experts dequantized: (what the checkpoint stores, what the reference runs)."""
    stored, dequantized = dict(weights), dict(weights)
    num_layers = TINY_INKLING2_TEXT_CONFIG["num_hidden_layers"]
    assert isinstance(num_layers, int)
    for layer_id in range(num_layers):
        for projection in ("w13", "w2"):
            key = f"{LLM}layers.{layer_id}.mlp.experts.{projection}_weight"
            weight = weights[key]
            if layer_id in MXFP8_LAYERS:
                words, scales = mx.quantize(weight, mode="mxfp8")[:2]
                plain = mx.dequantize(words, scales, mode="mxfp8", dtype=mx.float32)
            else:
                amax = mx.abs(weight).max(axis=(1, 2))
                global_scale = (amax / NVFP4_DENOMINATOR)[:, None, None]
                words, scales = mx.quantize(weight / global_scale, mode="nvfp4")[:2]
                plain = mx.dequantize(words, scales, mode="nvfp4", dtype=mx.float32)
                plain = plain * global_scale
                stored[f"{key}_amax"] = amax
                stored[f"{key}_outer_scale_denominator"] = mx.array([NVFP4_DENOMINATOR])
            stored[key] = words.view(mx.uint8)
            stored[f"{key}_scale"] = scales
            dequantized[key] = plain
    return stored, dequantized


def bf16_tensors(weights: dict[str, mx.array]) -> dict[str, mx.array]:
    """The weights with every float32 tensor in bf16 but for FP32_TENSORS, as the release
    stores them."""
    stored = dict(weights)
    for key, tensor in weights.items():
        if tensor.dtype == mx.float32 and not any(name in key for name in FP32_TENSORS):
            stored[key] = tensor.astype(mx.bfloat16)
    return stored


def release_dtypes(weights: dict[str, mx.array]) -> dict[str, mx.array]:
    """The weights as the release stores them: the experts in float blocks, every other float
    tensor in bf16 but for FP32_TENSORS."""
    return bf16_tensors(float_block_experts(weights)[0])


def save_checkpoint(
    weights: dict[str, mx.array], path: Path, config: dict[str, object] | None = None
) -> None:
    """The release's layout: its own tensor names in one safetensors file beside config.json,
    and the image processor's config when the model has a tower."""
    config = TINY_INKLING2_CONFIG if config is None else config
    mx.save_safetensors(str(path / "model.safetensors"), weights, metadata={"format": "pt"})
    (path / "config.json").write_text(json.dumps(config))
    if "vision_config" in config:
        (path / "processor_config.json").write_text(json.dumps(TINY_INKLING2_PROCESSOR_CONFIG))
