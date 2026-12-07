"""Inkling 2 Mini (inkling2_loop) hyperparameters from a checkpoint's config.json.

A decoder whose middle layers [loop_start, loop_end) run num_passes times with shared
weights. Every visit of a layer keeps its own K/V and its own short-convolution state, so
the engine sees num_visits attention layers over num_layers decoder layers: a KV layer id is
a visit index, in execution order. The attention has no rotary embedding: position enters
through a relative bias over the last rel_extent distances, short causal convolutions on K
and V, and a sink logit per token and head.

Port of FreeToken models/inkling2/config.py. Divergences: reads the checkpoint dictionary;
the model keeps the text section (ModelConfig.text_config) and parses its Inkling2Args from
it, where FreeToken hangs them on the config; the convolution inputs are one state part per
convolution; the vision section stays the checkpoint's, which the tower parses, with the MLP
width its ratio implies written into it for the encoder's memory reserve. As in FreeToken,
moe_layer_order names the layer of each visit for the offload cache.
"""

from __future__ import annotations

from dataclasses import dataclass

from ftmetal.layers.quantization.config import QuantConfig
from ftmetal.models.config import (
    FullAttentionGroupConfig,
    ModelConfig,
    RotaryConfig,
    SWAAttentionGroupConfig,
    WindowStateSpec,
)
from ftmetal.models.inkling2.vision import intermediate_size
from ftmetal.models.loader import (
    config_bool,
    config_dict,
    config_float,
    config_int,
    config_optional_int,
    config_str,
    config_str_list,
)

CONV_STATE = "inkling2_conv"
# The parts of a visit's convolution state: the inputs of its key, value, attention-output and
# MoE-output convolutions.
CONV_PARTS = ("k", "v", "attn", "mlp")
DEFAULT_QK_CLIP = 22.627416997969522
# A prefill step's peak above the pools, an upper line through Inkling 2 Mini's measured 439, 820,
# 1014 and 1214 MiB at chunks of 256, 512, 1024 and 2048 tokens (M4 Pro, 2026-12-05).
PREFILL_ACTIVATION_FIXED_BYTES = 768 << 20
PREFILL_ACTIVATION_BYTES_PER_TOKEN = 256 << 10


@dataclass(frozen=True, kw_only=True)
class Inkling2Args:
    hidden_size: int
    num_layers: int
    # Decoder layers summed into one attention-residual block.
    block_size: int
    loop_start: int
    loop_end: int
    num_passes: int
    gate_rank: int
    swa_layers: frozenset[int]
    num_heads: int
    num_kv_heads: int
    head_dim: int
    sliding_window: int
    d_rel: int
    # Backward distances the global layers' bias covers (a window layer's: its window).
    rel_extent: int
    log_scaling_n_floor: int
    log_scaling_alpha: float
    qk_clip: float
    rel_clip: float
    conv_kernel: int
    rms_norm_eps: float
    num_experts: int
    top_k: int
    moe_intermediate_size: int
    route_scale: float
    gate_softcap: float
    up_softcap: float
    final_logit_softcap: float
    # Rows of the stored embedding and unembedding tables.
    vocab_size: int
    # The real tokens: the logits stop here.
    unpadded_vocab_size: int

    @property
    def num_loop_layers(self) -> int:
        return self.loop_end - self.loop_start

    @property
    def num_visits(self) -> int:
        return self.num_layers + (self.num_passes - 1) * self.num_loop_layers

    def visit_layers(self) -> list[int]:
        """The decoder layer of each visit, in execution order."""
        loop = list(range(self.loop_start, self.loop_end))
        return [
            *range(self.loop_start),
            *(loop * self.num_passes),
            *range(self.loop_end, self.num_layers),
        ]

    def is_swa(self, layer_id: int) -> bool:
        return layer_id in self.swa_layers

    def is_loop(self, layer_id: int) -> bool:
        return self.loop_start <= layer_id < self.loop_end

    def is_block_boundary(self, layer_id: int) -> bool:
        return layer_id % self.block_size == 0

    def conv_parts(self) -> tuple[tuple[str, int], ...]:
        """(name, channels) of each of a visit's four short convolutions."""
        kv = self.num_kv_heads * self.head_dim
        return tuple(zip(CONV_PARTS, (kv, kv, self.hidden_size, self.hidden_size)))


def local_layer_ids(text: dict[str, object], num_layers: int) -> list[int]:
    local = text.get("local_layer_ids")
    if local is None:
        types = config_str_list(text, "layer_types")
        if types is None:
            return [i for i in range(num_layers) if (i + 1) % 6 != 0]
        else:
            return [i for i, layer_type in enumerate(types) if layer_type == "hybrid_sliding"]
    elif isinstance(local, list) and all(isinstance(layer_id, int) for layer_id in local):
        return list(local)
    else:
        raise ValueError(f"config 'local_layer_ids' must be a list of layer indices, got {local!r}")


def parse_args(text: dict[str, object]) -> Inkling2Args:
    """The text section's hyperparameters; raises on the variants this does not serve."""
    loop = config_dict(text, "loop_config") or {}
    if config_bool(loop, "is_varloop", False):
        raise ValueError("the variable-loop inkling2 checkpoint is not served")
    num_layers = config_int(text, "num_hidden_layers")
    num_heads = config_int(text, "num_attention_heads")
    num_kv_heads = config_int(text, "num_key_value_heads")
    head_dim = config_int(text, "head_dim")
    vocab_size = config_int(text, "vocab_size")
    args = Inkling2Args(
        hidden_size=config_int(text, "hidden_size"),
        num_layers=num_layers,
        block_size=config_int(text, "n_layers_per_attn_res_block", 6),
        loop_start=config_int(loop, "core_start", config_int(text, "loop_layer_index_start", 6)),
        loop_end=config_int(loop, "core_end", config_int(text, "loop_layer_index_end", 18)),
        num_passes=config_int(loop, "num_passes", config_int(text, "loop_num_passes", 3)),
        gate_rank=config_int(loop, "gate_rank", config_int(text, "loop_gate_rank", 64)),
        swa_layers=frozenset(local_layer_ids(text, num_layers)),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sliding_window=config_int(text, "sliding_window_size", 1024),
        d_rel=config_int(text, "d_rel", 16),
        rel_extent=config_int(text, "rel_extent", 1024),
        log_scaling_n_floor=config_int(text, "log_scaling_n_floor", 8192),
        log_scaling_alpha=config_float(text, "log_scaling_alpha", 0.1),
        qk_clip=config_float(text, "qk_l2_clip_threshold", DEFAULT_QK_CLIP),
        rel_clip=config_float(text, "rel_l2_clip_threshold", 8.0),
        conv_kernel=config_int(text, "sconv_kernel_size", 4),
        rms_norm_eps=config_float(text, "rms_norm_eps", 1e-6),
        num_experts=config_int(text, "n_routed_experts", 128),
        top_k=config_int(text, "num_experts_per_tok"),
        moe_intermediate_size=config_int(text, "intermediate_size"),
        route_scale=config_float(text, "route_scale", 8.0),
        gate_softcap=config_float(text, "mlp_gate_softcap", 4.0),
        up_softcap=config_float(text, "mlp_up_softcap", 25.0),
        final_logit_softcap=config_float(text, "final_logit_softcapping", 30.0),
        vocab_size=vocab_size,
        unpadded_vocab_size=config_int(text, "unpadded_vocab_size", vocab_size),
    )
    if config_int(text, "n_shared_experts", 0) != 0:
        raise ValueError("inkling2 shared experts are not served")
    if config_bool(text, "q_bias", False) or config_bool(text, "o_bias", False):
        raise ValueError("inkling2 attention biases are not served")
    if not config_bool(text, "use_gate_bias", True):
        raise ValueError("an inkling2 router without a selection bias is not served")
    if not config_bool(text, "attn_res_normalize_values", True):
        raise ValueError("inkling2 attention residuals over unnormalized states are not served")
    if not config_bool(text, "use_value_norm_no_gamma", True):
        raise ValueError("inkling2 values without their RMS norm are not served")
    swa_geometry = (
        config_optional_int(text, "swa_num_attention_heads") or num_heads,
        config_optional_int(text, "swa_num_key_value_heads") or num_kv_heads,
        config_optional_int(text, "swa_head_dim") or head_dim,
    )
    if swa_geometry != (num_heads, num_kv_heads, head_dim):
        raise ValueError("inkling2 window and global layers of different head geometry")
    if not args.is_swa(0):
        raise ValueError("an inkling2 global layer 0 is not served")
    block = args.block_size
    if args.loop_start <= 0 or args.loop_start % block != 0 or args.loop_end % block != 0:
        raise ValueError(
            f"the loop [{args.loop_start}, {args.loop_end}) must start after layer 0, on "
            f"attention-residual block boundaries"
        )
    return args


def parse_config(config: dict[str, object], quant: QuantConfig | None = None) -> ModelConfig:
    text = config_dict(config, "text_config") or config
    args = parse_args(text)
    visit_layers = args.visit_layers()
    swa_ids = tuple(v for v, layer_id in enumerate(visit_layers) if args.is_swa(layer_id))
    full_ids = tuple(v for v, layer_id in enumerate(visit_layers) if not args.is_swa(layer_id))
    max_position = config_optional_int(text, "model_max_length") or config_int(
        text, "max_position_embeddings", 1 << 20
    )
    # No rotary embedding anywhere: the table size only bounds the served sequence length.
    rotary = RotaryConfig(
        head_dim=args.head_dim, rotary_dim=args.head_dim, max_position=max_position, base=0.0
    )
    architectures = config_str_list(config, "architectures") or [
        "Inkling2LoopForConditionalGeneration"
    ]
    vision = config_dict(config, "vision_config")
    if vision is not None:
        vision = {**vision, "intermediate_size": intermediate_size(vision)}
    return ModelConfig(
        num_layers=args.num_layers,
        num_qo_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        hidden_size=args.hidden_size,
        # The logits' width; the embedding table keeps the stored (padded) rows.
        vocab_size=args.unpadded_vocab_size,
        intermediate_size=args.moe_intermediate_size,
        rms_norm_eps=args.rms_norm_eps,
        rotary_config=rotary,
        hidden_act="softcap_silu",
        tie_word_embeddings=False,
        num_experts=args.num_experts,
        num_experts_per_tok=args.top_k,
        moe_intermediate_size=args.moe_intermediate_size,
        norm_topk_prob=True,
        model_type=config_str(config, "model_type", "inkling2_loop"),
        architectures=tuple(architectures),
        attention_groups=(
            FullAttentionGroupConfig(
                name="full",
                layer_ids=full_ids,
                num_kv_heads=args.num_kv_heads,
                head_dim=args.head_dim,
                rotary_config=rotary,
            ),
            SWAAttentionGroupConfig(
                name="swa",
                layer_ids=swa_ids,
                num_kv_heads=args.num_kv_heads,
                head_dim=args.head_dim,
                rotary_config=rotary,
                sliding_window=args.sliding_window,
            ),
        ),
        quant=quant,
        moe_enabled=True,
        is_sigmoid_router=True,
        final_logit_softcapping=args.final_logit_softcap,
        prefill_activation_bytes=(
            PREFILL_ACTIVATION_FIXED_BYTES,
            PREFILL_ACTIVATION_BYTES_PER_TOKEN,
        ),
        window_states=(
            WindowStateSpec(
                name=CONV_STATE,
                parts=args.conv_parts(),
                layer_ids=tuple(range(args.num_visits)),
                window=args.conv_kernel - 1,
            ),
        ),
        moe_layer_order=tuple(visit_layers),
        text_config=text,
        vision_config=vision,
        image_token_id=config_optional_int(config, "image_token_id"),
    )


__all__ = [
    "CONV_PARTS",
    "CONV_STATE",
    "Inkling2Args",
    "local_layer_ids",
    "parse_args",
    "parse_config",
]
