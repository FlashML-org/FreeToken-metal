"""Disk-backed text inference for Hy4 Flash."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from ftmetal.attention.base import AttnType
from ftmetal.attention.full.common import FullAttnMetadata
from ftmetal.context import get_global_ctx
from ftmetal.core import Batch
from ftmetal.layers.moe import OffloadMoELayer
from ftmetal.layers.quantization.config import AffineScheme
from ftmetal.layers.quantization.moe import ExpertSchemes
from ftmetal.models.blocks import BaseLLMModel
from ftmetal.models.config import FullAttentionGroupConfig, ModelConfig, RotaryConfig
from ftmetal.models.hy_v4_flash.model import ClampedSwiGLU, Model, ModelArgs
from ftmetal.models.loader import WeightRules


class PagedExperts(OffloadMoELayer):
    """Use native expert slots with the decoder's clamped activation."""

    def __init__(self, layer, a):
        scheme = AffineScheme(4, 64)
        super().__init__(
            layer,
            a.n_routed_experts,
            a.num_experts_per_tok,
            a.routed_expert_hidden_size,
            a.moe_intermediate_size,
            schemes=ExpertSchemes(scheme, scheme, scheme, is_gate_up_apart=True),
        )
        self.activation = ClampedSwiGLU(a.swiglu_limit)

    def __call__(self, x, indices):
        cache = get_global_ctx().moe_offload_cache
        assert cache is not None
        ids = indices.reshape(-1, indices.shape[-1]).astype(mx.int32)
        idx = cache.lookup_slots(self.moe_layer_id, ids, x).reshape(indices.shape)
        bank = cache.layer_banks(self.moe_layer_id)

        def project(name, h):
            prefix = "down_proj" if name == "down" else f"gate_up_proj.{name}_proj"
            w, s, b = [bank[f"{prefix}.{k}"] for k in ("weight", "scales", "biases")]
            return mx.gather_qmm(h, w, s, b, rhs_indices=idx, transpose=True, group_size=64, bits=4)

        h = mx.expand_dims(x, (-2, -3))
        return project("down", self.activation(project("up", h), project("gate", h))).squeeze(-2)


class PagedEmbedding(nn.Module):
    """Read only requested 96-dimensional Engram rows, never materialize a full table."""

    def __init__(self, file, start, tensors, prefix, rows):
        super().__init__()
        self.file = file
        self.base = {}
        self.rows = rows
        for role, dtype, cols, width in (
            ("weight", "U32", 12, 48),
            ("scales", "BF16", 3, 6),
            ("biases", "BF16", 3, 6),
        ):
            entry = tensors[prefix + role]
            lo, hi = entry["data_offsets"]
            if (
                entry["dtype"] != dtype
                or entry["shape"] != [rows, cols]
                or lo < 0
                or hi - lo != width * rows
                or start + hi > os.fstat(file.fileno()).st_size
            ):
                raise ValueError(f"Invalid Engram tensor {prefix}{role}")
            self.base[role] = start + lo

    def __call__(self, rows):
        ids = np.asarray(rows).flatten().tolist()
        if min(ids) < 0 or max(ids) >= self.rows:
            raise IndexError("invalid Engram row")

        def read(k, width):
            data = b"".join(
                os.pread(self.file.fileno(), width, self.base[k] + i * width) for i in ids
            )
            if k == "weight":
                return mx.array(np.frombuffer(data, np.uint32).reshape(-1, 12))
            return mx.array(np.frombuffer(data, np.uint16).reshape(-1, 3)).view(mx.bfloat16)

        return mx.dequantize(
            read("weight", 48), read("scales", 6), read("biases", 6), group_size=32, bits=4
        ).reshape(*rows.shape, 96)


@dataclass(frozen=True, kw_only=True)
class Hy4Config(ModelConfig):
    args: ModelArgs
    supports_command_graph: ClassVar[bool] = False
    supports_prefill_overlap: ClassVar[bool] = False


def mlx_layout(state):
    for name, tensor in state.items():
        if ".switch_mlp." in name and name.endswith(".weight") and tensor.ndim != 3:
            raise ValueError(f"{name}: expected stacked expert weights")
    return {
        k: v
        for k, v in state.items()
        if not k.startswith(("vit.", "model.dfly_layers."))
        and ".multi_head_embedding.embedding." not in k
    }, {}


def parse_config(config, quant) -> ModelConfig:
    args = ModelArgs.from_dict(config)
    a = args.text
    if not 0 < a.num_experts_per_tok <= a.n_routed_experts:
        raise ValueError("Invalid Hy4 routing configuration")
    if (
        min(a.routed_expert_hidden_size, a.moe_intermediate_size) <= 0
        or a.routed_expert_hidden_size % 64
        or a.moe_intermediate_size % 64
    ):
        raise ValueError("Invalid Hy4 expert widths")
    if quant is not None:
        for i in range(config["text_config"]["first_k_dense_replace"], a.num_hidden_layers):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                name = f"model.layers.{i}.mlp.switch_mlp.{proj}"
                if quant.scheme_for(name) != AffineScheme(4, 64):
                    raise ValueError(f"{name} requires affine 4-bit groups of 64")
    width = a.kv_lora_rank
    if max(a.swa_qk_rope_head_dim, a.qk_rope_head_dim + a.compressed_indexer_head_dim) > width:
        raise ValueError("Hy4 rotary and index keys exceed the latent row width")
    rotary = RotaryConfig(
        head_dim=width,
        rotary_dim=a.qk_rope_head_dim,
        max_position=config["text_config"]["max_position_embeddings"],
        base=a.rope_theta["indexed_attention"],
    )
    group = FullAttentionGroupConfig(
        name="latent",
        layer_ids=tuple(range(a.num_hidden_layers)),
        num_kv_heads=1,
        head_dim=width,
        rotary_config=rotary,
    )
    return Hy4Config(
        args=args,
        num_layers=a.num_hidden_layers,
        num_qo_heads=a.num_attention_heads,
        num_kv_heads=1,
        head_dim=width,
        hidden_size=a.hidden_size,
        vocab_size=a.vocab_size,
        intermediate_size=a.intermediate_size,
        rms_norm_eps=a.rms_norm_eps,
        rotary_config=rotary,
        hidden_act="silu",
        tie_word_embeddings=False,
        num_experts=a.n_routed_experts,
        num_experts_per_tok=a.num_experts_per_tok,
        moe_intermediate_size=a.moe_intermediate_size,
        norm_topk_prob=a.norm_topk_prob,
        model_type=config["model_type"],
        architectures=tuple(config["architectures"]),
        attention_groups=(group,),
        quant=quant,
        moe_enabled=True,
        first_k_dense_replace=config["text_config"]["first_k_dense_replace"],
        moe_strategy="offload",
        max_extend_tokens=16,
    )


def weight_rules(config: ModelConfig) -> WeightRules:
    return WeightRules(
        expert_segment="switch_mlp",
        renames=(("", "decoder."),),
        segments=tuple(
            (f"switch_mlp.{name}", f"switch_mlp.gate_up_proj.{name}")
            for name in ("gate_proj", "up_proj")
        ),
    )


class Hy4ForCausalLM(BaseLLMModel):
    """Gather the prefix from scheduler pages and write only newly computed rows."""

    def __init__(self, config: Hy4Config, *, dtype: mx.Dtype):
        super().__init__()
        if dtype != mx.bfloat16 or config.moe_strategy != "offload":
            raise ValueError("Hy4 requires bfloat16 and expert offload")
        self.decoder = Model(config.args)
        self.tokens = None
        quant = config.quant
        if quant is not None:

            def predicate(name, module):
                if not hasattr(module, "to_quantized") or name not in quant.quantized_modules:
                    return False
                scheme = quant.scheme_for(name)
                if not isinstance(scheme, AffineScheme):
                    raise ValueError(f"Unsupported quantization for {name}")
                return dict(bits=scheme.bits, group_size=scheme.group_size)

            nn.quantize(self.decoder, class_predicate=predicate)
        for i in range(config.first_k_dense_replace, config.num_layers):
            self.decoder.layers[i].mlp.switch_mlp = PagedExperts(
                i - config.first_k_dense_replace, config.args.text
            )
        # The checkpoint preserves router corrections, sinks and index pooling in fp32.
        weights = dict(tree_flatten(self.decoder.parameters()))
        for key, value in weights.items():
            if value.dtype == mx.float32 and not any(
                part in key
                for part in (
                    ".hc_",
                    "learnable_sink_param",
                    "e_score_correction_bias",
                    "intra_group_ape",
                    "compressed_indexer.key_norm.",
                    "key_value_projection.",
                    "key_gate_projection.",
                )
            ):
                weights[key] = value.astype(dtype)
        self.decoder.update(tree_unflatten(list(weights.items())))
        self.eval()

    def finish_loading(self, model_path: str) -> int:
        for i in self.decoder.engram_layers:
            path = Path(model_path) / f"model-engram-L{i:02}.safetensors"
            file = path.open("rb")
            size = int.from_bytes(file.read(8), "little")
            if not 0 < size < 32_000_000:
                file.close()
                raise ValueError(f"Invalid header in {path}")
            tensors = json.loads(file.read(size))
            engram = self.decoder.layers[i].engram_layer
            engram.embedding = PagedEmbedding(
                file,
                8 + size,
                tensors,
                f"model.layers.{i}.engram_layer.multi_head_embedding.embedding.",
                int(engram.head_sizes.sum()),
            )
        return 0

    def forward(self, batch: Batch) -> mx.array:
        ctx = get_global_ctx()
        pool = ctx.kv_cache
        meta = batch.attn_metadata[AttnType.FULL]
        assert isinstance(meta, FullAttnMetadata)
        if self.tokens is None:
            self.tokens = np.empty(pool.k_cache(0).shape[0], dtype=np.int32)
        a = self.decoder.text_args
        logits = []
        start = 0
        for row, (offset, length) in enumerate(
            zip(meta.cached_lens_host, meta.extend_lens_host, strict=True)
        ):
            end = start + length
            if batch.size > 1 and ctx.moe_offload_cache is not None:
                # The expert coordinator sees one request at a time in this eager decoder.
                cache_service = ctx.moe_offload_cache
                cache_service.begin_lookups(cache_service.mode, length)
            inputs = batch.input_ids[start:end][None, :]
            dst = batch.out_loc[start:end]
            caches = self.decoder.make_cache()
            if offset:
                positions = mx.arange(offset)
                src = (
                    meta.page_table[row, positions // ctx.page_size] * ctx.page_size
                    + positions % ctx.page_size
                )
                caches[0].hy_tokens = self.tokens[np.asarray(src)][None, :]
                for i, cache in enumerate(caches):
                    attn = self.decoder.layers[i].self_attn
                    cache.offset = offset
                    cache.keys = pool.k_cache(i)[src].reshape(1, 1, offset, a.kv_lora_rank)
                    values = pool.v_cache(i)[src, 0, :]
                    cache.values = values[None, None, :, : attn.rope]
                    if not attn.sliding:
                        cache.hy_index_tk = values[
                            None, :, attn.rope : attn.rope + a.compressed_indexer_head_dim
                        ]
            self.tokens[np.asarray(dst)] = np.asarray(inputs[0])
            output = self.decoder(inputs, cache=caches)
            logits.append(output[:, -1, :])
            for i, cache in enumerate(caches):
                # K holds the latent projection. V holds the rotary and optional index keys.
                keys = cache.keys[0, 0, offset:]
                values = cache.values[0, 0, offset:]
                if hasattr(cache, "hy_index_tk"):
                    values = mx.concatenate([values, cache.hy_index_tk[0, offset:]], axis=-1)
                values = mx.pad(values, [(0, 0), (0, a.kv_lora_rank - values.shape[-1])])
                pool.store_kv(
                    mx.contiguous(keys[:, None, :]), mx.contiguous(values[:, None, :]), dst, i
                )
            if batch.size > 1:
                mx.eval(logits[-1])
            start = end
        return mx.concatenate(logits, axis=0)
