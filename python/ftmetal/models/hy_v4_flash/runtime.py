"""Disk-backed text inference for Hy4 Flash."""

from __future__ import annotations

import json
import os
import weakref
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from itertools import count
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ftmetal.attention.base import AttnType
from ftmetal.attention.full.common import FullAttnMetadata
from ftmetal.context import get_global_ctx
from ftmetal.core import Batch
from ftmetal.models.blocks import BaseLLMModel
from ftmetal.models.config import FullAttentionGroupConfig, ModelConfig, RotaryConfig
from ftmetal.models.hy_v4_flash import load_expert_source
from ftmetal.models.hy_v4_flash.model import ClampedSwiGLU, Model, ModelArgs
from ftmetal.models.loader import WeightRules, read_model_config
from ftmetal.moe.offload_cache import OffloadMoeCache
from ftmetal.moe.slot_pools import plan_slot_layout


class PagedExperts(nn.Module):
    def __init__(self, cache, layer, activation, steps):
        super().__init__()
        self.cache, self.layer, self.activation = cache, layer, activation
        self.steps = steps

    def __call__(self, x, indices):
        # Synchronize before recycling any slots. Only unique routed rows touch SSD.
        mx.eval(x, indices)
        ids, inverse = np.unique(np.asarray(indices).ravel(), return_inverse=True)
        slots = self.cache.ensure_experts(self.layer, ids.tolist(), next(self.steps))
        idx = mx.array(np.asarray(slots, np.uint32)[inverse].reshape(indices.shape))
        bank = self.cache.layer_banks(self.layer)

        def project(name, h):
            w, s, b = [bank[f"{name}_proj.{k}"] for k in ("weight", "scales", "biases")]
            return mx.gather_qmm(h, w, s, b, rhs_indices=idx, transpose=True, group_size=64, bits=4)

        h = mx.expand_dims(x, (-2, -3))
        y = project("down", self.activation(project("up", h), project("gate", h))).squeeze(-2)
        mx.eval(y)
        return y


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


@contextmanager
def load_model(
    model_path: str, slots: int = 0, policy: str = "lrfu"
) -> Iterator[tuple[Model, OffloadMoeCache]]:
    root = Path(model_path)
    config = read_model_config(model_path)
    args = ModelArgs.from_dict(config)
    source, layouts = load_expert_source(model_path)
    topk = args.text.num_experts_per_tok
    minimum = source.num_layers * topk
    plan = plan_slot_layout(
        slots or minimum,
        layouts,
        source.num_experts,
        topk,
        grouping="unified",
        counts=None,
        prefill_overlap=False,
        buffer_placement="dedicated",
    )
    model = Model(args)
    weights = {}
    for path in sorted(root.glob("model-0000*-of-00002.safetensors")):
        weights.update(
            {
                k: v
                for k, v in mx.load(str(path)).items()
                if not k.startswith(("vit.", "model.dfly_layers."))
            }
        )
    quant = config["quantization"]

    def predicate(name, module):
        if not hasattr(module, "to_quantized") or name + ".scales" not in weights:
            return False
        return quant.get(name, True)

    nn.quantize(
        model, group_size=quant["group_size"], bits=quant["bits"], class_predicate=predicate
    )
    model.eval()
    with ExitStack() as stack:
        for i in model.engram_layers:
            path = root / f"model-engram-L{i:02}.safetensors"
            file = stack.enter_context(path.open("rb"))
            size = int.from_bytes(file.read(8), "little")
            if not 0 < size < 32_000_000:
                raise ValueError(f"Invalid header in {path}")
            tensors = json.loads(file.read(size))
            start = 8 + size
            key = f"model.layers.{i}.engram_layer.lookup_table"
            a, b = tensors[key]["data_offsets"]
            if (
                tensors[key]["dtype"] != "I32"
                or a < 0
                or b - a != args.text.engram_lookup_table_size * 4
                or start + b > os.fstat(file.fileno()).st_size
            ):
                raise ValueError(f"Invalid Engram lookup table {key}")
            file.seek(start + a)
            weights[key] = mx.array(np.frombuffer(file.read(b - a), np.int32))
            engram = model.layers[i].engram_layer
            engram.embedding = PagedEmbedding(
                file,
                start,
                tensors,
                f"model.layers.{i}.engram_layer.multi_head_embedding.embedding.",
                int(engram.head_sizes.sum()),
            )
        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        cache = OffloadMoeCache(
            slot_layout=plan,
            source=source,
            prefill_overlap=False,
            prefill_overlap_min_tokens=1,
            victim_cache_bytes=0,
            pairs=None,
            split_lookup=False,
            cache_policy=policy,
            run_coordinator=False,
        )
        stack.callback(cache.shutdown)
        steps = count(1)
        for j, prefix in enumerate(source.layer_prefixes):
            layer = int(prefix.split(".")[2])
            model.layers[layer].mlp.switch_mlp = PagedExperts(
                cache, j, ClampedSwiGLU(args.text.swiglu_limit), steps
            )
        yield model, cache


def parse_config(config, quant) -> ModelConfig:
    a = ModelArgs.from_dict(config).text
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
    return ModelConfig(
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
    return WeightRules(expert_segment="switch_mlp")


class Hy4ForCausalLM(BaseLLMModel):
    """Gather the prefix from scheduler pages and write only newly computed rows."""

    def __init__(self, decoder: Model):
        super().__init__()
        self.decoder = decoder
        self.tokens = None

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
            start = end
        return mx.concatenate(logits, axis=0)


def load_paged_model(config):
    if config.moe_strategy == "fused" or config.dtype != mx.bfloat16:
        raise ValueError("Hy4 requires expert offload and bfloat16 KV storage")
    model_config = config.model_config
    slots = config.moe_cache_size_flag(model_config.num_experts * model_config.num_moe_layers)
    with ExitStack() as stack:
        decoder, cache = stack.enter_context(
            load_model(config.model_path, slots, config.moe_cache_policy)
        )
        model = Hy4ForCausalLM(decoder)
        weakref.finalize(model, stack.pop_all().close)
        return model, cache
