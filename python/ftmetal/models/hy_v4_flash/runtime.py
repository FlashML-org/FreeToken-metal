"""Disk-backed text inference for Hy4 Flash."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from itertools import count
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ftmetal.models.hy_v4_flash import load_expert_source
from ftmetal.models.hy_v4_flash.model import ClampedSwiGLU, Model, ModelArgs
from ftmetal.models.loader import read_model_config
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
