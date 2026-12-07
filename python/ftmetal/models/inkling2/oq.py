"""An oMLX oQ conversion of Inkling 2 (oMLX's own inkling2 model: model.embed.*,
model.layers.N.attn.in_proj.*, model.layers.N.mlp.experts.w13.*, vision_tower.backbone.*) as
the model's keys.

No FreeToken counterpart: FreeToken reads the release only. oMLX stacks the projections that
share an input and quantizes each stack as one module: a window layer's in_proj holds the
query, key, value, relative state, output gate and sink rows in that order, a global layer's
q_proj the query input's four and its k_proj and v_proj the projection's rows then its tap
projection's. Affine quantization groups a row's inputs, so the rows come apart exactly and
load as the model's projections (the query input's fuse again by the weight rules). The routed
experts keep the release's interleaved gate|up rows (w13) and its down (w2), as stored or
quantized again in affine, so the bank is the release's and each expert one byte range of the
checkpoint; an nvfp4 global scale is MLX's and becomes weight_scale_2 (mlx_lm.py). A
convolution's taps are [channels, kernel] with the last tap on the current row, a global
layer's static ones [kernel, channels] by lag; a loop layer's four message gates are one down
tensor [4, 2, hidden, rank] (the rank rows of each half transposed) and one [4, rank, 2 *
hidden] of gain then forget columns, in the order of GATES' inputs, and its message queries
[4, hidden]. The router's weight is widened to fp32, which the weight rules cast back. The
vision tower keeps the release's names under vision_tower. (layout.py reads it); the
multi-token prediction head (mtp.safetensors) is left out; any other tensor is refused.
"""

from __future__ import annotations

import re

import mlx.core as mx

from ftmetal.models.inkling2.weight import (
    GATES,
    MTP,
    NVFP4_GLOBAL_SCALE,
    Q_PARTS,
    STORED_GATE_UP,
)
from ftmetal.models.loader import ExpertBytes, stacked_slices

# The key that marks the layout: the release's name for its gate|up experts as a module.
EXPERTS = ".mlp.experts.w13."
TOWER = "vision_tower."
LAYER = re.compile(r"model\.layers\.(\d+)\.(.+)")
EXPERT = re.compile(r"mlp\.experts\.(w13|w2)\.(\w+)")
EXPERT_MODULES = {"w13": STORED_GATE_UP, "w2": "down_proj"}
QUANT_LEAVES = ("weight", "scales", "biases")
# A stacked projection and the model's projections whose rows it holds, in order.
STACKS = {
    "attn.in_proj": ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "attn_sink_proj"),
    "attn.q_proj": Q_PARTS,
    "attn.k_proj": ("wk_dv", "k_taps"),
    "attn.v_proj": ("wv_dv", "v_taps"),
    "attn.o_proj": ("wo_ud",),
}
# The top-level modules that only move.
TOP_MODULES = {"model.embed": "model.embed_tokens", "lm_head": "lm_head"}
# A layer's input norms, stacked in this order: a window layer's one, or a global layer's
# query, key and value ones.
INPUT_NORMS = ("attn_norm", "q_input_norm", "k_input_norm", "v_input_norm")
# A convolution's taps [channels, kernel], the last on the current row, and a global layer's
# key and value ones [kernel, channels] by lag, under the model's key.
CONVS = ("attn.k_conv", "attn.v_conv", "attn_conv", "mlp_conv")
STATIC_CONVS = {"attn.k_static": "attn.k_conv", "attn.v_static": "attn.v_conv"}
# The other leaves of a layer that move, and those that keep their names.
LAYER_RENAMES = {
    "attn.r_scale": "attn.rel_scale",
    "attn_input.query": "attention_input.query",
    "mlp.router_weight": "mlp.gate.weight",
}
LAYER_KEPT = ("attn.q_scale", "mlp_input.query", "mlp_norm.weight", "mlp.router_bias")
# A loop layer's message gates and queries, read after the layer's other tensors.
LOOP_LEAVES = ("loop_down", "loop_gain_forget", "loop_message.query")


def model_modules(name: str) -> tuple[str, ...]:
    """The model's modules a module of an oQ conversion holds, as its quantization section
    names it; any other name as it is."""
    layer = LAYER.fullmatch(name)
    if name in TOP_MODULES:
        return (TOP_MODULES[name],)
    elif layer is None:
        return (name,)
    base, leaf = f"model.layers.{layer.group(1)}.", layer.group(2)
    expert = re.fullmatch(r"mlp\.experts\.(w13|w2)", leaf)
    if leaf in STACKS:
        return tuple(f"{base}attn.{part}" for part in STACKS[leaf])
    elif expert is not None:
        return (f"{base}mlp.switch_mlp.{EXPERT_MODULES[expert.group(1)]}",)
    else:
        return (name,)


def stack_rows(layer: dict[str, mx.array]) -> dict[str, int]:
    """The rows of each projection in a layer's stacks, from its unstacked tensors: the clips
    are [heads, head_dim] and [heads, d_rel], a convolution's taps [key width, kernel] or a
    global layer's [kernel, key width]. A stack's last projection, when not named here, is the
    rest of its rows."""
    heads, head_dim = layer["attn.q_scale"].shape
    d_rel = layer["attn.r_scale"].shape[1]
    if "attn.k_static" in layer:
        key_width = layer["attn.k_static"].shape[1]
    else:
        key_width = layer["attn.k_conv"].shape[0]
    return {
        "wq_du": heads * head_dim,
        "wk_dv": key_width,
        "wv_dv": key_width,
        "wr_du": heads * d_rel,
        "gate_attn": heads * head_dim,
        "attn_sink_proj": heads,
    }


def gate_tensors(layer_id: int, layer: dict[str, mx.array]) -> dict[str, mx.array]:
    """A loop layer's message gates as its gate modules' tensors: down [num, rank, 2 *
    hidden] and up [num, rank, 2 * hidden] of forget then gain columns, in fp32."""
    down, gain_forget = layer["loop_down"], layer["loop_gain_forget"]
    num, _, hidden, rank = down.shape
    # Each gate's down is the rank rows over the two halves, stored [2, hidden, rank]: copied
    # into rows of 2 * hidden, the storage the gate's product is fast on (the transposed
    # view alone leaves it by input rows, MLX's slow transposed matrix-vector kernel).
    down = mx.contiguous(down.transpose(0, 3, 1, 2).reshape(num, rank, 2 * hidden))
    down = down.astype(mx.float32)
    up = mx.concatenate([gain_forget[..., hidden:], gain_forget[..., :hidden]], axis=-1)
    out: dict[str, mx.array] = {}
    start = 0
    for module, names in GATES.items():
        base = f"model.layers.{layer_id}.{module}."
        out[f"{base}down"] = down[start : start + len(names)]
        out[f"{base}up"] = up[start : start + len(names)].astype(mx.float32)
        start += len(names)
    return out


def layer_tensors(
    layer_id: int, layer: dict[str, mx.array]
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """One layer's tensors (by their names under the layer) under the model's keys, with where
    each expert of its banks lies in the checkpoint; the loop message queries aside."""
    base = f"model.layers.{layer_id}."
    out: dict[str, mx.array] = {}
    expert_bytes: dict[str, ExpertBytes] = {}
    norms: dict[str, mx.array] = {}
    rows = stack_rows(layer)
    for leaf, tensor in layer.items():
        module, _, kind = leaf.rpartition(".")
        expert = EXPERT.fullmatch(leaf)
        if module in STACKS and kind in QUANT_LEAVES:
            start = 0
            for part in STACKS[module]:
                num_rows = rows.get(part, tensor.shape[0] - start)
                out[f"{base}attn.{part}.{kind}"] = tensor[start : start + num_rows]
                start += num_rows
            if start != tensor.shape[0]:
                raise ValueError(f"{base}{leaf}: {tensor.shape[0]} rows, not {start}")
        elif expert is not None:
            key = f"{base}mlp.switch_mlp.{EXPERT_MODULES[expert.group(1)]}"
            if expert.group(2) == "global_scale":
                scale = tensor.astype(mx.float32) / NVFP4_GLOBAL_SCALE
                out[f"{key}.weight_scale_2"] = scale
            else:
                out[f"{key}.{expert.group(2)}"] = tensor
                source = f"{base}{leaf}"
                expert_bytes[f"{key}.{expert.group(2)}"] = stacked_slices(source, tensor)
        elif leaf in CONVS:
            out[base + leaf] = tensor[:, ::-1].astype(mx.float32)
        elif leaf in STATIC_CONVS:
            out[base + STATIC_CONVS[leaf]] = tensor.T.astype(mx.float32)
        elif leaf == "attn.rel_proj":
            out[base + leaf] = tensor.astype(mx.float32)
        elif leaf in LAYER_RENAMES:
            out[base + LAYER_RENAMES[leaf]] = tensor
        elif leaf in LAYER_KEPT:
            out[base + leaf] = tensor[None] if leaf == "mlp_norm.weight" else tensor
        elif kind == "weight" and module in INPUT_NORMS:
            norms[module] = tensor
        elif leaf not in LOOP_LEAVES:
            raise ValueError(f"unexpected inkling2 tensor {base}{leaf}")
    out[f"{base}input_norm.weight"] = mx.stack(
        [norms[name] for name in INPUT_NORMS if name in norms]
    )
    if "loop_down" in layer:
        out.update(gate_tensors(layer_id, layer))
    return out, expert_bytes


def oq_layout(
    state: dict[str, mx.array],
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """The conversion's text model under the model's keys, with where each expert of its
    banks lies in the checkpoint; the vision tower's tensors are left to the caller."""
    out: dict[str, mx.array] = {}
    expert_bytes: dict[str, ExpertBytes] = {}
    layers: dict[int, dict[str, mx.array]] = {}
    for key, tensor in state.items():
        layer = LAYER.fullmatch(key)
        module, _, kind = key.rpartition(".")
        if key.startswith(TOWER) or MTP.fullmatch(key) is not None:
            continue
        elif layer is not None:
            layers.setdefault(int(layer.group(1)), {})[layer.group(2)] = tensor
        elif module in TOP_MODULES and kind in QUANT_LEAVES:
            out[f"{TOP_MODULES[module]}.{kind}"] = tensor
        elif key == "model.norm.weight":
            # The final norm weight is one row; the final mix's query is stored as one.
            out[key] = tensor[None]
        elif key in ("model.embed_norm.weight", "model.final_input.query"):
            out[key] = tensor
        else:
            raise ValueError(f"unexpected inkling2 tensor {key}")
    for layer_id, tensors in layers.items():
        layer_out, slices = layer_tensors(layer_id, tensors)
        out.update(layer_out)
        expert_bytes.update(slices)
    loop_layers = sorted(i for i, tensors in layers.items() if "loop_message.query" in tensors)
    if loop_layers:
        queries = [layers[i]["loop_message.query"] for i in loop_layers]
        out["model.message_queries"] = mx.stack(queries).astype(mx.float32)
    return out, expert_bytes


__all__ = ["EXPERTS", "TOWER", "model_modules", "oq_layout"]
