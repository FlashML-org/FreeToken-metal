"""Checkpoint -> model key rules for Inkling 2, and its checkpoint layouts under the model's
keys (mlx_layout): the release's own and a conversion's of mlx-vlm, mlx-lm or oMLX's oQ, with
the MLX quantization section of each (quantization).

Port of FreeToken models/inkling2/weight.py, which reads the release only: the conversions
have no counterpart there. Divergences: the projections of the query input fuse by a rule and
the others load as stored; release_layout renames the release's tensors (model.llm.*) lazily,
where FreeToken's reader yields them one by one; a layer's input norms stack, and its message
gates stack in fp32, as their products take them; a convolution's taps are [channels, kernel]
by backward lag in fp32, as short_conv reads them, and the bias projection fp32; the routed
experts stay banks as the checkpoint stores them, w13 one gate|up module whose rows the
release interleaves (FreeToken takes them apart into its host banks, which an offload cache
reading the checkpoint in place cannot), and each expert's amax over its outer scale
denominator becomes the global scale an MLX nvfp4 checkpoint keeps (weight_scale_2); the
router's weight loads in the model's dtype; the vision tower's tensors move under visual. (a
block's query, key and value projections as one) and are dropped when the tower is not built;
the multi-token prediction head (mtp.safetensors) is left out and any other tensor refused;
quantization names the release's schemes, its config declaring none in MLX's terms.

The conversions keep the release's tensors under names of their own. mlx-vlm
(language_model.model.*, vision_tower.*) takes gate and up apart into two stacked tensors, so
its banks are the usual ones of halves, and stores a convolution's taps [channels, kernel, 1].
mlx-lm (model.language_model.*, model.vision_tower.*) is read as mlx-vlm's under that
conversion's names, but for the experts: the release's interleaved bank, with MLX's nvfp4
global scale, in a section that names none of them. oQ (model.layers.N.attn.in_proj.*,
model.layers.N.mlp.experts.w13.*) stacks the projections that share an input and quantizes
each stack as one module (OQ_STACKS): affine quantization groups a row's inputs, so the rows
come apart exactly; its experts are the release's bank, as stored or quantized again in
affine, a loop layer's four message gates one down tensor [4, 2, hidden, rank] and one [4,
rank, 2 * hidden] of gain then forget columns, and its tower the release's under vision_tower.
With -q a conversion's attention projections, tap projections, embedding and unembedding are
in affine quantization and load as stored; mlx-lm and oQ widen the router's weight to fp32.
"""

from __future__ import annotations

import re

import mlx.core as mx

from ftmetal.layers.quantization.config import FP_BLOCK_SHAPES, FpBlockMode
from ftmetal.models.config import ModelConfig
from ftmetal.models.loader import ExpertBytes, FuseRule, WeightRules, stacked_slices

# The projections of the query input, fused in this order: the query, its relative state, the
# output gate and the sink logits.
Q_PARTS = ("wq_du", "wr_du", "gate_attn", "attn_sink_proj")
GATE_UP_PARTS = ("gate_proj", "up_proj")
EXPERT_PARTS = (*GATE_UP_PARTS, "down_proj")
# The release's w13 as one module: gate and up rows interleaved (row 2i of an expert is gate
# row i, row 2i + 1 up row i), which the experts' bank keeps (ExpertSchemes).
STORED_GATE_UP = "gate_up_proj"
# The vision tower's prefix in the model.
TOWER = "visual."
# A loop layer's message gates by the input they gate, stacked in this order under each module.
GATES = {"attn_gates": ("attn", "k", "v"), "mlp_gate": ("mlp",)}
# A loop layer's controller tensor, in the release and in an mlx-vlm conversion alike: the
# input it gates and its projection.
CONTROLLER = re.compile(r"controllers\.(attn|k|v|mlp)\.(down|forget|gain)_weight")
# MLX's nvfp4 global scale (an mlx-lm or oQ conversion's global_scale) over the release's
# amax / outer denominator (weight_scale_2): the largest e2m1 code times the largest e4m3 scale.
NVFP4_GLOBAL_SCALE = 6.0 * 448.0
# The multi-token prediction head's tensors, which some conversions copy beside the weights
# (mtp.safetensors, bare names).
MTP = re.compile(
    r"(model\.)?mtp\..+|fuse_weight|mask_embed|norm\.weight|(layers\.\d+|markov_head)\..+"
)
# A layer's input norm weights in the release and oQ, stacked in this order: a window layer's
# one, or a global layer's query, key and value ones.
INPUT_NORMS = ("attn_norm", "q_input_norm", "k_input_norm", "v_input_norm")

LLM = "model.llm."
RELEASE_LAYER = re.compile(r"model\.llm\.layers\.(\d+)\.(.+)")
# A release expert tensor: the projection (w13: gate and up interleaved, w2: down) and what it
# holds.
RELEASE_EXPERT = re.compile(
    r"mlp\.experts\.(w13|w2)_weight(|_scale|_amax|_outer_scale_denominator)"
)
# The top-level tensors that only move.
TOP_RENAMES = {
    "embed.weight": "model.embed_tokens.weight",
    "embed_norm.weight": "model.embed_norm.weight",
    "norm.weight": "model.norm.weight",
    "unembed.weight": "lm_head.weight",
    "attn_res.output_query": "model.final_input.query",
}
# A convolution's module in the release and its taps in the model.
RELEASE_CONVS = {
    "attn.k_sconv": "attn.k_conv",
    "attn.v_sconv": "attn.v_conv",
    "attn_sconv": "attn_conv",
    "mlp_sconv": "mlp_conv",
}
# The other attention leaves that move.
ATTN_RENAMES = {
    "attn.q_l2_clip.scale": "attn.q_scale",
    "attn.rel_l2_clip.scale": "attn.rel_scale",
    "attn.k_sconv.weight_proj": "attn.k_taps.weight",
    "attn.v_sconv.weight_proj": "attn.v_taps.weight",
}
MESSAGE_QUERIES = "middle_cycle_cross_pass_queries"
MESSAGE_KV_QUERIES = "middle_cycle_cross_pass_kv_queries"
# The vision tower under the release's names: its prefix in the release, a block's tensor and
# the tensors that only move.
RELEASE_TOWER = "model.visual."
TOWER_LAYER = re.compile(r"backbone\.layers\.(\d+)\.(.+)\.(weight|bias|gamma)")
TOWER_RENAMES = {
    "backbone.embeddings.patch_embedding.weight": "patch_embedding.weight",
    "backbone.embeddings.position_embedding": "position_embedding",
    "backbone.embeddings.class_embedding": "class_embedding",
    "backbone.embeddings.cls_position_embedding": "cls_position_embedding",
    "backbone.ln_pre.weight": "pre_layernorm.weight",
    "backbone.ln_pre.bias": "pre_layernorm.bias",
    "proj_in.weight": "merger_in.weight",
    "proj_out.weight": "merger_out.weight",
}
# A tower block's modules that only move, and its attention projections, fused in this order.
TOWER_LAYER_RENAMES = {
    "ln_1": "layernorm_before",
    "ln_2": "layernorm_after",
    "mlp.c_fc": "fc1",
    "mlp.c_proj": "fc2",
    "self_attn.out_proj": "out_proj",
}
TOWER_LAYER_SCALES = {"ls_1": "lambda_1", "ls_2": "lambda_2"}
TOWER_QKV = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")

# An mlx-vlm conversion; an oQ one keeps its tower under the same prefix.
VLM_TEXT = "language_model.model."
VLM_HEAD = "language_model.lm_head"
VISION_TOWER = "vision_tower."
VLM_LAYER = re.compile(r"language_model\.model\.layers\.(\d+)\.(.+)")
VLM_EXPERTS = "mlp.switch_mlp."
# A layer's projections, which a conversion may quantize, under the model's names.
VLM_MODULES = {
    "self_attn.q_proj": "attn.wq_du",
    "self_attn.r_proj": "attn.wr_du",
    "self_attn.gate_proj": "attn.gate_attn",
    "self_attn.sink_proj": "attn.attn_sink_proj",
    "self_attn.k_proj": "attn.wk_dv",
    "self_attn.v_proj": "attn.wv_dv",
    "self_attn.o_proj": "attn.wo_ud",
    "self_attn.k_sconv.weight_proj": "attn.k_taps",
    "self_attn.v_sconv.weight_proj": "attn.v_taps",
}
# A layer's leaves that only move.
VLM_RENAMES = {
    "self_attn.q_scale": "attn.q_scale",
    "self_attn.rel_scale": "attn.rel_scale",
    "mlp.gate_weight": "mlp.gate.weight",
    "mlp.e_score_correction_bias": "mlp.router_bias",
}
# A convolution's module and its taps in the model: conv.weight [channels, kernel, 1] with its
# last tap on the current row, or a global layer's static_weight [kernel, channels] by lag.
VLM_CONVS = {
    "self_attn.k_sconv": "attn.k_conv",
    "self_attn.v_sconv": "attn.v_conv",
    "attn_sconv": "attn_conv",
    "mlp_sconv": "mlp_conv",
}
VLM_INPUT_NORMS = (
    "input_layernorm",
    "q_input_layernorm",
    "k_input_layernorm",
    "v_input_layernorm",
)
# The conversion's tower names as the release's, applied in order to what follows the prefix.
VLM_TOWER_RENAMES = (
    (r"^(embeddings|layers)\.", r"backbone.\1."),
    (r"^pre_layernorm\.", "backbone.ln_pre."),
    (r"\.layernorm_before\.", ".ln_1."),
    (r"\.layernorm_after\.", ".ln_2."),
    (r"\.mlp\.fc1\.", ".mlp.c_fc."),
    (r"\.mlp\.fc2\.", ".mlp.c_proj."),
    (r"\.lambda_(\d)$", r".ls_\1.gamma"),
)

LM_TEXT = "model.language_model."
# A routed-expert tensor of an mlx-lm conversion: its layer, its projection and what it holds.
LM_EXPERT = re.compile(
    rf"model\.language_model\.layers\.(\d+)\.mlp\.experts\.({STORED_GATE_UP}|down_proj)\.(\w+)"
)
# The conversion's names as an mlx-vlm conversion's, applied in order to a tensor's key or to
# a module of the quantization section.
LM_RENAMES = (
    (r"^model\.language_model\.", "language_model.model."),
    (r"^lm_head(\.|$)", r"language_model.lm_head\1"),
    (r"^model\.vision_tower\.", "vision_tower."),
    (r"\.mlp\.experts\.", ".mlp.switch_mlp."),
    (r"\.self_attn\.q_l2_clip\.scale$", ".self_attn.q_scale"),
    (r"\.self_attn\.rel_l2_clip\.scale$", ".self_attn.rel_scale"),
    (r"\.self_attn\.rel_logits_proj\.proj$", ".self_attn.rel_proj"),
    (r"\.post_attention_convolution\.", ".attn_sconv."),
    (r"\.post_mlp_convolution\.", ".mlp_sconv."),
    (r"\.conv1d\.weight$", ".conv.weight"),
    (r"\.mlp\.gate\.weight$", ".mlp.gate_weight"),
    (r"\.mlp\.gate\.e_score_correction_bias$", ".mlp.e_score_correction_bias"),
    (r"\.q_message_gate\.", ".controllers.attn."),
    (r"\.(k|v|mlp)_message_gate\.", r".controllers.\1."),
    (r"(\.controllers\.\w+)\.down_proj\.weight$", r"\1.down_weight"),
    (r"(\.controllers\.\w+)\.forget_gate_proj\.weight$", r"\1.forget_weight"),
    (r"(\.controllers\.\w+)\.message_gate_proj\.weight$", r"\1.gain_weight"),
    (r"\.message_input\.query$", ".message_queries"),
    (r"^(vision_tower\.embeddings\.position_embedding)\.weight$", r"\1"),
    (r"^vision_tower\.merger\.linear_1\.", "vision_tower.proj_in."),
    (r"^vision_tower\.merger\.linear_2\.", "vision_tower.proj_out."),
)

# The key that marks an oQ conversion: the release's name for its gate|up experts as a module.
OQ_EXPERTS = ".mlp.experts.w13."
OQ_LAYER = re.compile(r"model\.layers\.(\d+)\.(.+)")
OQ_EXPERT = re.compile(r"mlp\.experts\.(w13|w2)(?:\.(\w+))?")
OQ_EXPERT_MODULES = {"w13": STORED_GATE_UP, "w2": "down_proj"}
QUANT_LEAVES = ("weight", "scales", "biases")
# A stacked projection and the model's projections whose rows it holds, in order: a window
# layer's in_proj, or a global layer's q_proj and its k_proj and v_proj with their taps'.
OQ_STACKS = {
    "attn.in_proj": ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "attn_sink_proj"),
    "attn.q_proj": Q_PARTS,
    "attn.k_proj": ("wk_dv", "k_taps"),
    "attn.v_proj": ("wv_dv", "v_taps"),
    "attn.o_proj": ("wo_ud",),
}
# The top-level modules that only move.
OQ_TOP_MODULES = {"model.embed": "model.embed_tokens", "lm_head": "lm_head"}
# A convolution's taps [channels, kernel], the last on the current row, and a global layer's
# key and value ones [kernel, channels] by lag, under the model's key.
OQ_CONVS = ("attn.k_conv", "attn.v_conv", "attn_conv", "mlp_conv")
OQ_STATIC_CONVS = {"attn.k_static": "attn.k_conv", "attn.v_static": "attn.v_conv"}
# The other leaves of a layer that move, and those that keep their names.
OQ_RENAMES = {
    "attn.r_scale": "attn.rel_scale",
    "attn_input.query": "attention_input.query",
    "mlp.router_weight": "mlp.gate.weight",
}
OQ_KEPT = ("attn.q_scale", "mlp_input.query", "mlp_norm.weight", "mlp.router_bias")
# A loop layer's message gates and queries, read after the layer's other tensors.
OQ_LOOP_LEAVES = ("loop_down", "loop_gain_forget", "loop_message.query")


def renamed(name: str, renames: tuple[tuple[str, str], ...]) -> str:
    for pattern, replacement in renames:
        name = re.sub(pattern, replacement, name)
    return name


def gate_tensors(layer_id: int, controllers: dict[str, mx.array]) -> dict[str, mx.array]:
    """A loop layer's release controllers (by "<input>.<projection>") as its gate modules'
    tensors: down [num, rank, 2 * hidden] and up [num, rank, 2 * hidden], the forget rows
    then the gain rows transposed, in fp32."""
    out: dict[str, mx.array] = {}
    for module, names in GATES.items():
        down = [controllers[f"{name}.down"] for name in names]
        up = [
            mx.concatenate([controllers[f"{name}.forget"], controllers[f"{name}.gain"]]).T
            for name in names
        ]
        base = f"model.layers.{layer_id}.{module}."
        out[f"{base}down"] = mx.stack(down).astype(mx.float32)
        out[f"{base}up"] = mx.stack(up).astype(mx.float32)
    return out


def keep_expert(
    key: str,
    source: str,
    tensor: mx.array,
    out: dict[str, mx.array],
    expert_bytes: dict[str, ExpertBytes],
) -> None:
    """An expert tensor an mlx-lm or oQ conversion stores under source, kept under key with
    where each expert of it lies in the checkpoint; MLX's nvfp4 global scale as the release's."""
    module, _, leaf = key.rpartition(".")
    if leaf == "global_scale":
        out[f"{module}.weight_scale_2"] = tensor.astype(mx.float32) / NVFP4_GLOBAL_SCALE
    else:
        out[key] = tensor
        expert_bytes[key] = stacked_slices(source, tensor)


def tower_tensors(
    state: dict[str, mx.array], prefix: str, renames: tuple[tuple[str, str], ...] = ()
) -> dict[str, mx.array]:
    """The vision tower stored under prefix, under the model's keys: its tensors by the
    release's names, which renames give from an mlx-vlm conversion's."""
    keys: dict[str, str] = {}
    for key in state:
        if key.startswith(prefix):
            leaf = renamed(key.removeprefix(prefix), renames)
            if leaf in keys:
                # One tensor under a conversion's name and under the release's it renames to.
                raise ValueError(f"unexpected inkling2 vision tensor {key}")
            keys[leaf] = key
    out: dict[str, mx.array] = {}
    for leaf, key in keys.items():
        layer = TOWER_LAYER.fullmatch(leaf)
        if leaf in TOWER_RENAMES:
            out[TOWER + TOWER_RENAMES[leaf]] = state[key]
        elif layer is None:
            raise ValueError(f"unexpected inkling2 vision tensor {key}")
        else:
            block, module, kind = f"layers.{layer.group(1)}.", layer.group(2), layer.group(3)
            if (kind == "gamma") != (module in TOWER_LAYER_SCALES):
                raise ValueError(f"unexpected inkling2 vision tensor {key}")
            elif module in TOWER_LAYER_RENAMES:
                out[f"{TOWER}{block}{TOWER_LAYER_RENAMES[module]}.{kind}"] = state[key]
            elif module in TOWER_LAYER_SCALES:
                out[f"{TOWER}{block}{TOWER_LAYER_SCALES[module]}"] = state[key]
            elif module == TOWER_QKV[0]:
                parts = [state[keys[f"backbone.{block}{part}.{kind}"]] for part in TOWER_QKV]
                out[f"{TOWER}{block}qkv.{kind}"] = mx.concatenate(parts)
            elif module not in TOWER_QKV:
                raise ValueError(f"unexpected inkling2 vision tensor {key}")
    return out


def release_expert_tensors(
    layer_id: int, projection: str, tensors: dict[str, mx.array]
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """One release expert projection (its tensors by what they hold) under the MLX layout's
    names, as stored, and where each of its experts lies in the checkpoint: a quantized
    weight's bytes as the words the quantized matmuls read, w13 one gate|up module."""
    weight = tensors[""]
    is_quantized = "_scale" in tensors
    source = f"{LLM}layers.{layer_id}.mlp.experts.{projection}_weight"
    name = STORED_GATE_UP if projection == "w13" else "down_proj"
    module = f"model.layers.{layer_id}.mlp.switch_mlp.{name}"
    out = {f"{module}.weight": weight.view(mx.uint32) if is_quantized else weight}
    expert_bytes: dict[str, ExpertBytes] = {f"{module}.weight": stacked_slices(source, weight)}
    if is_quantized:
        out[f"{module}.scales"] = tensors["_scale"]
        expert_bytes[f"{module}.scales"] = stacked_slices(f"{source}_scale", tensors["_scale"])
    if "_amax" in tensors:
        out[f"{module}.weight_scale_2"] = tensors["_amax"] / tensors["_outer_scale_denominator"]
    return out, expert_bytes


def conv_taps(leaf: str, tensor: mx.array) -> mx.array:
    """A release convolution's static taps as [channels, kernel] fp32 by backward lag: weight
    is [channels, 1, kernel] with its last tap on the current row, a global layer's static_w
    [kernel, channels] by lag."""
    by_lag = tensor[:, 0, ::-1] if leaf == "weight" else tensor.T
    return by_lag.astype(mx.float32)


def release_layout(
    state: dict[str, mx.array],
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """The release's text model and vision tower under the model's keys, with where each
    expert of its banks lies in the checkpoint."""
    out = tower_tensors(state, RELEASE_TOWER)
    expert_bytes: dict[str, ExpertBytes] = {}
    experts: dict[tuple[int, str], dict[str, mx.array]] = {}
    input_norms: dict[int, dict[str, mx.array]] = {}
    controllers: dict[int, dict[str, mx.array]] = {}
    for key, tensor in state.items():
        if key.startswith(RELEASE_TOWER) or MTP.fullmatch(key) is not None:
            # The tower's, above, and the multi-token prediction head's (mtp.safetensors).
            continue
        elif not key.startswith(LLM):
            raise ValueError(f"unexpected inkling2 tensor {key}")
        leaf = key.removeprefix(LLM)
        layer = RELEASE_LAYER.fullmatch(key)
        if layer is not None:
            layer_id, layer_leaf = int(layer.group(1)), layer.group(2)
            module, _, kind = layer_leaf.rpartition(".")
            expert = RELEASE_EXPERT.fullmatch(layer_leaf)
            controller = CONTROLLER.fullmatch(layer_leaf)
            if expert is not None:
                experts.setdefault((layer_id, expert.group(1)), {})[expert.group(2)] = tensor
            elif controller is not None:
                name = f"{controller.group(1)}.{controller.group(2)}"
                controllers.setdefault(layer_id, {})[name] = tensor
            elif kind == "weight" and module in INPUT_NORMS:
                input_norms.setdefault(layer_id, {})[module] = tensor
            elif layer_leaf == "mlp_norm.weight":
                out[f"model.layers.{layer_id}.mlp_norm.weight"] = tensor[None]
            elif module in RELEASE_CONVS and kind in ("weight", "static_w"):
                taps = conv_taps(kind, tensor)
                out[f"model.layers.{layer_id}.{RELEASE_CONVS[module]}"] = taps
            elif layer_leaf == "attn.rel_logits_proj.proj":
                out[f"model.layers.{layer_id}.attn.rel_proj"] = tensor.astype(mx.float32)
            elif layer_leaf in ATTN_RENAMES:
                out[f"model.layers.{layer_id}.{ATTN_RENAMES[layer_leaf]}"] = tensor
            elif layer_leaf == "mlp.gate.bias":
                out[f"model.layers.{layer_id}.mlp.router_bias"] = tensor
            else:
                out[f"model.layers.{layer_id}.{layer_leaf}"] = tensor
        elif leaf in TOP_RENAMES:
            # The final mix's query and norm weight are one row each.
            is_row = leaf in ("norm.weight", "attn_res.output_query")
            out[TOP_RENAMES[leaf]] = tensor[None] if is_row else tensor
        elif leaf.startswith("attn_res.attn_queries."):
            # The attention input queries start at layer 1: layer 0 reads its input as it is.
            layer_id = int(leaf.rpartition(".")[2]) + 1
            hidden = tensor.shape[-1]
            out[f"model.layers.{layer_id}.attention_input.query"] = tensor.reshape(-1, hidden)
        elif leaf.startswith("attn_res.mlp_queries."):
            out[f"model.layers.{leaf.rpartition('.')[2]}.mlp_input.query"] = tensor[None]
        elif leaf == MESSAGE_QUERIES:
            # Rows 2j and 2j + 1 are loop layer j's query and MLP messages; the other tensor
            # holds its key and value ones.
            hidden = tensor.shape[-1]
            query_mlp = tensor.reshape(-1, 2, hidden)
            key_value = state[LLM + MESSAGE_KV_QUERIES].reshape(-1, 2, hidden)
            out["model.message_queries"] = mx.concatenate(
                [query_mlp[:, :1], key_value, query_mlp[:, 1:]], axis=1
            )
        elif leaf != MESSAGE_KV_QUERIES:
            raise ValueError(f"unexpected inkling2 tensor {key}")
    for (layer_id, projection), tensors in experts.items():
        banks, slices = release_expert_tensors(layer_id, projection, tensors)
        out.update(banks)
        expert_bytes.update(slices)
    for layer_id, norms in input_norms.items():
        stacked = mx.stack([norms[name] for name in INPUT_NORMS if name in norms])
        out[f"model.layers.{layer_id}.input_norm.weight"] = stacked
    for layer_id, tensors in controllers.items():
        out.update(gate_tensors(layer_id, tensors))
    return out, expert_bytes


def vlm_module(name: str) -> str:
    """A module of an mlx-vlm conversion, as its quantization section names it, under the
    model's name; any other name as it is."""
    layer = VLM_LAYER.fullmatch(name)
    if name == VLM_HEAD:
        return "lm_head"
    elif layer is not None and layer.group(2) in VLM_MODULES:
        return f"model.layers.{layer.group(1)}.{VLM_MODULES[layer.group(2)]}"
    elif name.startswith(VLM_TEXT):
        return f"model.{name.removeprefix(VLM_TEXT)}"
    else:
        return name


def vlm_expert_tensors(
    layer_id: int, source: str, tensors: dict[str, mx.array]
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """One layer's mlx-vlm expert tensors (by "<projection>.<leaf>", stored under source)
    under the model's keys, and where each expert of them lies in the checkpoint: quantized
    banks as stored, unquantized gate and up as the release's one tensor of interleaved rows
    (row 2i of an expert its gate row i, row 2i + 1 its up row i), which lies nowhere in the
    checkpoint."""
    module = f"model.layers.{layer_id}.{VLM_EXPERTS}"
    out: dict[str, mx.array] = {}
    expert_bytes: dict[str, ExpertBytes] = {}
    # As expert_schemes reads them: gate and up are a pair of banks only where quantized.
    is_quantized = any(f"{part}.scales" in tensors for part in GATE_UP_PARTS)
    for leaf, tensor in tensors.items():
        if not is_quantized and leaf.partition(".")[0] in GATE_UP_PARTS:
            continue
        out[module + leaf] = tensor
        if not leaf.endswith(".weight_scale_2"):
            expert_bytes[module + leaf] = stacked_slices(source + leaf, tensor)
    if not is_quantized:
        gate, up = (tensors[f"{part}.weight"] for part in GATE_UP_PARTS)
        num_experts, rows, hidden = gate.shape
        interleaved = mx.stack([gate, up], axis=2).reshape(num_experts, 2 * rows, hidden)
        out[f"{module}{STORED_GATE_UP}.weight"] = interleaved
    return out, expert_bytes


def mlx_vlm_layout(
    state: dict[str, mx.array],
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """An mlx-vlm conversion's text model and vision tower under the model's keys, with where
    each expert of its banks lies in the checkpoint."""
    out = tower_tensors(state, VISION_TOWER, VLM_TOWER_RENAMES)
    expert_bytes: dict[str, ExpertBytes] = {}
    experts: dict[int, dict[str, mx.array]] = {}
    input_norms: dict[int, dict[str, mx.array]] = {}
    controllers: dict[int, dict[str, mx.array]] = {}
    for key, tensor in state.items():
        layer = VLM_LAYER.fullmatch(key)
        if key.startswith(VISION_TOWER) or MTP.fullmatch(key) is not None:
            continue
        elif key.startswith(f"{VLM_HEAD}."):
            out[vlm_module(VLM_HEAD) + key.removeprefix(VLM_HEAD)] = tensor
        elif layer is not None:
            layer_id, leaf = int(layer.group(1)), layer.group(2)
            base = f"model.layers.{layer_id}."
            module, _, kind = leaf.rpartition(".")
            controller = CONTROLLER.fullmatch(leaf)
            if module in VLM_MODULES:
                out[f"{base}{VLM_MODULES[module]}.{kind}"] = tensor
            elif (
                module.startswith(VLM_EXPERTS) and module.removeprefix(VLM_EXPERTS) in EXPERT_PARTS
            ):
                experts.setdefault(layer_id, {})[leaf.removeprefix(VLM_EXPERTS)] = tensor
            elif controller is not None:
                name = f"{controller.group(1)}.{controller.group(2)}"
                controllers.setdefault(layer_id, {})[name] = tensor
            elif kind == "weight" and module in VLM_INPUT_NORMS:
                input_norms.setdefault(layer_id, {})[module] = tensor
            elif leaf == "post_attention_layernorm.weight":
                out[f"{base}mlp_norm.weight"] = tensor[None]
            elif leaf.endswith(".conv.weight") and module.removesuffix(".conv") in VLM_CONVS:
                taps = tensor[:, ::-1, 0].astype(mx.float32)
                out[base + VLM_CONVS[module.removesuffix(".conv")]] = taps
            elif kind == "static_weight" and module in VLM_CONVS:
                out[base + VLM_CONVS[module]] = tensor.T.astype(mx.float32)
            elif leaf == "self_attn.rel_proj":
                out[f"{base}attn.rel_proj"] = tensor.astype(mx.float32)
            elif leaf in VLM_RENAMES:
                out[base + VLM_RENAMES[leaf]] = tensor
            elif leaf == "attention_input.query":
                out[base + leaf] = tensor.reshape(-1, tensor.shape[-1])
            elif leaf == "mlp_input.query":
                out[base + leaf] = tensor[None]
            else:
                raise ValueError(f"unexpected inkling2 tensor {key}")
        elif not key.startswith(VLM_TEXT):
            raise ValueError(f"unexpected inkling2 tensor {key}")
        else:
            leaf = key.removeprefix(VLM_TEXT)
            if leaf in ("norm.weight", "final_input.query"):
                # The final mix's query and norm weight are one row each.
                out[f"model.{leaf}"] = tensor[None]
            elif leaf in ("embed_norm.weight", "message_queries"):
                out[f"model.{leaf}"] = tensor
            elif leaf.rpartition(".")[0] == "embed_tokens":
                out[f"model.{leaf}"] = tensor
            else:
                raise ValueError(f"unexpected inkling2 tensor {key}")
    for layer_id, tensors in experts.items():
        source = f"{VLM_TEXT}layers.{layer_id}.{VLM_EXPERTS}"
        banks, slices = vlm_expert_tensors(layer_id, source, tensors)
        out.update(banks)
        expert_bytes.update(slices)
    for layer_id, norms in input_norms.items():
        stacked = mx.stack([norms[name] for name in VLM_INPUT_NORMS if name in norms])
        out[f"model.layers.{layer_id}.input_norm.weight"] = stacked
    for layer_id, tensors in controllers.items():
        out.update(gate_tensors(layer_id, tensors))
    return out, expert_bytes


def mlx_lm_layout(
    state: dict[str, mx.array],
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """An mlx-lm conversion's text model and vision tower under the model's keys, with where
    each expert of its banks lies in the checkpoint: the experts aside, mlx_vlm_layout's
    reading of its tensors under an mlx-vlm conversion's names."""
    as_vlm: dict[str, mx.array] = {}
    experts: dict[str, mx.array] = {}
    expert_bytes: dict[str, ExpertBytes] = {}
    for key, tensor in state.items():
        expert = LM_EXPERT.fullmatch(key)
        if expert is None:
            as_vlm[renamed(key, LM_RENAMES)] = tensor
        else:
            layer_id, projection, leaf = expert.groups()
            name = f"model.layers.{layer_id}.mlp.switch_mlp.{projection}.{leaf}"
            keep_expert(name, key, tensor, experts, expert_bytes)
    out, _ = mlx_vlm_layout(as_vlm)
    return {**out, **experts}, expert_bytes


def oq_modules(name: str) -> tuple[str, ...]:
    """The model's modules a module of an oQ conversion holds, as its quantization section
    names it; any other name as it is."""
    layer = OQ_LAYER.fullmatch(name)
    if name in OQ_TOP_MODULES:
        return (OQ_TOP_MODULES[name],)
    elif layer is None:
        return (name,)
    base, leaf = f"model.layers.{layer.group(1)}.", layer.group(2)
    expert = OQ_EXPERT.fullmatch(leaf)
    if leaf in OQ_STACKS:
        return tuple(f"{base}attn.{part}" for part in OQ_STACKS[leaf])
    elif expert is not None and expert.group(2) is None:
        return (f"{base}mlp.switch_mlp.{OQ_EXPERT_MODULES[expert.group(1)]}",)
    else:
        return (name,)


def oq_stack_rows(layer: dict[str, mx.array]) -> dict[str, int]:
    """The rows of each projection in an oQ layer's stacks, from its unstacked tensors: the
    clips are [heads, head_dim] and [heads, d_rel], a convolution's taps [key width, kernel]
    or a global layer's [kernel, key width]. A stack's last projection, when not named here,
    is the rest of its rows."""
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


def oq_gate_tensors(layer_id: int, layer: dict[str, mx.array]) -> dict[str, mx.array]:
    """An oQ loop layer's message gates as its gate modules' tensors: down [num, rank, 2 *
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


def oq_layer_tensors(
    layer_id: int, layer: dict[str, mx.array]
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """One oQ layer's tensors (by their names under the layer) under the model's keys, with
    where each expert of its banks lies in the checkpoint; the loop message queries aside."""
    base = f"model.layers.{layer_id}."
    out: dict[str, mx.array] = {}
    expert_bytes: dict[str, ExpertBytes] = {}
    norms: dict[str, mx.array] = {}
    rows = oq_stack_rows(layer)
    for leaf, tensor in layer.items():
        module, _, kind = leaf.rpartition(".")
        expert = OQ_EXPERT.fullmatch(leaf)
        if module in OQ_STACKS and kind in QUANT_LEAVES:
            start = 0
            for part in OQ_STACKS[module]:
                num_rows = rows.get(part, tensor.shape[0] - start)
                piece = tensor[start : start + num_rows]
                # The query's projections are fused into a new tensor; a view kept beside
                # them would hold the whole stack.
                out[f"{base}attn.{part}.{kind}"] = (
                    piece if part in Q_PARTS else mx.contiguous(piece)
                )
                start += num_rows
            if start != tensor.shape[0]:
                raise ValueError(f"{base}{leaf}: {tensor.shape[0]} rows, not {start}")
        elif expert is not None and expert.group(2) is not None:
            name = f"{base}mlp.switch_mlp.{OQ_EXPERT_MODULES[expert.group(1)]}.{expert.group(2)}"
            keep_expert(name, base + leaf, tensor, out, expert_bytes)
        elif leaf in OQ_CONVS:
            out[base + leaf] = tensor[:, ::-1].astype(mx.float32)
        elif leaf in OQ_STATIC_CONVS:
            out[base + OQ_STATIC_CONVS[leaf]] = tensor.T.astype(mx.float32)
        elif leaf == "attn.rel_proj":
            out[base + leaf] = tensor.astype(mx.float32)
        elif leaf in OQ_RENAMES:
            out[base + OQ_RENAMES[leaf]] = tensor
        elif leaf in OQ_KEPT:
            out[base + leaf] = tensor[None] if leaf == "mlp_norm.weight" else tensor
        elif kind == "weight" and module in INPUT_NORMS:
            norms[module] = tensor
        elif leaf not in OQ_LOOP_LEAVES:
            raise ValueError(f"unexpected inkling2 tensor {base}{leaf}")
    out[f"{base}input_norm.weight"] = mx.stack(
        [norms[name] for name in INPUT_NORMS if name in norms]
    )
    if "loop_down" in layer:
        out.update(oq_gate_tensors(layer_id, layer))
    return out, expert_bytes


def oq_layout(
    state: dict[str, mx.array],
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """An oQ conversion's text model and vision tower under the model's keys, with where each
    expert of its banks lies in the checkpoint."""
    out = tower_tensors(state, VISION_TOWER)
    expert_bytes: dict[str, ExpertBytes] = {}
    layers: dict[int, dict[str, mx.array]] = {}
    for key, tensor in state.items():
        layer = OQ_LAYER.fullmatch(key)
        module, _, kind = key.rpartition(".")
        if key.startswith(VISION_TOWER) or MTP.fullmatch(key) is not None:
            continue
        elif layer is not None:
            layers.setdefault(int(layer.group(1)), {})[layer.group(2)] = tensor
        elif module in OQ_TOP_MODULES and kind in QUANT_LEAVES:
            out[f"{OQ_TOP_MODULES[module]}.{kind}"] = tensor
        elif key == "model.norm.weight":
            # The final norm weight is one row; the final mix's query is stored as one.
            out[key] = tensor[None]
        elif key in ("model.embed_norm.weight", "model.final_input.query"):
            out[key] = tensor
        else:
            raise ValueError(f"unexpected inkling2 tensor {key}")
    for layer_id, tensors in layers.items():
        layer_out, slices = oq_layer_tensors(layer_id, tensors)
        out.update(layer_out)
        expert_bytes.update(slices)
    loop_layers = sorted(i for i, tensors in layers.items() if "loop_message.query" in tensors)
    if loop_layers:
        queries = [layers[i]["loop_message.query"] for i in loop_layers]
        out["model.message_queries"] = mx.stack(queries).astype(mx.float32)
    return out, expert_bytes


def mlx_layout(
    state: dict[str, mx.array],
) -> tuple[dict[str, mx.array], dict[str, ExpertBytes]]:
    """A checkpoint in the release's layout or a conversion's (mlx-vlm, mlx-lm, oQ) under the
    model's keys, with where each expert of its banks lies in the checkpoint; one already under
    them is returned as it is."""
    if any(key.startswith(LLM) for key in state):
        return release_layout(state)
    elif any(key.startswith(VLM_TEXT) for key in state):
        return mlx_vlm_layout(state)
    elif any(key.startswith(LM_TEXT) for key in state):
        return mlx_lm_layout(state)
    elif any(OQ_EXPERTS in key for key in state):
        return oq_layout(state)
    else:
        return state, {}


def quantization(
    state: dict[str, mx.array], declared: dict[str, object] | None
) -> dict[str, object] | None:
    """The MLX quantization section of an MLX layout state: the one its config declares, each
    module under the model's names (an oQ stack is several of the model's, an mlx-lm name an
    mlx-vlm one renamed), and every float block module that one leaves out (the release
    declares none in MLX's terms, an mlx-lm conversion none of its experts), its mode read
    from how many weight bits it stores per scale; None when nothing is quantized."""
    modes: dict[int, FpBlockMode] = {
        bits * group_size: mode for mode, (bits, group_size) in FP_BLOCK_SHAPES.items()
    }
    modules: dict[str, object] = {}
    for name, value in (declared or {}).items():
        if isinstance(value, dict):
            names = [vlm_module(renamed(module, LM_RENAMES)) for module in oq_modules(name)]
            modules.update(dict.fromkeys(names, value))
    for key, scales in state.items():
        module = key.removesuffix(".scales")
        # Only the float block modes store their scales as bytes.
        if not key.endswith(".scales") or scales.dtype != mx.uint8 or module in modules:
            continue
        # mxfp4 stores 32 4-bit inputs per scale, nvfp4 16, mxfp8 32 8-bit ones; the release's
        # nvfp4 has a global scale beside them.
        bits_per_scale = state[f"{module}.weight"].shape[-1] * 32 // scales.shape[-1]
        mode = modes.get(bits_per_scale)
        if mode is None or (f"{module}.weight_scale_2" in state and mode != "nvfp4"):
            raise ValueError(f"{module}: no float block mode ({bits_per_scale} bits a scale)")
        bits, group_size = FP_BLOCK_SHAPES[mode]
        modules[module] = {"bits": bits, "group_size": group_size, "mode": mode}
    if declared is not None:
        return {**{k: v for k, v in declared.items() if not isinstance(v, dict)}, **modules}
    elif not modules:
        return None
    else:
        bits, group_size = FP_BLOCK_SHAPES["nvfp4"]
        return {"bits": bits, "group_size": group_size, "mode": "nvfp4", **modules}


def weight_rules(model_config: ModelConfig) -> WeightRules:
    return WeightRules(
        segments=(("switch_mlp", "experts"),),
        drops=() if model_config.vision_config is not None else (TOWER,),
        # Gate and up fuse where the checkpoint stores them apart (an mlx-vlm conversion).
        fuses=(FuseRule("q_proj", Q_PARTS), FuseRule(STORED_GATE_UP, GATE_UP_PARTS)),
        # The release's router is bf16; an mlx-lm or oQ conversion stores it widened to fp32.
        casts=(".mlp.gate.weight",),
        expert_segment="experts",
    )


__all__ = [
    "EXPERT_PARTS",
    "GATE_UP_PARTS",
    "Q_PARTS",
    "STORED_GATE_UP",
    "TOWER",
    "mlx_layout",
    "quantization",
    "weight_rules",
]
