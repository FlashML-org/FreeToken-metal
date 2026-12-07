"""Inkling 2 decoder: a prelude, a core of layers run num_passes times, and a coda.

Every layer input is an attention residual, a softmax mix of the block states and the
running state scored against a learned query; a layer that opens a block moves its input
into the block states. A later pass of the core restarts from the prelude's output and gates
into each layer's four inputs (query, key, value, MLP) a message mixed from the blocks the
previous pass closed and that pass's output. Both sublayer outputs pass a short causal
convolution, whose inputs for the last tokens are the visit's window state.

Port of FreeToken models/inkling2/model.py. Divergences: the batch flows through forward
explicitly; the block states are a list of arrays, an MLX array not being written in place;
a gate's two projections are stored in fp32, so each is one fp32 product; a later pass's
messages are always mixed four at a time; the final mix runs on each request's last row
only; the router's weights, renormalized in fp32 from its fp32 logits, round to the model's
dtype before the experts, which FreeToken hands them in fp32; one class serves both
architectures and builds the vision tower when the config has one (an image's rows enter
after the embedding norm, as in FreeToken's _NormedEmbedding). As in FreeToken, the experts'
inputs stay unquantized and the final logits are a product in the model's dtype cast to fp32,
where the release's quantization config names quantized activations and an fp32 product, and
under offload a layer's experts are the offload cache's, the layer the decoder layer.
"""

from __future__ import annotations

import math

import mlx.core as mx

from ftmetal.core import Batch
from ftmetal.kernel.models.inkling2.attn_res import attn_res
from ftmetal.kernel.models.inkling2.message_gate import gate_combine, gate_inputs
from ftmetal.kernel.models.inkling2.short_conv import EPI_RESIDUAL, short_conv
from ftmetal.kernel.moe.moe_topk import moe_topk
from ftmetal.layers.base import BaseOP
from ftmetal.layers.embedding import Embedding
from ftmetal.layers.linear import Linear
from ftmetal.layers.moe import MoELayer, OffloadMoELayer
from ftmetal.layers.norm import RMSNorm
from ftmetal.layers.quantization.moe import ExpertSchemes
from ftmetal.mm.item import MMItem
from ftmetal.models.blocks import BaseLLMModel, embed_input_ids
from ftmetal.models.config import ModelConfig, scheme_of, schemes_of
from ftmetal.models.inkling2.attention import Inkling2Attention
from ftmetal.models.inkling2.config import Inkling2Args, parse_args
from ftmetal.models.inkling2.state import conv_state
from ftmetal.models.inkling2.vision import Inkling2VisionModel, parse_vision_config
from ftmetal.models.inkling2.weight import GATE_UP_PARTS, STORED_GATE_UP

ATTENTION_RESIDUAL_EPS = 1e-6
ROUTE_EPS = 1e-20
# A loop layer's message rows: the first three gate its query, key and value inputs, the last
# its MLP input.
NUM_ATTENTION_GATES = 3


def row_set(x: mx.array, index: int) -> mx.array:
    """x[index] as a view of x: MLX gathers an integer index."""
    return x[index : index + 1].reshape(x.shape[1:])


class Inkling2MessageGates(BaseOP):
    """num message gates side by side: (1 - tanh(F z)) * x + tanh(G z) * m with z =
    down([rmsnorm(x), rmsnorm(m)]), how much of a loop layer's input a later pass forgets and
    how much of the previous pass's message it adds. down is [num, rank, 2 * hidden]; up [num,
    rank, 2 * hidden] is [F; G] transposed. One token's product with a matrix stored by its
    output rows is MLX's fast matrix-vector kernel, with one stored by its input rows the slow
    transposed one, which down's 2 * hidden inputs make three times slower than the whole
    gate."""

    def __init__(self, args: Inkling2Args, num: int) -> None:
        super().__init__()
        hidden, rank = args.hidden_size, args.gate_rank
        self.eps = args.rms_norm_eps
        self.down = mx.zeros((num, rank, 2 * hidden), dtype=mx.float32)
        self.up = mx.zeros((num, rank, 2 * hidden), dtype=mx.float32)

    def forward(
        self, x: mx.array, m: mx.array, norm_weight: mx.array, out_dtype: mx.Dtype
    ) -> mx.array:
        """m [num, T, hidden] and x that or [1, T, hidden], in fp32; the gated rows under the
        RMS norm of norm_weight [num, hidden] or [1, hidden], in out_dtype."""
        forget_gain = (gate_inputs(x, m, self.eps) @ self.down.swapaxes(-1, -2)) @ self.up
        return gate_combine(
            forget_gain, x, m, norm_weight=norm_weight, norm_eps=self.eps, out_dtype=out_dtype
        )


def expert_schemes(config: ModelConfig, module: str) -> ExpertSchemes:
    """The schemes of a layer's experts under its checkpoint module: the release's one gate|up
    bank of interleaved rows, or the halves of a conversion that quantizes gate and up apart."""
    down = scheme_of(config, f"{module}.down_proj")
    gate, up = schemes_of(config, module, GATE_UP_PARTS)
    if gate is None and up is None:
        gate_up = scheme_of(config, f"{module}.{STORED_GATE_UP}")
        return ExpertSchemes(gate_up, gate_up, down, is_gate_up_interleaved=True)
    else:
        return ExpertSchemes(gate, up, down, is_gate_up_apart=config.is_expert_gate_up_apart)


class Inkling2MoE(BaseOP):
    """An fp32 sigmoid router whose bias only selects: the chosen scores, renormalized and
    scaled, weight softcapped SwiGLU experts."""

    def __init__(
        self,
        config: ModelConfig,
        args: Inkling2Args,
        layer_id: int,
        *,
        prefix: str,
        dtype: mx.Dtype,
    ) -> None:
        super().__init__()
        self.top_k = args.top_k
        self.route_scale = args.route_scale
        self.gate = Linear(args.hidden_size, args.num_experts, dtype=dtype, out_dtype=mx.float32)
        self.router_bias = mx.zeros((args.num_experts,), dtype=mx.float32)
        shape = (args.num_experts, args.top_k, args.hidden_size, args.moe_intermediate_size)
        schemes = expert_schemes(config, f"{prefix}.switch_mlp")
        softcaps = (args.gate_softcap, args.up_softcap)
        self.experts: MoELayer
        if config.moe_strategy == "offload":
            # The cache's layer is the decoder layer: a loop layer's visits share its slots.
            self.experts = OffloadMoELayer(
                layer_id,
                *shape,
                schemes=schemes,
                activation="softcap_silu",
                softcaps=softcaps,
                dtype=dtype,
            )
        else:
            self.experts = MoELayer(
                *shape, schemes=schemes, activation="softcap_silu", softcaps=softcaps, dtype=dtype
            )

    def forward(self, x: mx.array) -> mx.array:
        chosen, routed = moe_topk(
            self.gate.forward(x),
            self.top_k,
            True,
            sigmoid=True,
            selection_bias=self.router_bias,
            norm_eps=ROUTE_EPS,
            weight_scale=self.route_scale,
            weight_dtype=x.dtype,
        )
        return self.experts.forward(x, routed, chosen)


class Inkling2DecoderLayer(BaseOP):
    """One decoder layer; a loop layer runs once per pass, each visit on its own K/V and
    convolution state.

        a = attn_res(blocks + [x], attention_input)    (layer 0: a = x)
        q / k / v inputs = norm(a), or per input norm(gate(a, message)) on a later pass
        h = attn_sconv(attention(...));  r = h if the layer opens a block else x + h
        y = mlp_sconv(moe(mlp_norm([gate](attn_res(blocks + [r], mlp_input)))));  out = r + y

    A window layer mixes one attention input under one norm, a global layer one per q / k / v
    input, each under its own (input_norm stacks them).
    """

    def __init__(
        self,
        config: ModelConfig,
        args: Inkling2Args,
        layer_id: int,
        *,
        prefix: str,
        dtype: mx.Dtype,
    ) -> None:
        """prefix: the layer's checkpoint module path."""
        super().__init__()
        self.layer_id = layer_id
        self.is_boundary = args.is_block_boundary(layer_id)
        self.eps = args.rms_norm_eps
        hidden = args.hidden_size
        num_inputs = 1 if args.is_swa(layer_id) else NUM_ATTENTION_GATES
        if layer_id > 0:
            self.attention_input = {"query": mx.zeros((num_inputs, hidden), dtype=mx.float32)}
        self.mlp_input = {"query": mx.zeros((1, hidden), dtype=mx.float32)}
        self.input_norm = {"weight": mx.ones((num_inputs, hidden), dtype=dtype)}
        self.mlp_norm = {"weight": mx.ones((1, hidden), dtype=dtype)}
        self.attn = Inkling2Attention(config, args, layer_id, prefix=f"{prefix}.attn", dtype=dtype)
        # The sublayer outputs' convolution taps, by backward lag.
        self.attn_conv = mx.zeros((hidden, args.conv_kernel), dtype=mx.float32)
        self.mlp_conv = mx.zeros((hidden, args.conv_kernel), dtype=mx.float32)
        self.conv_scale = 1.0 / math.sqrt(args.conv_kernel + 1)
        self.mlp = Inkling2MoE(config, args, layer_id, prefix=f"{prefix}.mlp", dtype=dtype)
        if args.is_loop(layer_id):
            self.attn_gates = Inkling2MessageGates(args, NUM_ATTENTION_GATES)
            self.mlp_gate = Inkling2MessageGates(args, 1)

    def attention_inputs(
        self, x: mx.array, blocks: list[mx.array], messages: mx.array | None
    ) -> tuple[mx.array, mx.array, mx.array]:
        """The normed query, key and value inputs, in x's dtype."""
        weight = self.input_norm["weight"]
        if self.layer_id == 0:
            normed = mx.fast.rms_norm(x, weight.reshape(-1), self.eps)
            return normed, normed, normed
        query = self.attention_input["query"]
        if messages is None:
            mixes = attn_res(
                blocks,
                x,
                query,
                eps=ATTENTION_RESIDUAL_EPS,
                norm_weight=weight,
                norm_eps=self.eps,
                out_dtype=x.dtype,
            )
        else:
            mixed = attn_res(blocks, x, query, eps=ATTENTION_RESIDUAL_EPS)
            gated = messages[:NUM_ATTENTION_GATES]
            mixes = self.attn_gates.forward(mixed, gated, weight, x.dtype)
        if mixes.shape[0] == 1:
            mixed = row_set(mixes, 0)
            return mixed, mixed, mixed
        else:
            return row_set(mixes, 0), row_set(mixes, 1), row_set(mixes, 2)

    def forward(
        self,
        x: mx.array,
        blocks: list[mx.array],
        messages: mx.array | None,
        visit: int,
        batch: Batch,
    ) -> mx.array:
        """x [T, hidden]; blocks: the block states so far, which a layer that opens a block
        appends its input to; messages: fp32 [4, T, hidden] on a later pass of the loop."""
        xq, xk, xv = self.attention_inputs(x, blocks, messages)
        attended = self.attn.forward(xq, xk, xv, visit, batch)
        h = short_conv(
            attended,
            self.attn_conv,
            *conv_state(attended, visit, "attn", batch),
            self.conv_scale,
        )
        # The running state the MLP reads and adds to: h alone after a block opens, else x + h.
        if self.is_boundary:
            blocks.append(x)
            residual, residual2 = h, None
        else:
            residual, residual2 = x, h
        query, weight = self.mlp_input["query"], self.mlp_norm["weight"]
        if messages is None:
            hidden_in = attn_res(
                blocks,
                residual,
                query,
                partial2=residual2,
                eps=ATTENTION_RESIDUAL_EPS,
                norm_weight=weight,
                norm_eps=self.eps,
                out_dtype=x.dtype,
            )
        else:
            mixed = attn_res(
                blocks, residual, query, partial2=residual2, eps=ATTENTION_RESIDUAL_EPS
            )
            gated = messages[NUM_ATTENTION_GATES:]
            hidden_in = self.mlp_gate.forward(mixed, gated, weight, x.dtype)
        expert_out = self.mlp.forward(row_set(hidden_in, 0))
        return short_conv(
            expert_out,
            self.mlp_conv,
            *conv_state(expert_out, visit, "mlp", batch),
            self.conv_scale,
            epilogue=EPI_RESIDUAL,
            residual=residual,
            residual2=residual2,
        )


class Inkling2Model(BaseOP):
    def __init__(self, config: ModelConfig, args: Inkling2Args, *, dtype: mx.Dtype) -> None:
        super().__init__()
        self.args = args
        hidden = args.hidden_size
        self.embed_tokens = Embedding(
            args.vocab_size, hidden, scheme=scheme_of(config, "model.embed_tokens"), dtype=dtype
        )
        self.embed_norm = RMSNorm(hidden, eps=args.rms_norm_eps, dtype=dtype)
        self.layers = [
            Inkling2DecoderLayer(
                config, args, layer_id, prefix=f"model.layers.{layer_id}", dtype=dtype
            )
            for layer_id in range(args.num_layers)
        ]
        # Per loop layer, the message queries of its query, key, value and MLP inputs.
        self.message_queries = mx.zeros((args.num_loop_layers, 4, hidden), dtype=mx.float32)
        self.final_input = {"query": mx.zeros((1, hidden), dtype=mx.float32)}
        self.norm = {"weight": mx.ones((1, hidden), dtype=dtype)}

    def forward(self, batch: Batch) -> tuple[mx.array, list[mx.array]]:
        """The last layer's output and the block states, for the final mix."""
        args = self.args
        x = embed_input_ids(self.embed_tokens, batch, norm=self.embed_norm)
        blocks: list[mx.array] = []
        prelude, prelude_blocks = x, blocks
        # What a later pass's messages mix: the blocks the previous pass closed, and its output.
        previous: tuple[list[mx.array], mx.array] | None = None
        for visit, layer_id in enumerate(args.visit_layers()):
            if layer_id == args.loop_start:
                if visit == args.loop_start:
                    prelude, prelude_blocks = x, list(blocks)
                else:
                    # The first block the core appends is the prelude's output.
                    previous = (blocks[len(prelude_blocks) + 1 :], x)
                    x, blocks = prelude, list(prelude_blocks)
            messages = None
            if previous is not None and args.is_loop(layer_id):
                queries = row_set(self.message_queries, layer_id - args.loop_start)
                messages = attn_res(*previous, queries, eps=ATTENTION_RESIDUAL_EPS)
            x = self.layers[layer_id].forward(x, blocks, messages, visit, batch)
        return x, blocks


class Inkling2LoopForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig, *, dtype: mx.Dtype = mx.bfloat16) -> None:
        super().__init__()
        assert config.text_config is not None, "inkling2 reads its text section"
        args = parse_args(config.text_config)
        self.unpadded_vocab_size = args.unpadded_vocab_size
        self.softcap = args.final_logit_softcap
        self.eps = args.rms_norm_eps
        self.model = Inkling2Model(config, args, dtype=dtype)
        # The stored table's rows; the logits keep the real tokens'.
        self.lm_head = Linear(
            args.hidden_size, args.vocab_size, scheme=scheme_of(config, "lm_head"), dtype=dtype
        )
        if config.vision_config is not None:
            vision = parse_vision_config(config.vision_config)
            self.visual = Inkling2VisionModel(vision, args.hidden_size, dtype=dtype)

    def forward(self, batch: Batch) -> mx.array:
        x, blocks = self.model.forward(batch)
        if batch.is_prefill:
            metadata = next(iter(batch.attn_metadata.values()))
            last = metadata.get_last_indices(batch.size)
            x, blocks = x[last], [block[last] for block in blocks]
        hidden = attn_res(
            blocks,
            x,
            self.model.final_input["query"],
            eps=ATTENTION_RESIDUAL_EPS,
            norm_weight=self.model.norm["weight"],
            norm_eps=self.eps,
            out_dtype=x.dtype,
        )
        logits = self.lm_head.forward(row_set(hidden, 0))[:, : self.unpadded_vocab_size]
        logits = logits.astype(mx.float32)
        return mx.tanh(logits / self.softcap) * self.softcap

    def encode(self, item: MMItem) -> mx.array:
        """[item.num_tokens, hidden] text-space embeddings of one image."""
        assert item.feature is not None and item.grid_thw is not None
        _, rows, cols = item.grid_thw
        return self.visual.forward(mx.array(item.feature), rows, cols)


__all__ = [
    "Inkling2DecoderLayer",
    "Inkling2LoopForCausalLM",
    "Inkling2MessageGates",
    "Inkling2Model",
    "Inkling2MoE",
]
