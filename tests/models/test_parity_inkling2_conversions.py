"""A conversion of a tiny Inkling 2 (mlx-vlm's, mlx-lm's, oMLX oQ's) against the release's
layout and the reference.

Each converter keeps the release's tensors under its own names (tiny_inkling2_mlx_vlm and
tiny_inkling2_conversions write them as the converters do): mlx-vlm an expert's gate and up as
two tensors, mlx-lm and oQ the release's interleaved rows, oQ the projections that share an
input stacked; quantizing, they store the attention projections, the tap projections, the
embedding and the unembedding in affine quantization, and oQ also the experts the release
keeps in mxfp8. Under the model's keys a conversion must give the release layout's tensors,
bit for bit, and where each expert of its banks lies in the file; served, an unquantized one
must give the release layout's logits exactly, and a quantized one the reference's on its
dequantized weights, token for token in greedy decode: the experts in the float blocks a
conversion keeps or in affine, the dense weights at 4 and 8 bits, and the query projection at
other bits than the projections it fuses with, which then run apart. In bf16, the dtype
served, a replayed decode must give the eager decode's tokens. The multi-token prediction head
some conversions copy beside the weights is left out, and a tensor of no known name refused.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mlx.core as mx
import numpy as np
import pytest

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.layers.moe import MoELayer
from ftmetal.models.inkling2.model import Inkling2LoopForCausalLM
from ftmetal.models.inkling2.weight import (
    EXPERT_PARTS,
    Q_PARTS,
    STORED_GATE_UP,
    mlx_layout,
    quantization,
    vlm_expert_tensors,
)
from ftmetal.scheduler.scheduler import Scheduler
from tiny_inkling2_conversions import CONVERTERS, EXPERT_MODULES, quantized_conversion
from tiny_inkling2_conversions import save_conversion as save_state
from tiny_inkling2_mlx_vlm import TEXT, converted, quantized_dense, save_conversion
from tiny_inkling2_model import (
    EOS_TOKEN_ID,
    MXFP8_LAYERS,
    float_block_experts,
    random_tower_weights,
    random_weights,
    reference_greedy,
    release_dtypes,
    save_checkpoint,
)

LOGITS_TOLERANCE = 2e-4
# The quantized matmuls dequantize as the reference does but sum in another order.
QUANTIZED_LOGITS_TOLERANCE = 2e-3
STEPS = 8
NUM_LAYERS = 8
EXPERTS = "mlp.switch_mlp."
Layout = Literal["mlx-vlm", "mlx-lm", "oq"]


@dataclass(frozen=True)
class Case:
    name: str
    layout: Layout = "mlx-vlm"
    # The experts in the release's float blocks, which a conversion keeps.
    is_float_block: bool = True
    # The affine bits of what a converter quantizes beside the experts; None: unquantized.
    dense_bits: int | None = None
    # The query projection's bits, when not those of the projections it fuses with.
    query_bits: int | None = None
    # The affine bits of the experts the release keeps in mxfp8 (oQ quantizes them again);
    # None: as the release stores them.
    expert_bits: int | None = None

    def bits(self, module: str) -> int:
        assert self.dense_bits is not None
        is_query = module.endswith("self_attn.q_proj") and self.query_bits is not None
        return self.query_bits if is_query and self.query_bits is not None else self.dense_bits


CASES = [
    Case("unquantized", is_float_block=False),
    Case("float-block-experts"),
    Case("affine-4", dense_bits=4),
    Case("unquantized-experts-affine-4", is_float_block=False, dense_bits=4),
    Case("query-projection-in-other-bits", dense_bits=4, query_bits=8),
    Case("mlx-lm-unquantized", "mlx-lm", is_float_block=False),
    # No quantization section at all: the experts' modes are read from their shapes.
    Case("mlx-lm-float-block-experts", "mlx-lm"),
    # The section is affine at the top and names no module (mlx-community's 4-bit).
    Case("mlx-lm-affine-4", "mlx-lm", dense_bits=4),
    # Every dense module named, the query projection at 8 bits (an OptiQ conversion).
    Case("mlx-lm-query-projection-in-other-bits", "mlx-lm", dense_bits=4, query_bits=8),
    Case("oq-unquantized", "oq", is_float_block=False),
    # oQ4e: the stacks at 8 bits, the mxfp8 layers' experts in affine at the top's 4.
    Case("oq-affine-8-affine-experts", "oq", dense_bits=8, expert_bits=4),
]


def build_conversion(
    case: Case, weights: dict[str, mx.array], path: Path, is_bf16: bool = False
) -> dict[str, mx.array]:
    """Write the case's conversion of weights to path, of the release's bf16 tensors when
    is_bf16 (an mlx-lm or oQ one); the release tensors a reference of it runs: every quantized
    weight dequantized."""
    stored, plain = float_block_experts(weights) if case.is_float_block else (weights, weights)
    if case.layout == "mlx-vlm":
        if case.dense_bits is None:
            state, reference = converted(stored), plain
        else:
            state, _ = quantized_dense(stored, case.bits)
            _, reference = quantized_dense(plain, case.bits)
        save_conversion(state, path, bits=lambda module: case.bits(module))
    else:
        state, section, reference = quantized_conversion(
            case.layout,
            stored,
            plain,
            dense_bits=case.dense_bits,
            query_bits=case.query_bits,
            expert_bits=case.expert_bits,
            is_bf16=is_bf16,
        )
        save_state(state, path, section)
    return reference


def make_scheduler(
    path: Path, command_graph: bool = True, dtype: mx.Dtype = mx.float32
) -> Scheduler:
    config = EngineConfig(
        model_path=str(path),
        dtype=dtype,
        max_running_req=2,
        num_page_override=128,
        max_extend_tokens_override=16,
        command_graph=command_graph,
    )
    return Scheduler(config, eos_token_ids={EOS_TOKEN_ID})


def random_prompt(seed: int, length: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return [int(token) for token in rng.integers(1, EOS_TOKEN_ID, size=length)]


def prefill_logits(scheduler: Scheduler, prompt: list[int]) -> mx.array:
    """The logits after the prompt, one chunk."""
    scheduler.add_request(0, np.array(prompt, dtype=np.int32), SamplingParams(max_tokens=1))
    forward_input = scheduler.schedule_next_batch()
    assert forward_input is not None
    logits = scheduler.engine.model.forward(forward_input.batch)[0]
    mx.eval(logits)
    return logits


def generate(scheduler: Scheduler, prompt: list[int]) -> list[int]:
    params = SamplingParams(temperature=0.0, max_tokens=STEPS, ignore_eos=True)
    scheduler.add_request(0, np.array(prompt, dtype=np.int32), params)
    events = scheduler.run_until_idle()
    scheduler.cache_manager.check_integrity()
    return [event.token for event in events]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_conversion_matches_reference(tmp_path: Path, case: Case) -> None:
    weights = random_weights(seed=31)
    reference = build_conversion(case, weights, tmp_path)
    # One chunk, across the window.
    prompt = random_prompt(9, 15)
    expected_logits, expected = reference_greedy(reference, prompt, STEPS)

    scheduler = make_scheduler(tmp_path)
    logits = prefill_logits(scheduler, prompt)
    is_quantized = case.is_float_block or case.dense_bits is not None
    stored = float_block_experts(weights)[0] if case.is_float_block else weights
    tolerance = QUANTIZED_LOGITS_TOLERANCE if is_quantized else LOGITS_TOLERANCE
    assert mx.allclose(logits, expected_logits[-1], atol=tolerance, rtol=tolerance)
    assert generate(make_scheduler(tmp_path), prompt) == expected
    assert len(set(expected)) > 1, "a token stream too flat to tell paths apart"

    model = scheduler.engine.model
    assert isinstance(model, Inkling2LoopForCausalLM)
    layer = model.model.layers[1]
    # Projections in one scheme fuse; the query projection in its own runs beside the others.
    assert layer.attn.q_proj.part_names == (Q_PARTS if case.query_bits is not None else ())
    experts = layer.mlp.experts
    assert isinstance(experts, MoELayer)
    # Quantized, an mlx-vlm conversion's gate and up are halves; every other bank keeps the
    # release's rows.
    schemes = experts.quant_method.cfg.schemes
    is_halves = case.layout == "mlx-vlm" and case.is_float_block
    assert schemes.is_gate_up_interleaved == (not is_halves)
    if case.dense_bits is None:
        release = tmp_path / "release"
        release.mkdir()
        save_checkpoint(stored, release)
        release_logits = prefill_logits(make_scheduler(release), prompt)
        if is_halves:
            # The same expert rows in another order of the bank.
            assert mx.allclose(logits, release_logits, atol=1e-5, rtol=1e-5)
        else:
            assert mx.array_equal(logits, release_logits)


@pytest.mark.parametrize("is_float_block", [False, True], ids=["unquantized", "float-blocks"])
def test_layout_gives_the_release_layouts_tensors(is_float_block: bool) -> None:
    weights = random_weights(seed=32) | random_tower_weights(seed=32)
    if is_float_block:
        weights, _ = float_block_experts(weights)
    expected, _ = mlx_layout(weights)
    state, expert_bytes = mlx_layout(converted(weights))
    # Quantized gate and up stay two tensors, which the weight rules fuse into halves.
    apart = {key for key in state if f"{EXPERTS}gate_proj." in key or f"{EXPERTS}up_proj." in key}
    assert bool(apart) == is_float_block
    interleaved = {key for key in expected if ".gate_up_proj." in key} if apart else set[str]()
    assert set(state) - apart == set(expected) - interleaved
    for key in set(state) - apart:
        assert state[key].dtype == expected[key].dtype, key
        assert mx.array_equal(state[key], expected[key]), key
    assert any(key.startswith("visual.") for key in state)

    stored: set[str] = set()
    for layer_id in range(NUM_LAYERS):
        module = f"model.layers.{layer_id}.{EXPERTS}"
        leaves = ["weight", "scales"] if is_float_block else ["weight"]
        parts = EXPERT_PARTS if is_float_block else ("down_proj",)
        stored |= {f"{module}{part}.{leaf}" for part in parts for leaf in leaves}
        if not is_float_block:
            continue
        # Row 2i of the release's bank is gate row i, row 2i + 1 up row i.
        for leaf in leaves:
            rows = expected[f"{module}gate_up_proj.{leaf}"]
            assert mx.array_equal(state[f"{module}gate_proj.{leaf}"], rows[:, 0::2])
            assert mx.array_equal(state[f"{module}up_proj.{leaf}"], rows[:, 1::2])
        if layer_id not in MXFP8_LAYERS:
            scale = expected[f"{module}gate_up_proj.weight_scale_2"]
            for part in ("gate_proj", "up_proj"):
                assert mx.array_equal(state[f"{module}{part}.weight_scale_2"], scale)
    # Every stored expert tensor is one byte range per expert of the conversion's tensor.
    assert set(expert_bytes) == stored
    for key, slices in expert_bytes.items():
        source = TEXT + key.removeprefix("model.")
        assert set(slices.names) == {source} and slices.nbytes * 8 == state[key].nbytes


@pytest.mark.parametrize("layout", ["mlx-lm", "oq"])
@pytest.mark.parametrize("is_float_block", [False, True], ids=["unquantized", "float-blocks"])
def test_interleaved_layouts_give_the_release_layouts_tensors(
    layout: Layout, is_float_block: bool
) -> None:
    weights = random_weights(seed=32) | random_tower_weights(seed=32)
    if is_float_block:
        weights, _ = float_block_experts(weights)
    expected, _ = mlx_layout(weights)
    state, expert_bytes = mlx_layout(CONVERTERS[layout](weights))
    # The experts stay the release's interleaved bank, so every tensor is the release's.
    assert set(state) == set(expected)
    for key in state:
        assert state[key].dtype == expected[key].dtype, key
        assert mx.array_equal(state[key], expected[key]), key
    assert any(key.startswith("visual.") for key in state)

    # Every stored expert tensor is one byte range per expert of the conversion's tensor.
    prefix, projections = EXPERT_MODULES[layout]
    sources = {
        f"model.layers.{layer_id}.{EXPERTS}{module}.{leaf}": (
            f"{prefix.format(layer_id)}{projection}.{leaf}"
        )
        for layer_id in range(NUM_LAYERS)
        for module, projection in zip(("gate_up_proj", "down_proj"), projections, strict=True)
        for leaf in (["weight", "scales"] if is_float_block else ["weight"])
    }
    assert set(expert_bytes) == set(sources)
    for key, slices in expert_bytes.items():
        assert set(slices.names) == {sources[key]} and slices.nbytes * 8 == state[key].nbytes


@pytest.mark.parametrize("layout", ["mlx-vlm", "oq"])
def test_bf16_replayed_decode_matches_eager_decode(tmp_path: Path, layout: Layout) -> None:
    weights = random_weights(seed=33)
    if layout == "mlx-vlm":
        state, _ = quantized_dense(release_dtypes(weights), lambda module: 4)
        assert state[f"{TEXT}embed_tokens.scales"].dtype == mx.bfloat16
        save_conversion(state, tmp_path)
    else:
        # The router widened to fp32, the stacks and the last layers' experts in affine.
        case = Case("oq", "oq", dense_bits=8, expert_bits=4)
        build_conversion(case, weights, tmp_path, is_bf16=True)
    # Across the window in prefill and in decode, a chunk seam on the way.
    prompt = random_prompt(23, 23)
    runs = [
        generate(make_scheduler(tmp_path, command_graph, mx.bfloat16), prompt)
        for command_graph in (True, False)
    ]
    assert runs[0] == runs[1] and len(set(runs[0])) > 1


# Tensors of the prediction head, under the names its file and an early conversion give them.
HEAD_TENSORS = (
    "fuse_weight",
    "mask_embed",
    "norm.weight",
    "layers.0.mlp.gate_proj.weight",
    "markov_head.hidden_out.bias",
    "mtp.layers.0.mlp.gate_proj.weight",
    "model.mtp.norm.weight",
)
# A tensor of no known name in each layout, and the name it is refused under (an mlx-lm
# conversion's is read under an mlx-vlm conversion's names).
UNKNOWN_TENSORS = {
    # A layer's tensor of no known name keeps it, for the load to refuse.
    "release": {
        "model.llm.pooler.weight": None,
        "model.audio.proj.weight": None,
        "model.visual.head.weight": None,
    },
    "mlx-vlm": {
        "language_model.model.layers.0.self_attn.x_proj.weight": None,
        "language_model.model.layers.0.mlp.switch_mlp.shared_proj.weight": None,
        "language_model.model.pooler.weight": None,
        "audio_tower.proj.weight": None,
        "vision_tower.layers.0.self_attn.x_proj.weight": None,
        "vision_tower.head.weight": None,
        # The release's name of a tensor the conversion already holds under its own.
        "vision_tower.layers.0.ln_1.weight": None,
        # A module's name without its leaf, and a leaf its module does not have.
        "language_model.model.layers.0.attn_sconv": None,
        "vision_tower.layers.0.ls_1.weight": None,
    },
    "mlx-lm": {
        "model.language_model.layers.0.self_attn.x_proj.weight": (
            "language_model.model.layers.0.self_attn.x_proj.weight"
        ),
    },
    "oq": {
        "model.layers.0.attn.x_proj.weight": None,
        "model.pooler.weight": None,
        "vision_tower.backbone.layers.0.self_attn.x_proj.weight": None,
        "vision_tower.backbone.layers.0.self_attn.q_proj.gamma": None,
        "vision_tower.head.weight": None,
    },
}


@pytest.mark.parametrize("layout", ["release", "mlx-vlm", "mlx-lm", "oq"])
def test_the_prediction_head_is_left_out_and_unknown_tensors_refused(
    layout: Layout | Literal["release"],
) -> None:
    weights = random_weights(seed=34) | random_tower_weights(seed=34)
    if layout == "release":
        state = weights
    else:
        state = converted(weights) if layout == "mlx-vlm" else CONVERTERS[layout](weights)
    expected, _ = mlx_layout(state)
    with_head, _ = mlx_layout(state | {name: mx.zeros((2,)) for name in HEAD_TENSORS})
    assert set(with_head) == set(expected)
    for name, refused in UNKNOWN_TENSORS[layout].items():
        message = rf"unexpected inkling2 (vision )?tensor {re.escape(refused or name)}$"
        with pytest.raises(ValueError, match=message):
            mlx_layout(state | {name: mx.zeros((2,))})


def test_a_release_layers_unknown_tensor_keeps_its_name_for_the_load_to_refuse() -> None:
    weights = random_weights(seed=34)
    unknown = (
        "layers.0.attn_sconv.bias",
        "layers.0.controllers.q.down_weight",
        "layers.0.attn_norm",
    )
    expected, _ = mlx_layout(weights)
    state, _ = mlx_layout(weights | {f"model.llm.{name}": mx.zeros((2,)) for name in unknown})
    assert set(state) - set(expected) == {f"model.{name}" for name in unknown}


def test_unquantized_gate_and_up_beside_a_quantized_down_are_interleaved() -> None:
    """As the model reads a layer whose gate and up name no scheme: interleaved rows."""
    gate, up = mx.arange(12.0).reshape(2, 3, 2), -mx.arange(12.0).reshape(2, 3, 2)
    tensors = {
        "gate_proj.weight": gate,
        "up_proj.weight": up,
        "down_proj.weight": mx.zeros((2, 2, 1), dtype=mx.uint32),
        "down_proj.scales": mx.zeros((2, 2, 1)),
        "down_proj.biases": mx.zeros((2, 2, 1)),
    }
    out, _ = vlm_expert_tensors(0, "language_model.model.layers.0.mlp.switch_mlp.", tensors)
    module = "model.layers.0.mlp.switch_mlp."
    assert set(out) == {f"{module}{STORED_GATE_UP}.weight"} | {
        f"{module}down_proj.{leaf}" for leaf in ("weight", "scales", "biases")
    }
    interleaved = out[f"{module}{STORED_GATE_UP}.weight"]
    assert mx.array_equal(interleaved[:, 0::2], gate) and mx.array_equal(interleaved[:, 1::2], up)


def test_an_unnamed_float_block_modules_mode_is_read_from_its_shape() -> None:
    """A section that names no module (a uniform conversion's): a module with byte scales is
    in the float block mode that stores its weight bits per scale."""

    def module(name: str, bits: int, group_size: int) -> dict[str, mx.array]:
        return {
            f"{name}.weight": mx.zeros((2, 64 * bits // 32), dtype=mx.uint32),
            f"{name}.scales": mx.zeros((2, 64 // group_size), dtype=mx.uint8),
        }

    state = module("a", 4, 32) | module("b", 4, 16) | module("c", 8, 32)
    section = quantization(state, {"bits": 4, "group_size": 32, "mode": "mxfp4"})
    assert section == {
        "bits": 4,
        "group_size": 32,
        "mode": "mxfp4",
        "a": {"bits": 4, "group_size": 32, "mode": "mxfp4"},
        "b": {"bits": 4, "group_size": 16, "mode": "nvfp4"},
        "c": {"bits": 8, "group_size": 32, "mode": "mxfp8"},
    }
    # A global scale is the release's nvfp4's alone.
    with pytest.raises(ValueError, match="c: no float block mode"):
        quantization(state | {"c.weight_scale_2": mx.ones((2, 1))}, None)
    with pytest.raises(ValueError, match="d: no float block mode"):
        quantization(module("d", 8, 64), None)
