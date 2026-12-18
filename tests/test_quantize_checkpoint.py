"""tools/quantize_checkpoint.py: HF-layout Qwen3.5 MoE checkpoint -> MLX affine checkpoint."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.scheduler.scheduler import Scheduler
from tiny_model import build_reference, hf_layout_weights, save_hf_checkpoint

TOOL = Path(__file__).resolve().parent.parent / "tools" / "quantize_checkpoint.py"
spec = importlib.util.spec_from_file_location("quantize_checkpoint", TOOL)
assert spec is not None and spec.loader is not None
quantize_checkpoint_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quantize_checkpoint_mod)


def test_quantize_checkpoint_tiny_serves(tmp_path: Path) -> None:
    model = build_reference(seed=3)
    weights = {key: value.astype(mx.bfloat16) for key, value in tree_flatten(model.parameters())}
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    save_hf_checkpoint(
        hf_layout_weights(weights, "model.language_model."),
        model,
        src,
        "Qwen3_5MoeForConditionalGeneration",
    )

    stats = quantize_checkpoint_mod.quantize_checkpoint(
        src, dst, bits=8, group_size=64
    )
    assert stats["quantized"] > 0
    config = json.loads((dst / "config.json").read_text())
    assert config["quantization"] == {"bits": 8, "group_size": 64, "mode": "affine"}
    state = mx.load(str(dst / "model.safetensors"))
    assert any(key.endswith(".scales") for key in state)

    engine_config = EngineConfig(
        model_path=str(dst),
        dtype=mx.bfloat16,
        max_running_req=1,
        page_size=4,
        attention_backend="mlx",
        max_seq_len_override=128,
        num_page_override=64,
    )
    scheduler = Scheduler(engine_config, eos_token_ids=set())
    scheduler.add_request(0, np.array([1, 2, 3, 4], dtype=np.int32), SamplingParams(max_tokens=1))
    forward_input = scheduler.schedule_next_batch()
    assert forward_input is not None
    logits = scheduler.engine.model.forward(forward_input.batch)[0]
    mx.eval(logits)
    assert logits.shape == (128,)
    assert bool(mx.all(mx.isfinite(logits)).item())
