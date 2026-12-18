"""Quantize an unquantized Qwen3.5 / Qwen3.6 MoE Hugging Face checkpoint to MLX affine.

The engine serves MLX affine checkpoints (``quantization`` in config.json, with packed
``weight`` + ``scales`` + ``biases`` tensors) through its quantized linear, embedding and MoE
paths. This tool produces one from the BF16/FP16 HF release without a separate MLX-LM install:
it quantizes the large 2-D weights (attention and GDN projections, routed experts' gate/up/down,
shared-expert gate/up, and the embedding/LM-head table) and leaves tiny routing, gating and norm
tensors in BF16.

On Qwen3.5-0.8B-MoE-A0.6B (M3 Pro, MLX 0.32.3, decode depth 2048) this turns the engine's
BF16 decode from 76.7 tok/s into 126.0 tok/s at 8-bit (+64%) or 180.8 tok/s at 4-bit (+136%);
prefill is 3-5% slower. 8-bit kept 20/20 next-token top-1 predictions vs BF16 (KL 0.011 bits);
4-bit kept 15/20 (KL 0.24 bits) -- 4-bit is a speed-first trade.

    uv run python tools/quantize_checkpoint.py /path/to/Qwen3.5-0.8B-MoE-A0.6B \
        /path/to/Qwen3.5-0.8B-MoE-A0.6B-8bit --bits 8

Only single-file ``model.safetensors`` checkpoints of the Qwen3.5/3.6 MoE HF layout are handled.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx

FAMILIES = ("Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration")
MIN_DIM = 32


def is_qwen35_moe(config: dict[str, object]) -> bool:
    """Whether config.json is a Qwen3.5/3.6 MoE HF checkpoint this tool's key layout covers."""
    architectures = config.get("architectures") or []
    if not isinstance(architectures, list):
        architectures = []
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        architectures = [*architectures, *(text_config.get("architectures") or [])]
    model_types = {config.get("model_type")}
    if isinstance(text_config, dict):
        model_types.add(text_config.get("model_type"))
    return any(a in FAMILIES for a in architectures) or "qwen3_5_moe_text" in model_types


def should_quantize(key: str, tensor: mx.array, group_size: int) -> bool:
    """Large 2-D weight arrays whose input width is a multiple of the group size.

    Anything narrower than 32 rows/columns (routers, shared-expert gates, in_proj_a/b) stays in
    the checkpoint dtype: they are tiny and routing is sensitive to their values. The 32-row
    shared-expert gate/up projections are quantized (their rows are still a multiple of the 8-row
    qmv tile).
    """
    if not key.endswith(".weight") or tensor.ndim != 2:
        return False
    if tensor.dtype not in (mx.bfloat16, mx.float16):
        return False
    out_features, in_features = tensor.shape
    return in_features >= MIN_DIM and out_features >= MIN_DIM and in_features % group_size == 0


def quantize_state(
    state: dict[str, mx.array], *, bits: int, group_size: int
) -> tuple[dict[str, mx.array], dict[str, int]]:
    """Return (new state, stats). Quantized tensors get packed ``weight`` + ``scales`` + ``biases``
    under the original key prefix."""
    out: dict[str, mx.array] = {}
    stats = {"quantized": 0, "kept": 0, "quant_bytes": 0, "kept_bytes": 0}
    seen_scales = [key for key in state if key.endswith(".scales")]
    if seen_scales:
        raise ValueError(
            f"checkpoint already has quantization scales ({seen_scales[0]}); "
            "pass an unquantized BF16/FP16 checkpoint"
        )
    for key, tensor in state.items():
        if should_quantize(key, tensor, group_size):
            packed, scales, biases = mx.quantize(
                tensor, group_size=group_size, bits=bits, mode="affine"
            )
            mx.eval(packed, scales, biases)
            prefix = key[: -len("weight")]
            out[key] = packed
            out[prefix + "scales"] = scales
            out[prefix + "biases"] = biases
            stats["quantized"] += 1
            stats["quant_bytes"] += packed.nbytes + scales.nbytes + biases.nbytes
            del tensor
        else:
            out[key] = tensor
            stats["kept"] += 1
            stats["kept_bytes"] += tensor.nbytes
    return out, stats


def quantize_checkpoint(
    src: Path, dst: Path, *, bits: int, group_size: int, force: bool = False
) -> dict[str, int]:
    src = src.resolve()
    dst = dst.resolve()
    if src == dst:
        raise ValueError("destination must differ from the source checkpoint directory")
    if not (src / "config.json").is_file() or not (src / "model.safetensors").is_file():
        raise ValueError(f"{src} is not a single-file model.safetensors checkpoint")
    config = json.loads((src / "config.json").read_text())
    if not is_qwen35_moe(config):
        raise ValueError(
            "quantize_checkpoint supports Qwen3.5/3.6 MoE HF checkpoints "
            f"({', '.join(FAMILIES)}), got architectures={config.get('architectures')!r}"
        )
    if config.get("quantization") is not None or config.get("quantization_config") is not None:
        raise ValueError(
            "config.json already declares quantization; pass an unquantized checkpoint"
        )
    if dst.exists() and any(dst.iterdir()):
        if not force:
            raise ValueError(f"{dst} exists and is not empty (use --force to overwrite)")
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    state = mx.load(str(src / "model.safetensors"))
    mx.eval(state)
    print(f"loaded {len(state)} tensors in {time.perf_counter() - started:.1f}s", flush=True)
    out, stats = quantize_state(state, bits=bits, group_size=group_size)
    state.clear()
    mx.save_safetensors(str(dst / "model.safetensors"), out)
    for item in src.iterdir():
        if item.is_file() and item.suffix != ".safetensors" and item.name != "config.json":
            shutil.copy2(item, dst / item.name)
    config["quantization"] = {"bits": bits, "group_size": group_size, "mode": "affine"}
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    stats["total_bytes"] = sum(p.stat().st_size for p in dst.iterdir() if p.is_file())
    print(
        f"quantized {stats['quantized']} tensors to {bits}-bit affine (group {group_size}); "
        f"kept {stats['kept']} ({stats['kept_bytes'] / 1e6:.1f} MB), "
        f"quantized weights {stats['quant_bytes'] / 1e6:.1f} MB, "
        f"output dir {stats['total_bytes'] / 1e6:.1f} MB in {time.perf_counter() - started:.1f}s"
        f" -> {dst}",
        flush=True,
    )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "src", type=Path, help="unquantized HF checkpoint directory (model.safetensors)"
    )
    parser.add_argument("dst", type=Path, help="output directory for the quantized checkpoint")
    parser.add_argument("--bits", type=int, default=8, choices=[4, 8])
    parser.add_argument("--group-size", type=int, default=64, choices=[32, 64, 128])
    parser.add_argument("--force", action="store_true", help="overwrite a non-empty destination")
    args = parser.parse_args()
    try:
        quantize_checkpoint(
            args.src, args.dst, bits=args.bits, group_size=args.group_size, force=args.force
        )
    except ValueError as error:
        print(f"quantize_checkpoint: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
