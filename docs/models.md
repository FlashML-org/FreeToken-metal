# Supported models

`ftm serve --model DIR` serves a checkpoint directory on local disk. Download one first:

```bash
uvx hf download mlx-community/Qwen3.6-35B-A3B-4bit --local-dir ~/models/Qwen3.6-35B-A3B-4bit
ftm serve --model ~/models/Qwen3.6-35B-A3B-4bit
```

## Checkpoints

| Model | Checkpoints (download size) | Image input |
| --- | --- | --- |
| Qwen4-35B-A3B | mlx-community: [INT4](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) (32 GB) | yes |
| Qwen3.6-35B-A3B | mlx-community: [INT4](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit) (20 GB), [INT6](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-6bit) (29 GB), [INT8](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-8bit) (38 GB), [BF16](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-bf16) (70 GB) | yes |
| Qwen3.5-122B-A10B | mlx-community: [INT4](https://huggingface.co/mlx-community/Qwen3.5-122B-A10B-4bit) (70 GB), [INT6](https://huggingface.co/mlx-community/Qwen3.5-122B-A10B-6bit) (100 GB), [INT8](https://huggingface.co/mlx-community/Qwen3.5-122B-A10B-8bit) (131 GB), [BF16](https://huggingface.co/mlx-community/Qwen3.5-122B-A10B-bf16) (245 GB) | yes |
| Qwen3.5-397B-A17B | mlx-community: [INT4](https://huggingface.co/mlx-community/Qwen3.5-397B-A17B-4bit) (224 GB), [INT6](https://huggingface.co/mlx-community/Qwen3.5-397B-A17B-6bit) (323 GB), [INT8](https://huggingface.co/mlx-community/Qwen3.5-397B-A17B-8bit) (422 GB) | yes |
| Qwen3.8-Flash-Next | mlx-community: [INT4](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit) (112 GB) | yes |
| Gemma 4 26B-A4B | mlx-community: [INT4](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit) (15 GB), [INT6](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-6bit) (22 GB), [INT8](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-8bit) (28 GB); Google: [BF16](https://huggingface.co/google/gemma-4-26B-A4B-it) (52 GB) | yes |
| Flint | RecursiveSI: [INT4](https://huggingface.co/RecursiveSI/flint-int4) (23 GB); mlx-community: [INT6](https://huggingface.co/mlx-community/flint-oQ6e) (33 GB), [INT8](https://huggingface.co/mlx-community/flint-oQ8e) (42 GB) | no |
| Inkling 2 Mini | thinkingmachines: [NVFP4](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (20 GB); lmstudio-community: [INT4](https://huggingface.co/lmstudio-community/Inkling-2-Mini-MLX-4bit) (17 GB), [INT6](https://huggingface.co/lmstudio-community/Inkling-2-Mini-MLX-6bit) (18 GB), [INT8](https://huggingface.co/lmstudio-community/Inkling-2-Mini-MLX-8bit) (18 GB); mlx-community: [INT4](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit) (17 GB), [oQ4e](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp) (17 GB) | yes |
| Ornith-1.5-35B-A3B | ornith-ai: [INT4](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit) (20 GB), [INT6](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-MLX-6bit) (28 GB), [INT8](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-MLX-8bit) (37 GB), [BF16](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-MLX) (69 GB) | no |
| Ornith-1.5-122B | ornith-ai: [INT4](https://huggingface.co/ornith-ai/Ornith-1.5-122B-MLX-4bit) (70 GB), [INT8](https://huggingface.co/ornith-ai/Ornith-1.5-122B-MLX-8bit) (131 GB), [BF16](https://huggingface.co/ornith-ai/Ornith-1.5-122B-MLX) (245 GB) | yes |

A model whose experts do not fit in memory serves them from the SSD ([MoE offload](#moe-offload)).
Inkling 2 Mini's experts are NVFP4 and MXFP8 in every checkpoint above: the INT4, INT6 and INT8
ones quantize its other weights. oQ4e also stores the MXFP8 experts (its last four layers') in
4-bit affine quantization.

## Other checkpoints

Other checkpoints of these families work too. The family comes from `architectures` in the
checkpoint's `config.json`:

| Family | `architectures` | Formats |
| --- | --- | --- |
| Qwen3.6 / Qwen3.5 MoE (Ornith-1.5 too) | `Qwen3_5MoeForConditionalGeneration`, `Qwen3_5MoeForCausalLM` | MLX, Hugging Face, exports |
| Gemma 4 (26B-A4B MoE, 31B dense) | `Gemma4ForConditionalGeneration`, `Gemma4ForCausalLM` | MLX, Hugging Face, exports |
| Qwen4 MoE, Qwen3.8-Flash-Next | `Qwen4MoeForConditionalGeneration`, `Qwen4MoeForCausalLM`, `Qwen4ExpForConditionalGeneration`, `Qwen4ExpForCausalLM` | MLX |
| Flint | `FlintForCausalLM` | MLX |
| Inkling 2 | `Inkling2LoopForConditionalGeneration` | the release's own, MLX (mlx-vlm, mlx-lm, oMLX oQ) |

- MLX: `mlx_lm.convert` and the like, in bf16, affine quantization including mixed per-layer
  bits, or the float block modes `mxfp4`, `nvfp4` and `mxfp8`. Inkling 2's converters each
  write a layout of their own: `mlx_vlm convert`'s, mlx-lm's and oMLX oQ's are served,
  quantized or not; the draft head some of them copy (`mtp.safetensors`) is not used.
- Hugging Face: the original bf16 release.
- Exports: ModelOpt and compressed-tensors NVFP4 and per-tensor FP8, such as
  [nvidia/Qwen3.6-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4).

Image input needs a `ForConditionalGeneration` checkpoint. GGUF is not served yet.

## Image input

Images come in OpenAI `image_url`, Anthropic `image` and Responses `input_image` content blocks.
`--text-model-only` serves a vision checkpoint as text only and frees the vision tower's memory.

`--image-max-tokens` bounds the tokens one image takes; a larger image is scaled down. Inkling 2
does not resize an image within the bound: every 40x40 pixels are one token (the default bound
of 4096 tokens is a 2560x2560 image).

## MoE offload

When a MoE model's experts do not fit in memory, the server keeps them in the checkpoint on disk
and caches the experts in use. `--moe-strategy` chooses: `auto` (the default) offloads only when
the experts do not fit, `fused` keeps them all in memory, `offload` always offloads.

Inkling 2 runs twelve of its layers three times a token, each time on the same experts: its
cache holds at least one token's experts for every run of every layer (384 of its 3072). An
Inkling 2 checkpoint that stores some layers' experts in affine quantization and the others in
NVFP4 (oQ4e) is served with its experts in memory only.

By default the KV cache gets its context first (`--num-token`, else 64K tokens) and the expert
cache gets the rest of the memory; `--moe-cache-size` or `--moe-cache-rate` sets the expert cache
directly. Keep the checkpoint on the internal SSD: every cache miss is a read from it.

### Expert pack

```bash
ftm pack --model DIR
```

writes `DIR/experts.packed`, each expert as one record, which the offload cache then reads instead
of the checkpoint: one read per expert, and for affine checkpoints smaller experts, so more of them
fit in the cache. Run it once per checkpoint.

## Quantizing an unquantized checkpoint

An unquantized Qwen3.5/Qwen3.6 MoE HF checkpoint (single `model.safetensors`) can be converted to
MLX affine so the quantized linear/MoE/embedding paths serve it; `tools/quantize_checkpoint.py`
does this without an mlx-lm install:

```bash
uv run python tools/quantize_checkpoint.py ~/models/Qwen3.5-0.8B-MoE-A0.6B \
    ~/models/Qwen3.5-0.8B-MoE-A0.6B-8bit --bits 8
uv run ftm serve --model ~/models/Qwen3.5-0.8B-MoE-A0.6B-8bit
```

Large projections and the tied embedding/LM-head table are quantized (group size 64 by default,
`--bits 4` or `8`); tiny routers, the single-row shared-expert gate and norms stay BF16. On Qwen3.5-0.8B-MoE at
decode depth 2048 (M3 Pro, MLX 0.32.3): BF16 76.7 tok/s; 8-bit 126.0 tok/s (+64%), 4-bit
180.8 tok/s (+136%). Prefill is 3-5% slower; 8-bit kept 20/20 next-token top-1 predictions vs
BF16, 4-bit 15/20 (speed-first trade).
