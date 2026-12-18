"""Exact greedy LM head: quantized recall + BF16 verification equals the full BF16 argmax.

The returned logits row is -inf everywhere except the verified argmax, whose value is the
full head's logit at that id (bit-equal), so the greedy sampler picks the unchanged token.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from ftmetal.kernel.gemm.affine.affine_qmv_rows import qmv_rows
from ftmetal.layers.exact_lm_head import exact_top1_logits, quantize_shadow


@pytest.mark.parametrize("bits", [8, 4])
def test_exact_top1_logits_matches_full_head(bits: int) -> None:
    rng = np.random.default_rng(11 + bits)
    vocab, hidden = 2048, 512
    weight = mx.array(0.05 * rng.standard_normal((vocab, hidden), dtype=np.float32)).astype(
        mx.bfloat16
    )
    wq, scales, biases = quantize_shadow(weight, group_size=64, bits=bits)
    for _ in range(12):
        x = mx.array(rng.standard_normal((1, hidden), dtype=np.float32)).astype(mx.bfloat16)
        full = x @ weight.T
        out = exact_top1_logits(
            x, weight, wq, scales, biases, group_size=64, bits=bits, candidates=16
        )
        argmax = int(mx.argmax(out, axis=-1).item())
        assert argmax == int(mx.argmax(full, axis=-1).item())
        finite = mx.isfinite(out)
        assert int(finite.sum().item()) == 1
        assert mx.array_equal(
            out[0, argmax].view(mx.uint16), full[0, argmax].view(mx.uint16)
        ).item()
        # Candidate rows through the same GEMV are the full head's entries.
        recall = qmv_rows(x, wq, scales, biases, group_size=64, bits=bits)
        ids = mx.argpartition(-recall.astype(mx.float32), kth=15, axis=-1)[:, :16]
        candidate = (x[:, None, :] @ weight[ids].swapaxes(-1, -2))[:, 0, :]
        expected = mx.take_along_axis(full, ids.astype(mx.int32), axis=-1)
        assert mx.array_equal(candidate.view(mx.uint16), expected.view(mx.uint16)).item()


@pytest.mark.parametrize("base_bits,shadow_bits", [(8, 4), (4, 3), (4, 2)])
def test_exact_top1_logits_affine_matches_full_head(base_bits: int, shadow_bits: int) -> None:
    from ftmetal.layers.exact_lm_head import exact_top1_logits_affine, quantize_affine_shadow

    rng = np.random.default_rng(31 + base_bits * 10 + shadow_bits)
    vocab, hidden = 2048, 512
    weight = mx.array(0.05 * rng.standard_normal((vocab, hidden), dtype=np.float32)).astype(
        mx.bfloat16
    )
    w, s, b = mx.quantize(weight, group_size=64, bits=base_bits, mode="affine")
    sw, ss, sb = quantize_affine_shadow(
        w, s, b, base_bits=base_bits, base_group_size=64, bits=shadow_bits, group_size=64
    )
    for _ in range(12):
        x = mx.array(rng.standard_normal((1, hidden), dtype=np.float32)).astype(mx.bfloat16)
        full = qmv_rows(x, w, s, b, group_size=64, bits=base_bits)
        out = exact_top1_logits_affine(
            x,
            w,
            s,
            b,
            base_group_size=64,
            base_bits=base_bits,
            shadow_weight=sw,
            shadow_scales=ss,
            shadow_biases=sb,
            shadow_group_size=64,
            shadow_bits=shadow_bits,
            candidates=64,
        )
        argmax = int(mx.argmax(out, axis=-1).item())
        assert argmax == int(mx.argmax(full, axis=-1).item())
        assert int(mx.isfinite(out).sum().item()) == 1
        assert mx.array_equal(
            out[0, argmax].view(mx.uint16), full[0, argmax].view(mx.uint16)
        ).item()
