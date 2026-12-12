"""Per-layer-call time of the fused GDN decode step at the Qwen3.6 GDN shapes, per stored state
dtype.

    uv run python -m benchmarks.kernel.attention.gdn.bench_gdn_decode [--batch-sizes 1,4,8]
        [--state-dtypes float32,bfloat16,float16] [--repeats 5]

One call is one GDN layer of a decode batch: bf16 conv_in [B, 8192] and gates, a conv ring
[S, 4, 8192] and a recurrent state pool [S, 32, 128, 128] in the state dtype, B requests on
slots 1..B. The calls share the conv ring, so each waits for the one before it as a layer
waits for the previous one, and cycle over enough state pools that the states they read
cannot stay in the GPU's caches between two uses, as the rest of a model's layers evict them.
Each row reports the best mean time per call over the repeats, the bytes a call moves (the
rows' states read and written, their conv rings and the weights) per second against the
measured DRAM ceiling, and the worst error of the state and the output against the fp32
reference (kernel/ref.py), relative to the reference's largest magnitude.
"""

from __future__ import annotations

import argparse
import sys

import mlx.core as mx

from benchmarks.timing import best_seconds_per_call
from ftmetal.kernel.attention.gdn.gdn_decode import gdn_decode_step
from ftmetal.kernel.ref import gdn_decode_step_ref

NUM_K_HEADS = 16
NUM_V_HEADS = 32
HEAD_DIM = 128
CONV_KERNEL = 4
CONV_DIM = 2 * NUM_K_HEADS * HEAD_DIM + NUM_V_HEADS * HEAD_DIM
STATE_DTYPES = {"float32": mx.float32, "bfloat16": mx.bfloat16, "float16": mx.float16}
CALLS_PER_RUN = 300
# State bytes the cycled pools hold together, past any cache of the M4 Pro.
CYCLED_STATE_BYTES = 256 << 20
PEAK_BANDWIDTH_GB_S = 257.0  # measured DRAM streaming on the M4 Pro


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", default="1,4,8")
    parser.add_argument("--state-dtypes", default="float32,bfloat16,float16")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    print("microseconds per call; GB/s against the 257 GB/s DRAM ceiling", flush=True)
    for batch_size in (int(size) for size in args.batch_sizes.split(",")):
        num_slots = batch_size + 1
        mx.random.seed(batch_size)
        conv_in = mx.random.normal((batch_size, CONV_DIM)).astype(mx.bfloat16)
        conv_weight = (0.5 * mx.random.normal((CONV_DIM, CONV_KERNEL))).astype(mx.bfloat16)
        a = mx.random.normal((batch_size, NUM_V_HEADS)).astype(mx.bfloat16)
        b = mx.random.normal((batch_size, NUM_V_HEADS)).astype(mx.bfloat16)
        A_log = mx.random.normal((NUM_V_HEADS,)).astype(mx.bfloat16)
        dt_bias = mx.random.normal((NUM_V_HEADS,)).astype(mx.bfloat16)
        slots = mx.arange(1, batch_size + 1, dtype=mx.int32)
        positions = mx.full((batch_size,), 100, dtype=mx.int32)
        ring = mx.random.normal((num_slots, CONV_KERNEL, CONV_DIM)).astype(mx.bfloat16)
        state = 0.5 * mx.random.normal((num_slots, NUM_V_HEADS, HEAD_DIM, HEAD_DIM))
        mx.eval(conv_in, conv_weight, a, b, A_log, dt_bias, slots, positions, ring, state)
        inputs = (conv_in, conv_weight, a, b, A_log, dt_bias, slots, positions)
        baseline_us = 0.0
        for name in args.state_dtypes.split(","):
            state_dtype = STATE_DTYPES[name]
            stored = state.astype(state_dtype)
            expected = gdn_decode_step_ref(mx.array(ring), stored, *inputs)
            got = gdn_decode_step(mx.array(ring), mx.array(stored), *inputs)
            errors = [
                (
                    mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)).max()
                    / mx.abs(ref.astype(mx.float32)).max()
                ).item()
                for out, ref in zip(got[1:], expected[1:], strict=True)
            ]
            pool_bytes = stored.nbytes
            pools = [mx.array(stored) for _ in range(max(2, CYCLED_STATE_BYTES // pool_bytes))]
            mx.eval(*pools)
            calls = [0]

            def decode(conv_pool: mx.array) -> mx.array:
                index = calls[0] % len(pools)
                calls[0] += 1
                conv_pool, pools[index], _ = gdn_decode_step(conv_pool, pools[index], *inputs)
                return conv_pool

            seconds = best_seconds_per_call(decode, mx.array(ring), CALLS_PER_RUN, args.repeats)
            microseconds = seconds * 1e6
            baseline_us = baseline_us or microseconds
            # Bytes a call reads and writes: each row's state both ways, its conv ring read
            # and one cell written, its inputs and output; the conv weight and the per-head
            # parameters once.
            row_bytes = (
                2 * NUM_V_HEADS * HEAD_DIM * HEAD_DIM * state_dtype.size
                + (CONV_KERNEL + 2) * CONV_DIM * 2
                + 2 * NUM_V_HEADS * 2
                + NUM_V_HEADS * HEAD_DIM * 2
            )
            call_bytes = batch_size * row_bytes + CONV_DIM * CONV_KERNEL * 2 + 2 * NUM_V_HEADS * 2
            gb_per_s = call_bytes / seconds / 1e9
            print(
                f"B {batch_size} state {name}: {microseconds:.1f} us "
                f"({microseconds / baseline_us - 1:+.1%} vs {args.state_dtypes.split(',')[0]}), "
                f"{gb_per_s:.0f} GB/s ({gb_per_s / PEAK_BANDWIDTH_GB_S:.0%}), "
                f"max error state {errors[0]:.1e}, y {errors[1]:.1e}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
