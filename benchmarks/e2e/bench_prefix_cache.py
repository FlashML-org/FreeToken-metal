"""Exercise plain Radix with a resident four-layer Qwen3.5 MoE test checkpoint.

uv run python -m benchmarks.e2e.bench_prefix_cache --output prefix.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

import mlx.core as mx
import numpy as np

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.scheduler.scheduler import Scheduler
from tests.tiny_model import TINY_FULL_ATTENTION_CONFIG, build_reference, save_checkpoint


@dataclass
class Sample:
    scenario: str
    hits: list[int]
    input_tokens: int
    cache_hit_rate: float
    input_sha256: str
    prefill_tokens: int
    output_tokens: int
    ttft_ms: float
    output_tokens_per_s: float
    peak_active_pages: int
    peak_resident_pages: int
    resident_pages: int


def measure(
    scheduler: Scheduler, scenario: str, prompts: list[np.ndarray], steps: int, check: bool
) -> tuple[Sample, list[np.ndarray]]:
    params = SamplingParams(max_tokens=steps, ignore_eos=True, temperature=0)
    scheduler.prompt_admissions.clear()
    outputs: list[list[int]] = [[] for _ in prompts]
    first = []
    peak = peak_resident = 0
    cache = scheduler.cache_manager
    data = None
    start = time.perf_counter()
    for uid, prompt in enumerate(prompts):
        scheduler.add_request(uid, prompt, params)
    while scheduler.runnable or data is not None:
        snapshots = []
        if check and data is not None:
            for req in data.forward_input.batch.reqs:
                row = scheduler.cache_manager.page_table[req.table_idx, : req.cached_len]
                snapshots.append((req, row, row.copy()))
        previous = data
        data = scheduler.overlap_loop(previous)
        if previous is None and data is None and scheduler.runnable:
            raise RuntimeError(f"{scenario}: scheduler stalled, try increasing --capacity")
        for req, row, before in snapshots:
            if req.table_idx >= 0 and not np.array_equal(row, before):
                raise RuntimeError(f"{scenario}: live KV slots changed for request {req.uid}")
        elapsed = time.perf_counter() - start
        peak = max(peak, cache.page_usage()[0])
        peak_resident = max(peak_resident, cache.num_pages - len(cache.free_slots))
        for event in scheduler.take_results():
            if not outputs[event.uid]:
                first.append(elapsed)
            outputs[event.uid].append(event.token)
    admissions = sorted(scheduler.prompt_admissions, key=lambda a: a.uid)
    assert [a.uid for a in admissions] == list(range(len(prompts)))
    assert all(len(tokens) == steps for tokens in outputs)
    hits = [a.cached_tokens for a in admissions]
    total = sum(map(len, prompts))
    scheduler.cache_manager.check_integrity()
    digest = hashlib.sha256()
    for prompt in prompts:
        digest.update(len(prompt).to_bytes(8, "little"))
        digest.update(prompt.tobytes())
    sample = Sample(
        scenario,
        hits,
        total,
        sum(hits) / total,
        digest.hexdigest(),
        total - sum(hits),
        steps * len(prompts),
        median(first) * 1000,
        steps * len(prompts) / elapsed,
        peak,
        peak_resident,
        cache.num_pages - len(cache.free_slots),
    )
    return sample, [np.asarray(tokens, dtype=np.int32) for tokens in outputs]


def workload(
    scheduler: Scheduler,
    depth: int,
    answer: int,
    seed: int,
    shared_prefix: int,
    concurrency: int,
    turns: int,
    check: bool = False,
) -> list[Sample]:
    rng = np.random.default_rng(seed)
    prompt = rng.integers(1, 120, depth, dtype=np.int32)
    turn = rng.integers(1, 120, 16, dtype=np.int32)
    results = []

    def run(name: str, inputs: list[np.ndarray], steps: int = 12) -> list[np.ndarray]:
        sample, outputs = measure(scheduler, name, inputs, steps, check)
        results.append(sample)
        return outputs

    cache = scheduler.cache_manager
    cache.flush()
    original = run("cold", [prompt], 16)[0]
    old = np.concatenate((prompt, original, turn))
    run("ordinary", [old])
    retry = run("regenerate", [prompt], answer)[0]
    run("continue_new", [np.concatenate((prompt, retry, turn))])
    run("return_old", [old])
    cache.flush()
    batch = [
        np.concatenate((prompt[:shared_prefix], rng.integers(1, 120, 32, dtype=np.int32)))
        for _ in range(concurrency)
    ]
    replies = run("shared", batch, 16)
    run(
        "follow_shared", [np.concatenate((x, y, turn)) for x, y in zip(batch, replies, strict=True)]
    )
    if turns:
        cache.flush()
        history = prompt
        for index in range(turns):
            reply = run(f"multi_turn_{index + 1}", [history])[0]
            user = rng.integers(1, 120, 16, dtype=np.int32)
            history = np.concatenate((history, reply, user))
    cache.flush()
    np.testing.assert_array_equal(
        np.sort(cache.free_slots), np.arange(cache.num_pages) * cache.page_size
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--depths", default="2048,8192,32768", help="Comma-separated prompt lengths"
    )
    parser.add_argument(
        "--shared-prefix", type=int, default=192, help="Common tokens in the shared batch"
    )
    parser.add_argument(
        "--concurrency", type=int, default=4, help="Requests submitted together (1-8)"
    )
    parser.add_argument(
        "--turns", type=int, default=0, help="Additional conversation length in turns"
    )
    parser.add_argument(
        "--chunk-size", type=int, default=1024, help="Prefill token budget per batch"
    )
    parser.add_argument("--page-size", type=int, default=1)
    parser.add_argument("--answer", type=int, default=96)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--capacity", type=int, help="Total KV tokens")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true", help="Verify live slots during warm-up")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        depths = [int(value) for value in args.depths.split(",")]
    except ValueError:
        parser.error("--depths expects comma-separated integers")
    if not 1 <= args.shared_prefix <= min(depths):
        parser.error("--shared-prefix must be positive and fit every depth")
    if not 1 <= args.concurrency <= 8 or args.seed < 0:
        parser.error("need concurrency in [1, 8] and seed >= 0")
    if args.repeats < 1 or args.answer < 2 or args.page_size < 1:
        parser.error("need repeats >= 1, answer >= 2 and page size >= 1")
    if args.turns < 0 or args.chunk_size < 1:
        parser.error("need turns >= 0 and chunk size >= 1")
    longest = max(
        max(depths) + (args.turns - 1) * 28 + 12,
        max(depths) + max(args.answer, 16) + 16 + 12,
        args.shared_prefix + 32 + 16 + 16 + 12,
    )
    minimum = longest + args.page_size
    capacity = args.capacity if args.capacity is not None else max(1024, minimum + 512)
    capacity -= capacity % args.page_size
    if capacity < minimum:
        parser.error(f"--capacity must fit {minimum} tokens after rounding down to whole pages")
    with tempfile.TemporaryDirectory() as directory:
        config = dict(TINY_FULL_ATTENTION_CONFIG, max_position_embeddings=capacity)
        model = build_reference(10, config)
        model.set_dtype(mx.bfloat16)
        save_checkpoint(model, Path(directory), None)
        scheduler = Scheduler(
            EngineConfig(
                model_path=directory,
                dtype=mx.bfloat16,
                max_running_req=8,
                page_size=args.page_size,
                num_page_override=capacity // args.page_size,
                max_extend_tokens_override=min(args.chunk_size, capacity),
            ),
            set(),
        )
        assert scheduler.cache_manager.cache_type == "radix"
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        metadata = dict(
            schema_version=2,
            revision=revision.stdout.strip() or None,
            macos=platform.mac_ver()[0],
            python=platform.python_version(),
            dtype="bfloat16",
            model_seed=10,
            turns=args.turns,
            device=mx.device_info()["device_name"],
            mlx=mx.__version__,
            pages=scheduler.cache_manager.num_pages,
            page_size=args.page_size,
            seed=args.seed,
            shared_prefix=args.shared_prefix,
            concurrency=args.concurrency,
            answer=args.answer,
            checked=args.check,
            chunk_size=scheduler.config.max_extend_tokens,
        )
        print(metadata)
        rows = []
        for depth in depths:
            workload(
                scheduler,
                depth,
                args.answer,
                args.seed,
                args.shared_prefix,
                args.concurrency,
                args.turns,
                args.check,
            )
            runs = [
                workload(
                    scheduler,
                    depth,
                    args.answer,
                    args.seed,
                    args.shared_prefix,
                    args.concurrency,
                    args.turns,
                )
                for _ in range(args.repeats)
            ]
            for group in zip(*runs, strict=True):
                print(
                    f"{depth:6} {group[0].scenario:14} "
                    f"hits {median(sum(x.hits) for x in group):7g} "
                    f"hit rate {median(x.cache_hit_rate for x in group):6.1%} "
                    f"prefill {median(x.prefill_tokens for x in group):7g} "
                    f"TTFT {median(x.ttft_ms for x in group):7.3f} ms "
                    f"output {median(x.output_tokens_per_s for x in group):8.1f} tok/s "
                    f"active {median(x.peak_active_pages for x in group):6g} pages "
                    f"resident {median(x.resident_pages for x in group):6g} pages",
                    flush=True,
                )
                for i, x in enumerate(group):
                    rows.append(dict(**metadata, depth=depth, repeat=i, **asdict(x)))
        if args.output:
            args.output.write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
