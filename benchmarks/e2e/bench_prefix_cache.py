"""Exercise plain Radix on a resident four-layer Qwen3.5 MoE test checkpoint."""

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
from typing import Literal
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.scheduler.scheduler import Scheduler
from tests.tiny_model import TINY_FULL_ATTENTION_CONFIG, build_reference, save_checkpoint

CacheState = Literal["trace", "cold", "warm"]


@dataclass(kw_only=True)
class Sample:
    scenario: str
    cache_state: CacheState
    hits: list[int]
    request_input_tokens: list[int]
    request_ttft_ms: list[float]
    request_latency_ms: list[float]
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
    evicted_pages: int = 0


def measure(
    scheduler: Scheduler,
    scenario: str,
    prompts: list[np.ndarray],
    steps: int,
    check: bool,
    *,
    concurrency: int = 8,
    cache_state: CacheState = "trace",
) -> tuple[Sample, list[np.ndarray]]:
    params = SamplingParams(max_tokens=steps, ignore_eos=True, temperature=0)
    scheduler.prompt_admissions.clear()
    outputs: list[list[int]] = [[] for _ in prompts]
    first = [0.0] * len(prompts)
    latency = [0.0] * len(prompts)
    cache = scheduler.cache_manager
    peak = 0
    peak_resident = cache.num_pages - len(cache.free_slots)
    data = None
    submitted = finished = 0
    start = time.perf_counter()
    while submitted < len(prompts) or scheduler.runnable or data is not None:
        while submitted < len(prompts) and submitted - finished < concurrency:
            scheduler.add_request(submitted, prompts[submitted], params)
            submitted += 1
        snapshots = []
        if check and data is not None:
            for req in data.forward_input.batch.reqs:
                row = cache.page_table[req.table_idx, : req.cached_len]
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
            outputs[event.uid].append(event.token)
            if event.finished:
                timings = event.timings
                assert timings is not None
                first[event.uid] = timings["queue_ms"] + timings["prompt_ms"]
                latency[event.uid] = first[event.uid] + timings["predicted_ms"]
                finished += 1
    admissions = sorted(scheduler.prompt_admissions, key=lambda admission: admission.uid)
    assert [admission.uid for admission in admissions] == list(range(len(prompts)))
    assert finished == len(prompts) and all(len(tokens) == steps for tokens in outputs)
    hits = [admission.cached_tokens for admission in admissions]
    lengths = list(map(len, prompts))
    total = sum(lengths)
    cache.check_integrity()
    digest = hashlib.sha256()
    for prompt in prompts:
        digest.update(len(prompt).to_bytes(8, "little"))
        digest.update(prompt.tobytes())
    sample = Sample(
        scenario=scenario,
        cache_state=cache_state,
        hits=hits,
        request_input_tokens=lengths,
        request_ttft_ms=first,
        request_latency_ms=latency,
        input_tokens=total,
        cache_hit_rate=sum(hits) / total,
        input_sha256=digest.hexdigest(),
        prefill_tokens=total - sum(hits),
        output_tokens=steps * len(prompts),
        ttft_ms=median(first),
        output_tokens_per_s=steps * len(prompts) / elapsed,
        peak_active_pages=peak,
        peak_resident_pages=peak_resident,
        resident_pages=cache.num_pages - len(cache.free_slots),
    )
    return sample, [np.asarray(tokens, dtype=np.int32) for tokens in outputs]


def workload(
    scheduler: Scheduler, depth: int, args: argparse.Namespace, check: bool = False
) -> list[Sample]:
    rng = np.random.default_rng(args.seed)
    prompt = rng.integers(1, 120, depth, dtype=np.int32)
    turn = rng.integers(1, 120, 16, dtype=np.int32)
    results = []
    cache = scheduler.cache_manager
    evict = cache.evict

    def run(
        name: str, inputs: list[np.ndarray], steps: int = 12, state: CacheState = "trace"
    ) -> list[np.ndarray]:
        evicted_pages = 0

        def count_evictions(num_tokens: int) -> None:
            nonlocal evicted_pages
            before = len(cache.free_slots)
            evict(num_tokens)
            evicted_pages += len(cache.free_slots) - before

        with patch.object(cache, "evict", count_evictions):
            sample, outputs = measure(
                scheduler,
                name,
                inputs,
                steps,
                check,
                concurrency=args.concurrency,
                cache_state=state,
            )
        sample.evicted_pages = evicted_pages
        results.append(sample)
        return outputs

    cache.flush()
    original = run("cold", [prompt], 16)[0]
    old = np.concatenate((prompt, original, turn))
    run("ordinary", [old])
    retry = run("regenerate", [prompt], args.answer)[0]
    run("continue_new", [np.concatenate((prompt, retry, turn))])
    run("return_old", [old])

    prefixes = [prompt[: args.shared_prefix]]
    group_rng = np.random.default_rng([args.seed, 1])
    for group in range(1, args.groups):
        prefix = group_rng.integers(1, 120, args.shared_prefix, dtype=np.int32)
        prefix[0] = (int(prompt[0]) - 1 + group) % 119 + 1
        prefixes.append(prefix)
    batch = [
        np.concatenate((prefix, rng.integers(1, 120, args.suffix, dtype=np.int32)))
        for _ in range(args.prompts_per_group)
        for prefix in prefixes
    ]
    states = ("cold", "warm") if args.shared_cache == "both" else (args.shared_cache,)
    for state in states:
        cache.flush()
        if state == "warm":
            measure(scheduler, "prime", prefixes, 1, check, concurrency=args.concurrency)
        replies = run("shared", batch, 16, state)
        followups = [np.concatenate((x, y, turn)) for x, y in zip(batch, replies, strict=True)]
        run("follow_shared", followups, 12, state)

    if args.turns:
        cache.flush()
        history = prompt
        turn_rng = np.random.default_rng([args.seed, 2])
        for index in range(args.turns):
            reply = run(f"multi_turn_{index + 1}", [history])[0]
            user = turn_rng.integers(1, 120, 16, dtype=np.int32)
            history = np.concatenate((history, reply, user))
    cache.flush()
    np.testing.assert_array_equal(
        np.sort(cache.free_slots), np.arange(cache.num_pages) * cache.page_size
    )
    return results


def report(samples: tuple[Sample, ...]) -> tuple[str, str]:
    first = [value for sample in samples for value in sample.request_ttft_ms]
    latency = [value for sample in samples for value in sample.request_latency_ms]
    hit_rate = sum(sum(sample.hits) for sample in samples) / sum(
        sample.input_tokens for sample in samples
    )
    p95 = f"{np.percentile(first, 95):.2f}" if len(first) >= 20 else "-"
    p99 = f"{np.percentile(first, 99):.2f}" if len(first) >= 100 else "-"
    label = f"{samples[0].scenario:<16} {samples[0].cache_state:5}"
    pages = (
        f"{label} "
        f"{median(x.input_tokens for x in samples):8g} {median(sum(x.hits) for x in samples):8g} "
        f"{hit_rate:7.2%} {median(x.prefill_tokens for x in samples):8g} "
        f"{median(x.peak_active_pages for x in samples):7g} "
        f"{median(x.peak_resident_pages for x in samples):8g} "
        f"{median(x.resident_pages for x in samples):7g} "
        f"{median(x.evicted_pages for x in samples):7g}"
    )
    timings = (
        f"{label} {len(first):6} {median(first):9.3f} {p95:>8} {p99:>8} "
        f"{median(latency):9.3f} {median(x.output_tokens_per_s for x in samples):10.1f}"
    )
    return pages, timings


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--depths", default="2048,8192,32768", help="Comma-separated prompt lengths"
    )
    parser.add_argument("--shared-prefix", type=int, default=192, help="Common tokens per group")
    parser.add_argument("--suffix", type=int, default=32, help="Private tokens per shared request")
    parser.add_argument(
        "--groups", type=int, default=1, help="Distinct prefixes in round-robin order (1-119)"
    )
    parser.add_argument(
        "--prompts-per-group", type=int, help="Requests per prefix, defaults to concurrency"
    )
    parser.add_argument(
        "--shared-cache",
        choices=("cold", "warm", "both"),
        default="cold",
        help="Prime only the group prefixes for warm runs",
    )
    parser.add_argument(
        "--concurrency", type=int, default=4, help="Maximum outstanding requests (1-8)"
    )
    parser.add_argument(
        "--turns", type=int, default=0, help="Additional conversation length in turns"
    )
    parser.add_argument(
        "--chunk-size", type=int, default=1024, help="Prefill token budget per batch"
    )
    parser.add_argument("--page-size", type=int, default=1)
    parser.add_argument("--answer", type=int, default=96, help="Regenerated answer length")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--capacity", type=int, help="Total KV tokens")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true", help="Verify live slots during warm-up")
    parser.add_argument("--output", type=Path, help="Write one JSONL row per scenario and repeat")
    args = parser.parse_args()
    try:
        depths = [int(value) for value in args.depths.split(",")]
    except ValueError:
        parser.error("--depths expects comma-separated integers")
    if len(set(depths)) != len(depths):
        parser.error("--depths must be distinct")
    if not 1 <= args.shared_prefix <= min(depths):
        parser.error("--shared-prefix must be positive and fit every depth")
    if not 1 <= args.concurrency <= 8 or args.seed < 0:
        parser.error("need concurrency in [1, 8] and seed >= 0")
    if args.prompts_per_group is None:
        args.prompts_per_group = args.concurrency
    if not 1 <= args.groups <= 119 or args.prompts_per_group < 1 or args.suffix < 1:
        parser.error("need groups in [1, 119], prompts per group >= 1 and suffix >= 1")
    if args.repeats < 1 or args.answer < 2 or args.page_size < 1:
        parser.error("need repeats >= 1, answer >= 2 and page size >= 1")
    if args.turns < 0 or args.chunk_size < 1:
        parser.error("need turns >= 0 and chunk size >= 1")
    longest = max(
        max(depths) + (args.turns - 1) * 28 + 12,
        max(depths) + max(args.answer, 16) + 16 + 12,
        args.shared_prefix + args.suffix + 16 + 16 + 12,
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
            schema_version=3,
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
            suffix=args.suffix,
            groups=args.groups,
            prompts_per_group=args.prompts_per_group,
            concurrency=args.concurrency,
            answer=args.answer,
            checked=args.check,
            chunk_size=scheduler.config.max_extend_tokens,
            command_graph=scheduler.config.command_graph,
        )
        print(
            f"Plain Radix | {metadata['device']} | MLX {mx.__version__} | BF16 | "
            f"{metadata['pages']} pages x {args.page_size} tokens"
        )
        print(
            f"HEAD {revision.stdout.strip()[:8] or 'unknown'} | seed {args.seed} | "
            f"chunk {metadata['chunk_size']} | command graph {metadata['command_graph']}"
        )
        print(
            f"Shared: {args.groups} groups x {args.prompts_per_group} requests | "
            f"prefix {args.shared_prefix} + suffix {args.suffix} | concurrency {args.concurrency}"
        )
        rows = []
        for depth in depths:
            workload(scheduler, depth, args, args.check)
            runs = [workload(scheduler, depth, args) for _ in range(args.repeats)]
            print(f"\nDepth {depth} | {args.repeats} repeats | tokens and KV pages")
            print(
                "Scenario         Start    Input     Hits    Rate  Prefill "
                " Active Resident     End Evicted"
            )
            timings = []
            for group in zip(*runs, strict=True):
                pages, latency = report(group)
                print(pages)
                timings.append(latency)
                for index, sample in enumerate(group):
                    rows.append(dict(**metadata, depth=depth, repeat=index, **asdict(sample)))
            print("\nLatency (ms) and output throughput")
            print("Scenario         Start      N  TTFT P50      P95      P99   E2E P50      tok/s")
            print(*timings, sep="\n", flush=True)
        print(f"Pages reclaimed | Live slots: {'passed' if args.check else 'unchecked'}")
        if args.output:
            args.output.write_text("".join(json.dumps(row) + "\n" for row in rows))
            print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
