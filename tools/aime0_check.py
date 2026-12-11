"""Routine correctness check: AIME25 #0 with the checkpoint's recommended sampling.

Passes when every seed finishes its thinking (closes </think>, or writes content past its
family's thinking segments) and answers 70. Token-level agreement with other engines is not the
bar; the bar is that the model still solves the problem.

    uv run python tools/aime0_check.py /path/to/Qwen3.6-35B-A3B-MLX \
        [--seeds 1,2] [--max-tokens 32768] [--moe-cache-rate 0.5]
        [--mamba-ssm-cache-dtype bfloat16]

--moe-cache-rate serves the routed experts from an offload cache of that share of them.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import get_args

import mlx.core as mx

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig, MambaSsmCacheDtypeChoice
from ftmetal.message.tokenizer import TokenizeMsg
from ftmetal.scheduler.scheduler import Scheduler
from ftmetal.server.args import infer_reasoning_parser
from ftmetal.server.reasoning_parser import ReasoningParser
from ftmetal.tokenizer import TokenizeManager, load_eos_token_ids, load_sampling_defaults

PROBLEM = "Find the sum of all integer bases $b>9$ for which $17_b$ is a divisor of $97_b.$"
ANSWER = "70"


def final_answer(text: str, reasoning_parser: str | None) -> str | None:
    """Last \\boxed{} of the final answer, else its last integer; the final answer is the text
    after </think>, or what the family's reasoning parser leaves as content."""
    if "</think>" in text:
        final = text.split("</think>")[-1]
    elif reasoning_parser is not None:
        final = ReasoningParser(reasoning_parser).parse_non_stream(text)[1]
    else:
        return None
    boxed = re.findall(r"\\boxed\{([^}]*)\}", final)
    if boxed:
        return re.sub(r"[^0-9]", "", boxed[-1])
    numbers = re.findall(r"\d+", final.replace(",", ""))
    return numbers[-1] if numbers else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("--seeds", default="1,2")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--moe-cache-rate", type=float, default=None)
    parser.add_argument(
        "--mamba-ssm-cache-dtype", choices=get_args(MambaSsmCacheDtypeChoice), default="float32"
    )
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    path = Path(args.model_path)
    reasoning_parser = infer_reasoning_parser(str(path))

    tokenize_manager = TokenizeManager(str(path))
    prompt = tokenize_manager.tokenize(
        TokenizeMsg(
            uid=0,
            text=[{"role": "user", "content": PROBLEM}],
            sampling_params=SamplingParams(),
            chat_template_kwargs={"enable_thinking": True},
        )
    )
    defaults = load_sampling_defaults(str(path))
    params = SamplingParams(
        temperature=defaults.temperature,
        top_k=defaults.top_k,
        top_p=defaults.top_p,
        max_tokens=args.max_tokens,
    )
    mx.random.seed(seeds[0])
    config = EngineConfig(
        model_path=str(path),
        max_running_req=len(seeds),
        max_seq_len_override=len(prompt.input_ids) + args.max_tokens + 64,
        moe_strategy="auto" if args.moe_cache_rate is None else "offload",
        moe_cache_rate=args.moe_cache_rate,
        mamba_ssm_cache_dtype=args.mamba_ssm_cache_dtype,
    )
    sched = Scheduler(config, load_eos_token_ids(str(path), tokenize_manager.tokenizer))
    for uid, _ in enumerate(seeds):
        sched.add_request(uid, prompt.input_ids, params)

    tokens: dict[int, list[int]] = {uid: [] for uid in range(len(seeds))}
    finish: dict[int, str | None] = {}
    t0 = time.perf_counter()
    data = None
    while sched.runnable or data is not None:
        data = sched.overlap_loop(data)
        for event in sched.take_results():
            tokens[event.uid].append(event.token)
            if event.finished:
                finish[event.uid] = event.finish_reason
    elapsed = time.perf_counter() - t0

    ok = True
    for uid, seed in enumerate(seeds):
        text = tokenize_manager.tokenizer.decode(tokens[uid], skip_special_tokens=False)
        answer = final_answer(text, reasoning_parser)
        passed = answer == ANSWER
        ok &= passed
        print(
            f"seed {seed}: {len(tokens[uid])} tokens, finish={finish[uid]}, "
            f"answer={answer} (expected {ANSWER}) {'PASS' if passed else 'FAIL'}"
        )
    total = sum(len(t) for t in tokens.values())
    verdict = "PASS" if ok else "FAIL"
    print(f"{total} tokens in {elapsed:.0f}s, {total / elapsed:.1f} tok/s aggregate; {verdict}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
