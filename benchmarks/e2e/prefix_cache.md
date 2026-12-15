# Prefix cache benchmark

Run from a development checkout after `uv sync`. Use an idle GPU. This benchmark
drives the overlapping scheduler and plain Radix with the four-layer full-attention
Qwen3.5 MoE test fixture. Its random BF16 weights (seed 10) and resident experts
require no downloads. The synthetic traces measure cache behavior, not model quality.

```sh
# Cold admission, retry, continuation and a shared batch at 2K, 8K and 32K
uv run python -m benchmarks.e2e.bench_prefix_cache --output baseline.jsonl

# Sixteen extra conversation turns with a smaller prefill budget
uv run python -m benchmarks.e2e.bench_prefix_cache --depths 2048 --turns 16 \
  --chunk-size 256 --repeats 3 --output turns.jsonl

# Tight pool with 128 pages of four tokens each
uv run python -m benchmarks.e2e.bench_prefix_cache --depths 192 --page-size 4 \
  --capacity 512 --output pressure.jsonl

# Four distinct prefixes, 40 requests per repeat, same inputs for cold and warm
uv run python -m benchmarks.e2e.bench_prefix_cache --depths 2048 --groups 4 \
  --prompts-per-group 10 --concurrency 4 --shared-cache both \
  --capacity 4096 --output paired.jsonl
```

## What runs

Each depth gets one discarded warm-up trace. Each measured repeat flushes the
prefix cache before the first request. All depths share a pool sized for the
largest depth. `--capacity` is in tokens rounded down to whole pages. Allow the
longest individual sequence plus a spare page. The scheduler has eight request
slots. `--chunk-size` limits prefill tokens per batch, capped by pool capacity.

| Scenario | Input |
| --- | --- |
| cold | Original prompt, generate 16 tokens |
| ordinary | Append the original reply and a new 16-token turn |
| regenerate | Retry the original prompt, generate `--answer` tokens |
| continue_new | Append the retry and a new turn to the original prompt |
| return_old | Revisit the input to ordinary |
| shared | Submit random questions with group prefixes, generate 16 tokens |
| follow_shared | Append each reply and a new turn to its own question |
| multi_turn_N | Optional separate conversation starting cold, append 12 reply and 16 user tokens between turns |

Greedy regeneration can extend the same token sequence. The two histories need
not diverge. The final flush must return every page exactly once.

### Shared prompts

`--shared-prefix` defaults to 192 tokens independently of the conversation depth
and must fit the shortest prompt. Each group has a distinct first token in the
fixture's 1–119 input range. Requests cycle through groups in round-robin order,
so request index modulo `groups` identifies the group. Each request adds a random
private suffix (`--suffix`, default 32). When sweeping concurrency, set
`--prompts-per-group` explicitly to keep the number of requests fixed. Otherwise
it defaults to `--concurrency`. The latter limits outstanding requests, including
queued ones. A completion opens a slot for the next request. The scheduler may
admit fewer at a time.

- `--shared-cache cold` (default) flushes immediately before the shared scenario.
  The first batch can miss entirely. Later requests may hit within the same run.
- `warm` flushes and primes just the bare prefixes with one output token each.
  Priming is excluded from the timings and evictions. Only whole pages can be
  reused and a tight pool can evict prefixes before the first measured request.
- `both` runs those two traces independently with identical initial questions.
  Each follow-up keeps its own preceding shared cache. Its Start column identifies
  how the pair began. Other scenarios use `trace` and run once per repeat.

## Reading the report

The first table shows median per-repeat token and page counts. Rate is total hits
divided by total input tokens across repeats. Prefill counts all input tokens not
served from cache, including new user input. With one-token pages and sufficient
capacity, a follow-up typically needs 17 tokens (the last output plus a 16-token
turn). Compare this count before comparing TTFT.

Active excludes evictable pages. Resident includes them. Both are sampled peaks
after scheduler iterations, with the initial resident count included. End is
residency at completion. Evicted counts pages actually returned by runtime
evictions, excluding explicit flushes. These are page counts, not device bytes.

The second table pools individual request timings over all repeats. N counts
requests. TTFT runs from scheduler enqueue to the first token on the host,
including queueing. E2E ends at the last token. Time waiting outside the
concurrency window is excluded. P95 and P99 show a dash below 20 and 100 samples
respectively. These are minimum display thresholds, not a guarantee of precision.
Output tok/s is the median per-repeat throughput including prefill and scheduling.

## Reproducibility and diagnostics

Schema 3 writes one JSONL row per depth, repeat, scenario and cache state.
`request_input_tokens`, `hits`, `request_ttft_ms` and `request_latency_ms` are
parallel arrays in submission order. `ttft_ms` is that row's request median.
Earlier schema 2 measured first events from a common scenario start. Avoid
comparing its TTFT directly with schema 3. Apply the same benchmark and flags
on both revisions. Git HEAD excludes local edits. Check `input_sha256` before
comparing generated histories. It hashes ordered length-prefixed int32 inputs.

Use `--depths 2048 --check` to verify live KV addresses during the discarded
warm-up. On 8c6ba47 it stops at `regenerate: live KV slots changed for request 0`
before writing results. Omit the flag for timing that revision. The address
check alone cannot establish logit parity. Never gate CI on wall time.
