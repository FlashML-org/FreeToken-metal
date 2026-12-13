"""Exercise the prefix benchmark CLI without timing thresholds."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

COMMAND = [sys.executable, "-m", "benchmarks.e2e.bench_prefix_cache"]


def test_prefix_trace(tmp_path: Path) -> None:
    output = tmp_path / "trace.jsonl"
    subprocess.run(
        [
            *COMMAND,
            "--depths",
            "192",
            "--page-size",
            "4",
            "--shared-prefix",
            "128",
            "--concurrency",
            "2",
            "--repeats",
            "1",
            "--turns",
            "3",
            "--chunk-size",
            "64",
            "--output",
            str(output),
        ],
        check=True,
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["scenario"] for row in rows] == [
        "cold",
        "ordinary",
        "regenerate",
        "continue_new",
        "return_old",
        "shared",
        "follow_shared",
        "multi_turn_1",
        "multi_turn_2",
        "multi_turn_3",
    ]
    assert rows[0]["hits"] == [0]
    assert rows[1]["hits"][0] >= 192
    assert rows[5]["input_tokens"] == 2 * (128 + 32)
    assert len(rows[6]["hits"]) == 2
    assert [row["input_tokens"] for row in rows[-3:]] == [192, 220, 248]
    assert rows[-3]["hits"] == [0]
    assert rows[-1]["hits"][0] > 0
    for row in rows:
        assert row["chunk_size"] == 64
        assert row["cache_hit_rate"] == sum(row["hits"]) / row["input_tokens"]
        assert len(row["input_sha256"]) == 64
        assert row["prefill_tokens"] == row["input_tokens"] - sum(row["hits"])
        assert 0 <= row["resident_pages"] <= row["peak_resident_pages"] <= row["pages"]
        assert 0 < row["peak_active_pages"] <= row["pages"]


@pytest.mark.parametrize(
    "arguments",
    [
        ["--depths", "192,"],
        ["--capacity", "128"],
        ["--concurrency", "9"],
        ["--groups", "0"],
        ["--prompts-per-group", "0"],
        ["--suffix", "0"],
        ["--depths", "192,192"],
        ["--depths", "192", "--shared-prefix", "193"],
    ],
)
def test_invalid_trace(arguments: list[str]) -> None:
    result = subprocess.run([*COMMAND, *arguments], capture_output=True)
    assert result.returncode == 2
    assert b"error:" in result.stderr


def test_paired_prefix_groups(tmp_path: Path) -> None:
    output = tmp_path / "paired.jsonl"
    report = subprocess.check_output(
        [
            *COMMAND,
            "--depths",
            "192",
            "--groups",
            "2",
            "--prompts-per-group",
            "5",
            "--concurrency",
            "3",
            "--suffix",
            "19",
            "--page-size",
            "4",
            "--capacity",
            "4096",
            "--shared-cache",
            "both",
            "--repeats",
            "2",
            "--output",
            str(output),
        ],
        text=True,
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 18
    cold, warm = [row for row in rows if row["scenario"] == "shared" and row["repeat"] == 0]
    assert (cold["cache_state"], warm["cache_state"]) == ("cold", "warm")
    assert cold["input_sha256"] == warm["input_sha256"]
    assert cold["hits"][:2] == [0, 0]
    assert sum(cold["hits"][3:]) > 0
    assert warm["hits"][:2] == [192, 192]
    assert min(warm["hits"]) >= 192
    for row in (cold, warm):
        assert row["request_input_tokens"] == [211] * 10
        assert row["evicted_pages"] == 0
        assert len(row["request_ttft_ms"]) == 10
        for first, end in zip(row["request_ttft_ms"], row["request_latency_ms"], strict=True):
            assert 0 <= first <= end
    timing = next(
        line.split() for line in report.splitlines() if line.split()[:3] == ["shared", "warm", "20"]
    )
    assert timing[4] != "-" and timing[5] == "-"


def test_pressure_and_tail_latency(tmp_path: Path) -> None:
    output = tmp_path / "pressure.jsonl"
    report = subprocess.check_output(
        [
            *COMMAND,
            "--depths",
            "192",
            "--groups",
            "5",
            "--prompts-per-group",
            "20",
            "--concurrency",
            "2",
            "--page-size",
            "4",
            "--capacity",
            "512",
            "--shared-cache",
            "warm",
            "--repeats",
            "1",
            "--output",
            str(output),
        ],
        text=True,
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    shared = next(row for row in rows if row["scenario"] == "shared")
    assert shared["evicted_pages"] > 0
    assert len(shared["hits"]) == 100
    timing = next(
        line.split()
        for line in report.splitlines()
        if line.split()[:3] == ["shared", "warm", "100"]
    )
    assert float(timing[5]) >= float(timing[4])
