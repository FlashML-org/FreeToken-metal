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
    ]
    assert rows[0]["hits"] == [0]
    assert rows[1]["hits"][0] >= 192
    assert rows[-2]["input_tokens"] == 2 * (128 + 32)
    assert len(rows[-1]["hits"]) == 2
    for row in rows:
        assert row["prefill_tokens"] == row["input_tokens"] - sum(row["hits"])
        assert 0 <= row["resident_pages"] <= row["pages"]
        assert 0 < row["peak_active_pages"] <= row["pages"]


@pytest.mark.parametrize(
    "arguments",
    [
        ["--depths", "192,"],
        ["--capacity", "128"],
        ["--concurrency", "9"],
        ["--depths", "192", "--shared-prefix", "193"],
    ],
)
def test_invalid_trace(arguments: list[str]) -> None:
    result = subprocess.run([*COMMAND, *arguments], capture_output=True)
    assert result.returncode == 2
    assert b"error:" in result.stderr
