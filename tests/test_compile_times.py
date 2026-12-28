# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "compile_times.py"


def test_each_mode_reports_a_first_and_a_later_call():
    done = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--backend", "eager", "--backward", "--seconds", "0.01", "--repeats", "1"],
        capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    rows = [json.loads(line) for line in done.stdout.splitlines()]
    assert [(row["mode"], row["start"]) for row in rows] == [
        ("plain", "empty cache"), ("scorer", "empty cache"), ("loss", "empty cache"), ("loss", "kept cache")]
    for row in rows:
        assert row["first_ms"] > 0 and row["later_ms"] > 0
        assert row["value_difference"] == 0 and row["same_gradient"] is True
        assert bool(row["compiled_graphs"]) == (row["mode"] == "loss")
