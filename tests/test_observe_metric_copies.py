"""Check what the metric copy observer reports for the source tree."""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("torchmetrics", reason="requires torchzimtohrli[metrics]")


def test_observer_reports_right_copies_or_our_refusal():
    path = Path(__file__).resolve().parents[1] / "tools/verification/observe_metric_copies.py"
    spec = importlib.util.spec_from_file_location("observe_metric_copies", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = [[kind, transform] for kind in ("slots", "new_dict") for transform in ("none", "grad", "functionalize")]
    raw = json.dumps({"schema": "metric-copies-recipe-v1", "sum": 1.5, "total": 2, "copies": rows}).encode()
    seen = mod.observe_recipe(raw)["copies"]
    assert [[row["kind"], row["transform"]] for row in seen] == rows
    for row in seen[:-1]:
        assert row["error"] is None, row
        assert row["state"] == {"sum": "3ff8000000000000", "total": 2, "wrapped": False}, row
    assert seen[-1]["state"] is None
    assert "torchzimtohrli cannot copy this metric inside torch.func.functionalize" in seen[-1]["error"]
