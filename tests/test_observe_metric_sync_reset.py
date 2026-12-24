"""Check what the metric sync and reset observer reports for the source tree."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("torchmetrics", reason="requires torchzimtohrli[metrics]")


def test_observer_reports_each_sequence():
    path = Path(__file__).resolve().parents[1] / "tools/verification/observe_metric_sync_reset.py"
    spec = importlib.util.spec_from_file_location("observe_metric_sync_reset", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    observed = mod.observe({
        "schema": "metric-sync-reset-recipe-v1",
        "local": {"sum": 20.0, "total": 2},
        "other": {"sum": 70.0, "total": 1},
        "samples": 4800,
    })
    assert observed == {
        "automatic": [30.0, 30.0],
        "local_first": {"local": 10.0, "synced": 30.0},
        "synced_first": {"synced": [30.0, 30.0], "unsync_error": None, "local": 10.0},
        "interrupted_reset": {"interrupted": True, "sum": 20.0, "total": 2},
        "interrupted_unsync": {"interrupted": True, "sum": 90.0, "total": 3},
        "while_synced": {
            name: {"error": "TorchMetricsUserError", "sum": 20.0, "total": 2}
            for name in ("update", "merge_state", "load_state_dict")
        },
    }
