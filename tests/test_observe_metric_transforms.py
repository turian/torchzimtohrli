"""Check what the metric transform observer reports for the source tree."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("torchmetrics", reason="requires torchzimtohrli[metrics]")


def test_observer_reports_plain_state_after_each_operation():
    path = Path(__file__).resolve().parents[1] / "tools/verification/observe_metric_transforms.py"
    spec = importlib.util.spec_from_file_location("observe_metric_transforms", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    observed = mod.observe({
        "schema": "metric-transforms-recipe-v1",
        "samples": 1024,
        "shift": 5,
        "gain": 0.65,
    })
    assert observed["forward_gradient"] == {"nonzero": True, "matches_backward": True}
    assert len(observed["cases"]) == 16
    for case in observed["cases"]:
        refused = case["operation"] == "refused_unsync"
        assert case["error"] == ("TorchMetricsUserError" if refused else None), case
        assert not case["wrapped"] and not case["deepcopy_error"] and not case["pickle_error"], case
