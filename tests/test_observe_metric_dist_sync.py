"""Check what the two-rank metric observer reports for the source tree."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("torchmetrics", reason="requires torchzimtohrli[metrics]")


@pytest.mark.skipif(
    not (dist.is_available() and dist.is_gloo_available()) or sys.platform == "win32",
    reason="POSIX torch.distributed with the gloo backend is unavailable",
)
@pytest.mark.skipif(torch.__version__ < "2.8", reason="PyTorch before 2.8 can hang when it closes a gloo group")
def test_observer_reports_two_ranks():
    path = Path(__file__).resolve().parents[1] / "tools/verification/observe_metric_dist_sync.py"
    spec = importlib.util.spec_from_file_location("observe_metric_dist_sync", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    observed = mod.observe(json.dumps({
        "schema": "metric-dist-sync-recipe-v1",
        "samples": 24000,
        "levels": [[0.002, 0.02], [0.08, 0.3]],
    }).encode())
    scores = observed["scores"]
    means = [(scores[0][k] + scores[1][k]) / 2 for k in range(2)] + [sum(map(sum, scores)) / 4]
    # The verifier needs these three to differ to see which batches a mean pairs.
    assert min(abs(a - b) for a, b in zip(means, means[1:] + means[:1])) > 1e-4
    for rank, seen in enumerate(observed["ranks"]):
        assert seen["rejected"] == ("ValueError" if rank else None)
        for outcome in seen["matched"]:
            assert outcome["value"] == pytest.approx(means[0], abs=1e-9, rel=0)
