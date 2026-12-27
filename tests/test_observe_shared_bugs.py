"""Check what the shared-bug observer reports for the source tree, in three quick cases."""

import importlib.util
from pathlib import Path
import struct

import pytest
from torch.utils import checkpoint

pytest.importorskip("torchmetrics", reason="requires torchzimtohrli[metrics]")
if not hasattr(checkpoint, "create_selective_checkpoint_contexts"):
    pytest.skip("PyTorch 2.4 has no selective checkpoints", allow_module_level=True)


def _observer():
    path = Path(__file__).resolve().parents[1] / "tools/verification/observe_shared_bugs.py"
    spec = importlib.util.spec_from_file_location("observe_shared_bugs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_observer_reports_a_checkpoint_that_saves_and_changes_nothing():
    runs = _observer()._first_checkpoint(
        {"samples": 128, "noise_seed": 0, "saved_op": "aten.pow.Tensor_Tensor"})
    assert runs["first"].pop("saved") > 0
    assert runs["second"].pop("saved") > 0
    assert runs["plain"].pop("saved") == 0
    assert runs["first"] == runs["second"] == runs["plain"]
    assert struct.unpack(">d", bytes.fromhex(runs["plain"]["l1"]))[0] > 0


def test_observer_reports_the_metric_after_each_operation():
    rows = _observer()._running_sums({"states": [[2.0, 2]]})
    bits = [struct.pack(">d", x).hex() for x in (1.0, 2.0, 3.0, 0.75)]
    assert rows == [
        {"operation": "load_state_dict", "error": None, "sum": bits[1], "total": 2, "mean": bits[0]},
        {"operation": "merge_state", "error": None, "sum": bits[2], "total": 4, "mean": bits[3]},
    ]


def test_observer_reads_the_metric_after_functionalize():
    observed = _observer()._functionalized(
        {"samples": 128, "noise_seed": 0, "functionalized": ["merge_state", "reset"]})
    assert observed["rows"] == [
        {"operation": operation, "error": None, "wrapped": False, "total": total, "mean": observed["score"]}
        for operation, total in (("merge_state", 2), ("reset", 1))]
