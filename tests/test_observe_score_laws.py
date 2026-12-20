"""Check observer orientation and input identity against the actual public call."""

import hashlib
import importlib.util
import json
from pathlib import Path

import torch

from torchzimtohrli import zimtohrli


def test_score_law_observer():
    path = Path(__file__).resolve().parents[1] / "tools/verification/observe_score_laws.py"
    spec = importlib.util.spec_from_file_location("observe_score_laws", path)
    observer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(observer)
    waves = [[0.5, -0.5, 0.0], [0.0] * 3, [0.25, 0.0, 0.25]]
    raw = json.dumps({
        "reference": [[[0.0], [1.0]]],
        "estimate": [[[1.0], [0.0]]],
        "exp": [0.0], "sqrt": [4.0],
        "values": [1.0, 2.0], "width": 1,
        "waves": {"mono": waves},
    }).encode()
    result = observer.observe(raw)
    assert result["input_sha256"] == hashlib.sha256(raw).hexdigest()
    assert len(result["calls"]) == 2
    assert len(result["path"]) == 2
    measured = result["scores"]["mono"]
    signals = torch.tensor(waves, dtype=torch.float32)
    expected = [zimtohrli(signals, x.expand_as(signals)).tolist() for x in signals]
    assert measured["rows"] == expected
    assert measured["reverse_first"] == expected[0][::-1]
    assert measured["single"] == zimtohrli(signals[1], signals[0]).item()
