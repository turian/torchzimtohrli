"""Check observer orientation and input identity against the actual public call."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from torchzimtohrli import zimtohrli


def _score_law_observer():
    path = Path(__file__).resolve().parents[1] / "tools/verification/observe_score_laws.py"
    spec = importlib.util.spec_from_file_location("observe_score_laws", path)
    observer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(observer)
    return observer


def test_score_law_observer_requires_one_alignment_lane():
    lane = [[0.0], [1.0]]
    raw = json.dumps({"reference": [lane, lane], "estimate": [lane, lane]}).encode()
    with pytest.raises(ValueError, match="one alignment lane"):
        _score_law_observer().observe(raw)


def test_score_law_observer():
    observer = _score_law_observer()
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
    # Each cell alone, with rows indexing the reference and columns the prediction.
    for i, reference in enumerate(signals):
        for j, prediction in enumerate(signals):
            assert zimtohrli(prediction, reference).item() == measured["rows"][i][j]
    assert measured["single"] == measured["rows"][0][1]


def test_quiet_band_observer_orders_pairs_and_channels():
    path = Path(__file__).resolve().parents[1] / "tools/verification/observe_gpu_sweep.py"
    spec = importlib.util.spec_from_file_location("observe_gpu_sweep", path)
    observer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(observer)
    waves = torch.zeros(2, 2, 2820)
    # Asymmetric tie from test_batch.py. Swapping the arguments changes the score.
    a, b = waves[0]
    a[564] = b[1128] = 2**-21
    a[2202] = 0.5
    b.view(torch.int32)[2512] = 0x3F2C1860
    scores = [zimtohrli(y, x).item() for pair in waves for x in pair for y in pair]
    assert scores[1] != scores[2]
    result = observer.measure(waves, "torch")
    assert result["single"] == scores
    assert result["reversed_batch"] == scores[::-1]
    assert result["channels"] == [[v] for v in scores[::-1]]
