"""Check that the gradient observer records the public call it was given."""

import hashlib
import importlib.util
import json
from pathlib import Path
import struct

import pytest
import torch

from tools.probe_gradients import EPS, STEPS, seeded_signs, waveform_pair
from torchzimtohrli import zimtohrli


@pytest.fixture(scope="module")
def observer():
    path = Path(__file__).resolve().parents[1] / "tools/verification/observe_gradient.py"
    spec = importlib.util.spec_from_file_location("observe_gradient", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def words(x):
    raw = struct.pack(f"<{x.numel()}f", *x.tolist())
    return list(struct.unpack(f"<{x.numel()}I", raw))


def test_records_the_gradient_and_every_supplied_estimate(observer):
    reference, x = waveform_pair(1137)
    direction = torch.tensor(seeded_signs(1137))
    offsets = [0.0, *(s * h for h in STEPS for s in (-1, 1))]
    estimates = [x + h * direction for h in offsets]
    raw = json.dumps({"cases": {"signs": {
        "reference_bits": words(reference), "estimate_bits": [words(v) for v in estimates],
    }}}).encode()
    result = json.loads(json.dumps(observer.observe(raw), allow_nan=False))
    assert result["input_sha256"] == hashlib.sha256(raw).hexdigest()
    case = result["cases"]["signs"]

    leaf = x.clone().requires_grad_()
    (expected,) = torch.autograd.grad(zimtohrli(leaf, reference), leaf)
    assert case["gradient_bits"] == words(expected)
    assert case["gradient_call"] == case["rows"][0]["observation"]
    assert len(case["rows"]) == 9
    scores = []
    for estimate, row in zip(estimates, case["rows"]):
        digest = hashlib.sha256(struct.pack("<1137f", *estimate.tolist())).hexdigest()
        assert row["estimate_sha256"] == digest
        observation = row["observation"]
        score = zimtohrli(estimate, reference)
        assert observation["distance_bits"] == words(score[None])[0]
        scores.append(float(score))
        branch = observation["branch"]
        assert len(branch["nonlinear"]) == 3 * len(branch["path"]) * branch["bands"] + 1

    # Project independently onto the smallest rounded chord. A reversed gradient must miss it.
    slope = (scores[8] - scores[7]) / (2 * STEPS[-1])
    chord = estimates[8].double() - estimates[7].double()
    projection = float(expected.double() @ chord) / (2 * STEPS[-1])
    budget = 2 * EPS / STEPS[-1] + 0.005 * abs(slope)
    assert abs(projection - slope) <= budget < abs(-projection - slope)


def test_flags_keep_side_step_band_and_clamp_order(observer):
    branch = {
        "path": [[0, 0], [1, 1]], "bands": 3, "clamp": -1,
        "zero_variances": [[0, 1, 2], [1, 0, 1]], "structure_floor": [[1, 0]],
    }
    zero_reference = [0, 0, 0, 0, 0, 1]
    zero_estimate = [0, 1, 0, 0, 0, 0]
    floor = [0, 0, 0, 1, 0, 0]
    expected = [*zero_reference, *zero_estimate, *floor, 0]
    assert observer.flags(branch) == expected
    assert observer.flags({**branch, "clamp": 1})[-1] == 2


def test_a_tie_has_no_normalized_margin_and_large_operands_shrink_it(observer):
    # Silence makes every entry of the estimate a maximum.
    reference, x = waveform_pair(1137)
    assert observer.probe.observe(reference, torch.zeros_like(x))["normalized_margin"] == 0
    observed = observer.probe.observe(reference, x)
    margins = observed["margins"]
    smallest = min(v for m in margins.values() for v in (m if isinstance(m, list) else [m]))
    assert 0 < observed["normalized_margin"] <= smallest
