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
from torchzimtohrli._alignment import alignment_trace
from torchzimtohrli._nsim import STRUCTURE_FLOOR, nsim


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


def relative(a, b):
    return abs(a - b) / max(1, abs(a), abs(b))


def test_each_margin_is_divided_by_its_own_operands(observer):
    """Recompute every margin one decision at a time from the unscaled operands."""
    signs = torch.tensor(seeded_signs(5 * 564))
    blocks = torch.arange(5 * 564) // 564
    loud = signs * (1 + (7 * blocks + 3) % 8) / 16
    for reference, x, larger in ((loud, loud.roll(573) / 8, 0), (loud / 8, loud.roll(573), 1)):
        observed = observer.probe.observe(reference, x)
        trace, _ = observer.probe._diagnose_backend(
            reference[None, None], x[None, None], backend="torch"
        )
        peaks, winners, expected = [], [], {}
        for spectrogram in (trace.reference, trace.estimate):
            values = [abs(v) for v in spectrogram.flatten().tolist()]
            second, first = sorted(values)[-2:]
            peaks.append((first, relative(first, second)))
            winners.append(values.index(first))
        expected["maxima"] = min(gap for _, gap in peaks)
        expected["scale"] = relative(peaks[0][0], peaks[1][0])
        route = alignment_trace(trace.scaled_reference, trace.scaled_estimate)
        steps = int(route.lengths[0])
        costs = [sorted(v)[:2] for v in route.successors[0, : steps - 1].tolist()]
        expected["walk"] = min(relative(a, b) for a, b in costs)
        stats = {}
        nsim(trace.scaled_reference, trace.scaled_estimate, trace.paths, trace.lengths, trace=stats)
        base = stats["structure_base"][0, :steps].flatten().tolist()
        expected["structure"] = min(relative(v, STRUCTURE_FLOOR) for v in base)
        variances = torch.stack([stats[k][0, :steps] for k in ("var_a", "var_b")])
        expected["variance"] = min(relative(v, 0) for v in variances.flatten().tolist())
        raw = float(stats["pre_clamp"][0])
        expected["clamp"] = min(relative(raw, 0), relative(raw, 1))
        assert observed["normalized_margins"] == pytest.approx(expected, rel=1e-6)

        # Without the division these gaps would be larger, so the check can fail.
        for name in ("maxima", "scale", "walk"):
            gap = observed["margins"][name]
            assert expected[name] < 0.9 * (min(gap) if isinstance(gap, list) else gap)
        record = observer.record(observed)
        assert record["margin"] == min(observed["normalized_margins"].values())
        assert record["branch"]["maxima"] == winners
        assert winners[0] != winners[1]
        assert record["branch"]["scale"] == ("reference_larger", "estimate_larger")[larger]


def test_a_tied_maximum_leaves_no_margin(observer):
    reference, _ = waveform_pair(1137)
    observed = observer.probe.observe(reference, torch.zeros(1137))
    assert observer.record(observed)["margin"] == observed["normalized_margins"]["maxima"] == 0


def test_records_each_batched_gradient_row_and_each_lane_alone(observer):
    reference, x = waveform_pair(1137)
    references = [[reference, -reference], [reference / 2, -reference / 2]]
    estimates = [[x, -x], [x / 2, -x / 4]]
    raw = json.dumps({"cases": {}, "batches": {"lanes": {
        "reference_bits": [[words(v) for v in row] for row in references],
        "estimate_bits": [[words(v) for v in row] for row in estimates],
    }}}).encode()
    batch = json.loads(json.dumps(observer.observe(raw), allow_nan=False))["batches"]["lanes"]
    assert batch["shape"] == [2, 2, 1137]
    assert batch["score_shape"] == [2, 2]
    lanes = [v for row in estimates for v in row]
    flat = torch.cat(lanes)
    assert batch["estimate_sha256"] == hashlib.sha256(
        struct.pack(f"<{flat.numel()}f", *flat.tolist())
    ).hexdigest()

    leaf = torch.stack([torch.stack(row) for row in estimates]).requires_grad_()
    scores = zimtohrli(leaf, torch.stack([torch.stack(row) for row in references])).flatten()
    assert batch["distance_bits"] == words(scores.detach())
    for k, (score, row) in enumerate(zip(scores, batch["gradient_bits"])):
        (expected,) = torch.autograd.grad(score, leaf, retain_graph=True)
        assert row == words(expected.flatten())
        x_k, reference_k = lanes[k].clone().requires_grad_(), references[k // 2][k % 2]
        score_k = zimtohrli(x_k, reference_k)
        (alone,) = torch.autograd.grad(score_k, x_k)
        assert batch["alone"][k] == {
            "distance_bits": words(score_k.detach()[None])[0], "gradient_bits": words(alone),
        }
