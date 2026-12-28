"""Check what the front-end gradient observer reports for the source tree."""

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch
from torch.utils.checkpoint import checkpoint


# PyTorch 2.4 refuses torch.func inside a checkpoint.
TRANSFORMS_UNDER_HOOKS = torch.__version__ >= "2.5"


def test_observer_returns_both_gradients_and_the_hand_derived_nodes():
    path = Path(__file__).resolve().parents[1] / "tools/verification/observe_front_end_gradient.py"
    spec = importlib.util.spec_from_file_location("observe_front_end_gradient", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    case = {
        "waveform": [0.5, -0.25, 0.125],
        "drive": [1.0, 0.0, 0.0],
        "energy": [[0.0] * 128],
    }
    report = mod.observe(json.dumps({"cases": [case]}).encode(), "cpu")
    ((plain, checkpointed, own_leaf, extra_score),) = [case.values() for case in report["cases"]]
    # The first drive sample adds one tap of each filter per input sample.
    taps = zip(mod._resonator._RESONATOR, mod._resonator._LINEAR)
    expected = [a + b for (a, b), _ in zip(taps, range(3))]
    assert plain["gradient"] == pytest.approx(expected, rel=1e-6)
    assert checkpointed["gradient"] == pytest.approx(expected, rel=1e-6)
    assert {"_ResonateBackward", "_FrameEnergyBackward"} <= set(plain["nodes"])
    through_jvp = [plain["derivative_of_backward"], checkpointed["derivative_of_backward"], own_leaf]
    if not TRANSFORMS_UNDER_HOOKS:
        assert through_jvp[1:] == [{"error": "RuntimeError"}] * 2
        del through_jvp[1:]
    for derivative in through_jvp:
        assert derivative["gradient"] == pytest.approx(expected, rel=1e-6)
    for terms, record in enumerate(extra_score["same_passes"], 1):
        ramps = [i / 64 for i in range(32 * terms)]
        assert record["ramps"] == ramps
        assert record["gradient"] == pytest.approx([math.cos(x) for x in ramps], abs=1e-6)
    errors = [record.get("error") for record in extra_score["extra_in_recomputation"]]
    # Before PyTorch 2.12 we do not compare the passes.
    assert errors == ["CheckpointError" if torch.__version__ >= "2.12" else None] * 2


def test_observer_sends_pairs_only_where_the_front_end_needs_them(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "tools/verification/observe_front_end_gradient.py"
    spec = importlib.util.spec_from_file_location("observe_front_end_gradient", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    samples = 1500
    case = {
        "waveform": [((7 * i) % 31 - 15) / 64 for i in range(samples)],
        "drive": [((5 * i) % 13 - 6) / 1024 for i in range(samples)],
        "energy": [[((frame + band) % 5 - 2) / 1024 for band in range(128)] for frame in range(3)],
    }
    raw = json.dumps({"cases": [case]}).encode()
    front_end = mod._front_end
    cotangents = (torch.tensor([case["drive"]]), torch.tensor([case["energy"]]))
    alone = {}
    for name, run in (
        ("plain", front_end),
        ("checkpointed", lambda x: checkpoint(front_end, x, use_reentrant=False)),
    ):
        leaf = torch.tensor([case["waveform"]], requires_grad=True)
        (gradient,) = torch.autograd.grad(run(leaf), leaf, cotangents)
        alone[name] = gradient[0].tolist()
    if TRANSFORMS_UNDER_HOOKS:
        alone["own_leaf"] = alone["plain"]

    # On CPU we still send one lane, so the gradients are exactly those of one lane.
    report = mod.observe(raw, "cpu")
    assert {name: report["cases"][0][name]["gradient"] for name in alone} == alone

    def pairs_only(waveforms):
        # The CUDA front end refuses an odd number of lanes. We do the same on CPU.
        if waveforms.shape[0] % 2:
            raise ValueError("cuda_fused requires nonempty pairs of waveforms")
        return front_end(waveforms)

    monkeypatch.setattr(mod, "_front_end", pairs_only)
    monkeypatch.setattr(mod, "_takes_pairs", lambda device: True, raising=False)
    paired = mod.observe(raw, "cpu")["cases"][0]
    for name, expected in alone.items():
        # Rounding may depend on the number of lanes, the partner's values must not.
        peak = max(map(abs, expected))
        assert paired[name]["gradient"] == pytest.approx(expected, rel=0, abs=1e-6 * peak)
