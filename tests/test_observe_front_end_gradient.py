"""Check what the front-end gradient observer reports for the source tree."""

import importlib.util
import json
from pathlib import Path

import pytest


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
    ((plain, checkpointed),) = [case.values() for case in report["cases"]]
    # The first drive sample adds one tap of each filter per input sample.
    taps = zip(mod._resonator._RESONATOR, mod._resonator._LINEAR)
    expected = [a + b for (a, b), _ in zip(taps, range(3))]
    assert plain["gradient"] == pytest.approx(expected, rel=1e-6)
    assert checkpointed["gradient"] == pytest.approx(expected, rel=1e-6)
    assert {"_ResonateBackward", "_FrameEnergyBackward"} <= set(plain["nodes"])
