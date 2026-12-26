"""Localize CPU variation on the two public 31-sample controls."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

from benchmarks.measure import scorer_digest
from test_coefficient_replay import _terms
from test_replay_controls import stage
from tools import replay_controls
from tools.replay_controls import CPU_CONTROLS, INVENTORY_SHA256, cpu_settings, score_word, sha256
from torchzimtohrli import _api, _filterbank
from torchzimtohrli._nsim import nsim
from torchzimtohrli._perceptual import scale_fingerprint
from torchzimtohrli.functional import zimtohrli


_BANDS = (0, 5, 20, 21, 22, 63, 64, 127)
_SAMPLES = (0, 1, 29, 30, 31, 119, 281, 282, 563)


def _digest(*values):
    for x in values:
        assert x.device.type == "cpu" and x.dtype == torch.float32 and torch.isfinite(x).all()
    return sha256(b"".join(x.numpy().astype("<f4", copy=False).tobytes() for x in values))


def _component(values, indices):
    return {
        "sha256": _digest(values),
        "words": {str(i): score_word(values[i].item()) for i in indices},
    }


def _components(coefficients):
    result = {}
    for name, values in coefficients._asdict().items():
        window = name in ("weight", "complement")
        assert values.shape == ((564,) if window else (128,))
        result[name] = _component(values, _SAMPLES if window else _BANDS)
        if window:
            # The two 31-sample cases never read offsets 31 through 563.
            result[name]["used_sha256"] = _digest(values[:31])
    return result


@pytest.mark.parametrize("index", [14, 119])
def test_cpu_witness_locates_window_change(index):
    # One unsampled position in the consumed prefix and one sampled position
    # outside it. Neither the saved words nor the full hash alone separates them.
    original = _filterbank._coefficients(torch.device("cpu"))
    baseline = _components(original)
    weight = original.weight.clone()
    weight[index] = torch.nextafter(weight[index], weight.new_tensor(1.0))
    changed = _components(original._replace(weight=weight))
    assert [key for key in baseline if changed[key] != baseline[key]] == ["weight"]
    a, b = baseline["weight"], changed["weight"]
    assert a["sha256"] != b["sha256"]
    assert (a["used_sha256"] != b["used_sha256"]) == (index == 14)
    if index == 119:
        assert [i for i in a["words"] if a["words"][i] != b["words"][i]] == ["119"]
        assert int(b["words"]["119"], 16) == int(a["words"]["119"], 16) + 1
    else:
        assert a["words"] == b["words"]
    weight[index] = original.weight[index]
    assert _components(original._replace(weight=weight)) == baseline


def test_cpu_selection_ignores_unrelated_and_unselected_files(tmp_path, monkeypatch):
    inventory, directory = stage(tmp_path, monkeypatch, 31)
    selected = replay_controls.preflight(inventory, directory, cpu_diagnostic=True)
    other = tmp_path / "other"
    other.mkdir()
    extra_inventory, extra_files = stage(other, monkeypatch, 1)
    extras = replay_controls.preflight(extra_inventory, extra_files)
    # Interleave the two exports so neither a prefix nor a contiguous slice selects the pair.
    first, final = json.loads(inventory.read_bytes())
    before, between = json.loads(extra_inventory.read_bytes())
    inventory.write_text(json.dumps([before, first, between, final]))
    monkeypatch.setattr(replay_controls, "INVENTORY_SHA256", sha256(inventory.read_bytes()))
    for path in extra_files.iterdir():
        (directory / path.name).write_text("invalid JSON")
    unrelated = directory / "unrelated.json"
    unrelated.write_text("invalid JSON")

    assert replay_controls.preflight(inventory, directory, cpu_diagnostic=True) == selected
    with pytest.raises(ValueError, match="unexpected synthetic-v1 files"):
        replay_controls.preflight(inventory, directory)
    unrelated.unlink()
    with pytest.raises(json.JSONDecodeError):
        replay_controls.preflight(inventory, directory)
    for path in extra_files.iterdir():
        (directory / path.name).write_bytes(path.read_bytes())
    assert replay_controls.preflight(inventory, directory) == [
        extras[0], selected[0], extras[1], selected[1],
    ]
    assert replay_controls.preflight(inventory, directory, cpu_diagnostic=True) == selected


def _observe(reference, estimate, *, coefficient_calls=None):
    # Use the same [channel, sample] call as the complete synthetic-v1 replay.
    score = zimtohrli(estimate, reference, fs=48_000)
    assert score.shape == (1,) and score.dtype == torch.float32 and score.device.type == "cpu"
    if coefficient_calls is not None:
        assert coefficient_calls == [score.device], "expected one public coefficient lookup"
    trace = _api._diagnose(reference[None], estimate[None])
    assert score_word(score.item()) == score_word(trace.distances.item())
    assert trace.drive.shape == (2, 31) and trace.energy.shape == (2, 1, 128)
    assert trace.lengths.tolist() == [1] and trace.paths.tolist() == [[[0, 0]]]
    scale = scale_fingerprint(trace.reference, trace.estimate)
    windows = {}
    similarity = nsim(
        trace.scaled_reference,
        trace.scaled_estimate,
        trace.paths,
        trace.lengths,
        trace=windows,
        validate_operands=True,
    )
    assert score_word(similarity.item()) == score_word(trace.similarity.item())
    return {
        "observation_origin": "diagnostic_replay",
        "drive": _digest(trace.drive),
        "energy": _digest(trace.energy),
        "perceptual": _digest(trace.reference, trace.estimate),
        "winners": scale.indices[0].tolist(),
        "branch": scale.branch.item(),
        "scale": _digest(scale.maxima, scale.factors),
        "scaled": _digest(trace.scaled_reference, trace.scaled_estimate),
        "path": trace.paths[0].tolist(),
        "means": _digest(windows["mean_a"], windows["mean_b"]),
        "moments": _digest(windows["var_a"], windows["var_b"], windows["cov"]),
        "intensity": _digest(windows["intensity"]),
        "structure_base": _digest(windows["structure_base"]),
        "structure": _digest(windows["structure"]),
        "pre_clamp": score_word(windows["pre_clamp"].item()),
        "similarity": score_word(similarity.item()),
        "candidate_word": score_word(score.item()),
    }


def _revision():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True,
    ).strip()


@torch.inference_mode()
def test_cpu_witness(monkeypatch):
    settings = cpu_settings()
    cpu = torch.device("cpu")
    coefficients = _filterbank._coefficients(cpu)
    components = _components(coefficients)
    cases = {}
    for name, lane, index, amplitude in (("first-31", 0, 0, 0.75), ("final-31", 1, 30, -0.75)):
        pair = torch.zeros(2, 1, 31)
        pair[lane, 0, index] = amplitude
        ref_hash, est_hash, google = CPU_CONTROLS[name]
        assert tuple(map(_digest, pair)) == (ref_hash, est_hash)
        original = _observe(*pair)
        assert original["observation_origin"] == "diagnostic_replay"

        # A small positive energy on the silent lane rounds away when the
        # much larger noise floor is added. Score-only comparison misses it.
        def corrupt_silent_energy(*args, **kwargs):
            energy = _filterbank.frame_energy(*args, **kwargs)
            energy[1 - lane, 0, 0] = 2**-10
            return energy

        with monkeypatch.context() as fault:
            fault.setattr(_api, "frame_energy", corrupt_silent_energy)
            broken = _observe(*pair)
        assert [key for key in original if original[key] != broken[key]] == ["energy"]
        assert _observe(*pair) == original
        cases[name] = {"native_word": google, **original}

    assert cpu_settings() == settings
    assert _components(_filterbank._coefficients(cpu)) == components
    if os.environ.get("TORCHZIMTOHRLI_CPU_WITNESS") == "1":
        terms = _terms(cpu)
        report = {
            "observation_origin": "diagnostic_replay",
            "revision": _revision(), "scorer_sha256": scorer_digest(Path(_api.__file__).parent),
            "inventory_sha256": INVENTORY_SHA256, "settings": settings, "benchmark_pairs": 0,
            "coefficients": _digest(*coefficients), "coefficient_components": components,
            "coefficient_inputs": {
                "observation_origin": "independent_reconstruction",
                "bandwidth": _component(terms["bandwidth"], _BANDS),
                "angle": _component(terms["angle"], _BANDS),
                "exponent": _component(terms["exponent"], _SAMPLES),
            },
            "cases": cases,
        }
        print("\nCPU_WITNESS", json.dumps(report, allow_nan=False, separators=(",", ":")))
