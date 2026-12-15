"""Localize CPU variation on the two public 31-sample controls."""

import json
import os
import subprocess
from pathlib import Path

import torch

from benchmarks.measure import scorer_digest
from tools.replay_controls import CPU_CONTROLS, INVENTORY_SHA256, cpu_settings, score_word, sha256
from torchzimtohrli import _api, _filterbank
from torchzimtohrli._nsim import nsim
from torchzimtohrli._perceptual import scale_fingerprint
from torchzimtohrli.functional import zimtohrli


def _digest(*values):
    for x in values:
        assert x.device.type == "cpu" and x.dtype == torch.float32 and torch.isfinite(x).all()
    return sha256(b"".join(x.numpy().astype("<f4", copy=False).tobytes() for x in values))


def _observe(reference, estimate):
    # Use the same [channel, sample] call as the complete synthetic-v1 replay.
    score = zimtohrli(estimate, reference, fs=48_000)
    assert score.shape == (1,) and score.dtype == torch.float32 and score.device.type == "cpu"
    trace = _api._diagnose(reference[None], estimate[None])
    assert score_word(score.item()) == score_word(trace.distances.item())
    assert trace.drive.shape == (2, 31) and trace.energy.shape == (2, 1, 128)
    assert trace.lengths.tolist() == [1] and trace.paths.tolist() == [[[0, 0]]]
    scale = scale_fingerprint(trace.reference, trace.estimate)
    windows = {}
    similarity = nsim(
        trace.scaled_reference, trace.scaled_estimate, trace.paths, trace.lengths, trace=windows,
    )
    assert score_word(similarity.item()) == score_word(trace.similarity.item())
    return {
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


@torch.inference_mode()
def test_cpu_witness(monkeypatch):
    settings = cpu_settings()
    cases = {}
    for name, lane, index, amplitude in (("first-31", 0, 0, 0.75), ("final-31", 1, 30, -0.75)):
        pair = torch.zeros(2, 1, 31)
        pair[lane, 0, index] = amplitude
        ref_hash, est_hash, google = CPU_CONTROLS[name]
        assert tuple(map(_digest, pair)) == (ref_hash, est_hash)
        original = _observe(*pair)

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
    if os.environ.get("TORCHZIMTOHRLI_CPU_WITNESS") == "1":
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True,
        ).strip()
        report = {
            "revision": revision, "scorer_sha256": scorer_digest(Path(_api.__file__).parent),
            "inventory_sha256": INVENTORY_SHA256, "settings": settings, "benchmark_pairs": 0,
            "coefficients": _digest(*_filterbank._coefficients(torch.device("cpu"))),
            "cases": cases,
        }
        print("\nCPU_WITNESS", json.dumps(report, allow_nan=False, separators=(",", ":")))
