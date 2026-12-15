"""Controls for the paired benchmark and an opt-in installed CUDA replay."""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from benchmarks import measure, paired


@pytest.mark.parametrize("width", measure.BATCHES)
def test_order_hashes_and_actual_staging(width):
    inputs = measure.inputs(4 * width, 2, 8)
    x, y, hashes = inputs
    reference, estimate = (np.empty_like(a[:width]) for a in (x, y))
    stream = paired.batches(inputs, reference, estimate)
    for (index, digest), expected in zip(stream, [0, 0, 1, 2, 3], strict=True):
        assert index == expected
        part = slice(index * width, (index + 1) * width)
        assert digest == hashlib.sha256(json.dumps(hashes[part]).encode()).hexdigest()
        assert np.array_equal(reference, x[part]) and np.array_equal(estimate, y[part])

    last, hashes[-1] = hashes[-1], hashes[0]
    with pytest.raises(measure.InvalidMeasurement, match="disjoint"):
        next(paired.batches(inputs, reference, estimate))
    hashes[-1] = last
    with pytest.raises(measure.InvalidMeasurement, match="staged input"):
        next(paired.batches((y, x, hashes), reference, estimate))


def test_cap_uses_unrounded_google_channels():
    # At a zero CUDA score, g = 1e-6 + 1e-5 * g is the acceptance boundary.
    boundary = 1e-6 / (1 - 1e-5)
    goal = np.array([[0.5, boundary - 1e-15]], dtype="<f8")
    changed = np.array([[0.5, boundary + 1e-15]], dtype="<f8")
    assert np.array_equal(goal.astype("<f4"), changed.astype("<f4"))
    scores = np.array([[0.5, 0.0]], dtype="<f4")
    initial = paired.compare(goal, scores, 1)
    assert initial["google_scores_sha256"] == hashlib.sha256(goal).hexdigest()
    assert initial["cuda_scores_sha256"] == hashlib.sha256(scores).hexdigest()
    with pytest.raises(measure.InvalidMeasurement, match="pair=0, channel=1"):
        paired.compare(changed, scores, 1)
    with pytest.raises(measure.InvalidMeasurement, match="pair=0, channel=0"):
        paired.compare(goal, scores[:, ::-1], 1)
    for invalid in (scores.T, scores + np.nan, scores.astype("<f8")):
        with pytest.raises(measure.InvalidMeasurement):
            paired.compare(goal, invalid, 1)


def test_bad_native_stage_never_reports_timings_or_paths(tmp_path, capsys):
    args = ["--native-dir", str(tmp_path), "--google-sha256", "0" * 64]
    assert paired.main([*args, "--batch", "1"]) == 2
    output = capsys.readouterr().out
    blocked = json.loads(output)
    assert blocked["status"] == "BLOCKED" and blocked["workers"] == 1
    assert str(tmp_path) not in output and "trials" not in blocked
    (tmp_path / "_pyohrli.so").write_bytes(b"bad extension")
    (tmp_path / "pyohrli.py").write_bytes(b"bad wrapper")
    assert paired.main([*args, "--batch", "14"]) == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["status"] == "FAIL" and failed["workers"] == 4
    assert failed["reason"] == "unexpected native wrapper"
    assert "summary" not in failed


@pytest.mark.skipif(os.getenv("TORCHZIMTOHRLI_PAIRED") != "1", reason="staged Google and CUDA")
def test_installed_checkpoint():
    raw = subprocess.check_output([
        sys.executable, "-I", paired.__file__, "--batch", "14",
        "--native-dir", os.environ["NATIVE_DIR"], "--google-sha256", os.environ["GOOGLE_SHA256"],
    ])
    report = json.loads(raw)
    assert report["status"] == "MEASURED" and report["resolved_backend"] == "cuda_fused"
    assert report["google_sha256"] == os.environ["GOOGLE_SHA256"]
    assert report["first"]["inputs_sha256"] == report["warm"]["inputs_sha256"]
    trials = report["trials"]
    assert len(trials) == 3 and len({r["inputs_sha256"] for r in [report["warm"], *trials]}) == 4
    for key in ("google", "cuda"):
        times = sorted(t[f"{key}_seconds"] for t in trials)
        stats = report["summary"][key]
        assert stats["mean_seconds"] == pytest.approx(sum(times) / 3)
        assert stats["median_seconds"] == times[1] and stats["p95_seconds"] == times[2]
        assert stats["audio_seconds_per_second"] == pytest.approx(112 / times[1])
    assert set(report["controls"]) == {"reference_first", "sequential"}
    assert all(row["peak_allocated_bytes"] > 0 for row in trials)
