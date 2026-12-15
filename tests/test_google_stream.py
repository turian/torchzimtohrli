"""Test stream scheduling and receipts, with an opt-in pinned native pool."""

import hashlib
import json
import math
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from benchmarks import google_stream, measure


@pytest.mark.parametrize("batch", [16, 32])
def test_first_replay_and_disjoint_trials(batch):
    inputs = measure.inputs(4 * batch, 2, 8)
    ref, est, hashes = inputs
    a, b = np.empty_like(ref[:batch]), np.empty_like(est[:batch])

    def read_buffers():
        return a[:, :, 0] - b[:, :, 0]

    result = google_stream.replay(inputs, a, b, read_buffers)
    rows = [result["first"], result["warm"], *result["trials"]]
    for row, index in zip(rows, (0, 0, 1, 2, 3), strict=True):
        part = slice(batch * index, batch * (index + 1))
        expected = ref[part, :, 0] - est[part, :, 0]
        assert row["inputs_sha256"] == hashlib.sha256(json.dumps(hashes[part]).encode()).hexdigest()
        assert row["scores_sha256"] == row["scores_f32_sha256"] == hashlib.sha256(expected).hexdigest()
        assert row["scores_f64_sha256"] == hashlib.sha256(expected.astype("<f8")).hexdigest()
    assert result["pairs_per_second"] == 3 * batch / sum(r["seconds"] for r in rows[2:])

    changed = iter((np.zeros((batch, 2)), np.ones((batch, 2))))
    with pytest.raises(ValueError, match="changed scores"):
        google_stream.replay(inputs, a, b, lambda: next(changed))
    last, hashes[-1] = hashes[-1], hashes[0]
    with pytest.raises(ValueError, match="disjoint"):
        google_stream.replay(inputs, a, b, read_buffers)
    hashes[-1] = last
    restored = google_stream.replay(inputs, a, b, read_buffers)
    assert restored["warm"]["scores_sha256"] == result["warm"]["scores_sha256"]


def test_native_replay_detects_one_bit_hidden_by_binary32():
    inputs = measure.inputs(4, 2, 8)
    a, b = (signal[:1].copy() for signal in inputs[:2])
    first = [[0.5, -0.0]]
    adjacent = [[math.nextafter(0.5, 1.0), -0.0]]
    changed = iter((first, adjacent))
    with pytest.raises(ValueError, match="changed scores"):
        google_stream.replay(inputs, a, b, lambda: next(changed))
    restored = google_stream.replay(inputs, a, b, lambda: first)["warm"]
    other = google_stream.replay(inputs, a, b, lambda: adjacent)["warm"]
    assert restored["scores_sha256"] == other["scores_sha256"]
    assert restored["scores_f32_sha256"] == hashlib.sha256(struct.pack("<ff", *first[0])).hexdigest()
    assert restored["scores_f64_sha256"] == hashlib.sha256(struct.pack("<dd", *first[0])).hexdigest()
    assert restored["scores_f64_sha256"] != other["scores_f64_sha256"]


def test_native_directory_checked_before_allocating_stream(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(measure, "inputs", lambda *args: pytest.fail("allocated stream"))
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("MKL_NUM_THREADS", "omit-this-value")
    args = [
        "--batch", "16", "--workers", "4", "--native-dir", str(tmp_path),
        "--google-sha256", "0" * 64,
    ]
    assert google_stream.main(args) == 2
    output = capsys.readouterr().out
    assert "omit-this-value" not in output and str(tmp_path) not in output
    blocked = json.loads(output)
    assert blocked["status"] == "BLOCKED" and blocked["phase"] == "native pins"
    assert "expected one google extension" in blocked["reason"]
    assert blocked["thread_env"]["OMP_NUM_THREADS"] == "4"
    source = Path(google_stream.__file__).read_bytes()
    assert blocked["harness_sha256"] == hashlib.sha256(source).hexdigest()
    assert blocked["numpy"] == np.__version__ and "trials" not in blocked

    (tmp_path / "_pyohrli.so").write_bytes(b"bad extension")
    (tmp_path / "pyohrli.py").write_bytes(b"bad wrapper")
    assert google_stream.main(args) == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["status"] == "FAIL" and failed["phase"] == "native pins"
    assert failed["reason"] == "unexpected native wrapper"
    assert "trials" not in failed and "pairs_per_second" not in failed


@pytest.mark.skipif(os.getenv("TORCHZIMTOHRLI_GOOGLE_STREAM") != "1", reason="opt-in native check")
def test_staged_worker_pool(monkeypatch, capsys):
    monkeypatch.setitem(measure.SAMPLES, "checkpoint", 512)
    assert google_stream.main([
        "--batch", "16", "--workers", "4", "--native-dir", os.environ["NATIVE_DIR"],
        "--google-sha256", os.environ["GOOGLE_SHA256"],
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "MEASURED" and report["workers"] == 4
    assert report["sha256"] == os.environ["GOOGLE_SHA256"]
    assert len(report["trials"]) == 3 and report["pairs_per_second"] > 0
    for key in ("inputs_sha256", "scores_f64_sha256", "scores_f32_sha256"):
        assert report["first"][key] == report["warm"][key]
