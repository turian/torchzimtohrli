"""Test stream scheduling and receipts without the private native binary."""

import hashlib
import json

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
        assert row["scores_sha256"] == hashlib.sha256(expected).hexdigest()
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


def test_native_directory_checked_before_allocating_stream(tmp_path):
    with pytest.raises(FileNotFoundError, match="expected one google extension"):
        google_stream.main([
            "--batch", "16", "--workers", "4", "--native-dir", str(tmp_path),
            "--google-sha256", "0" * 64,
        ])
