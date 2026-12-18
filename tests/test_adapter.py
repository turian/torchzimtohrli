"""Exercise the opt-in candidate worker through real staged files and tensors."""

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest
import torch
from scipy.io import wavfile

from integrations.audio_factors import score_pairs as worker
from torchzimtohrli import distance


def _stage(folder, key, reference, estimate, rate=48_000):
    row = {"pair_key": key, "item_key": None, "role": None}
    for name, samples in (("reference", reference), ("output", estimate)):
        path = folder / f"{key}-{name}.wav"
        wavfile.write(path, rate, samples)
        row[f"{name}_path"] = str(path)
        row[f"{name}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return row


def _manifest(folder, *rows):
    path = folder / "pairs.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_worker_preserves_pairs_channels_and_both_rejection_reasons(tmp_path):
    x = np.zeros((96, 2), dtype=np.float32)
    x[10, 0], x[45, 1] = 0.8, -0.625
    y = x.copy()
    y[:, 1] = 0
    a = _stage(tmp_path, "left", x, y)
    b = _stage(tmp_path, "right", x, x * np.array([0.25, 1], np.float32))
    b.update(reference_path=a["reference_path"], reference_sha256=a["reference_sha256"])
    c = _stage(tmp_path, "mono", x[:, 0].copy(), y[:, 0].copy())
    d = _stage(tmp_path, "both", x * 2, y * 2)
    e = _stage(tmp_path, "estimate", x, y * 2)
    pairs = _manifest(tmp_path, b, c, d, a, e)
    scores = tmp_path / "candidate.jsonl"
    replay = subprocess.run(
        [sys.executable, worker.__file__, "--pairs", pairs, "--scores", scores, "--timings"],
        stderr=subprocess.PIPE,
        check=True,
    )
    (timing,) = (json.loads(line) for line in replay.stderr.splitlines() if line.startswith(b"{"))
    assert set(timing) == {"torch_import_ns", "preflight_ns"}
    assert all(isinstance(ns, int) and ns >= 0 for ns in timing.values())
    rows = _read(scores)
    assert [row["pair_key"] for row in rows] == ["right", "mono", "both", "left", "estimate"]
    assert {row["metric_name"] for row in rows} == {
        "torchzimtohrli_0_9_2_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94"
    }
    for row in rows:
        assert set(row) == {"pair_key", "metric_name", "outputs"}
        assert set(row["outputs"]) == {"channel_distances"}
    for i, side in ((2, "reference"), (4, "estimate")):
        assert rows[i]["outputs"]["channel_distances"] == [
            {"value": None, "status": "ineligible", "reason": f"{side}_samples_outside_unit_range"}
        ] * 2
    expected = {}
    for row in (a, b, c):
        ref, est = [
            torch.from_numpy(wavfile.read(row[f"{k}_path"])[1].T.copy())
            for k in ("reference", "output")
        ]
        expected[row["pair_key"]] = distance(ref, est, reduction="none").tolist()
    assert expected["left"][0] != expected["left"][1]
    for i in (0, 1, 3):
        channels = rows[i]["outputs"]["channel_distances"]
        assert all(v["status"] == "scored" and v["reason"] is None for v in channels)
        assert [v["value"] for v in channels] == pytest.approx(expected[rows[i]["pair_key"]])
    # Change the order and remove all neighbors from each scoring call.
    worker.score_pairs(_manifest(tmp_path, e, a, d, c, b), scores, batch_size=1)
    for solo, prior in zip(_read(scores), reversed(rows), strict=True):
        assert solo["pair_key"] == prior["pair_key"]
        separate = solo["outputs"]["channel_distances"]
        together = prior["outputs"]["channel_distances"]
        for single, batch in zip(separate, together, strict=True):
            if single["status"] == "scored":
                assert single["value"] == pytest.approx(batch["value"])
            else:
                assert single == batch


def test_nonfinite_candidate_channel_isolates_one_pair(tmp_path, monkeypatch, capsys):
    from torchzimtohrli import _api

    # Only one channel of the middle pair matches. Inject a rare nonfinite
    # similarity there, upstream of the public scorer's finiteness check.
    ref = np.zeros((96, 2), np.float32)
    ref[10, 0], ref[45, 1] = 0.8, -0.625
    silent = np.zeros_like(ref)
    partial = silent.copy()
    partial[:, 0] = ref[:, 0]
    swapped = ref[:, ::-1].copy()
    rows = [
        _stage(tmp_path, "before", ref, silent),
        _stage(tmp_path, "bad", ref, partial),
        _stage(tmp_path, "after", swapped, silent),
    ]
    expected = [
        distance(torch.from_numpy(x.T), torch.from_numpy(silent.T), reduction="none").tolist()
        for x in (ref, swapped)
    ]
    assert expected[0] != expected[1]
    nsim = _api.nsim
    calls = []

    def inject_nonfinite(a, b, paths, lengths):
        similarity = nsim(a, b, paths, lengths)
        same = (a == b).flatten(1).all(1)
        calls.append((len(same), same.sum().item()))
        return similarity.masked_fill(same, float("nan"))

    monkeypatch.setattr(_api, "nsim", inject_nonfinite)
    scores = tmp_path / "scores"
    worker.score_pairs(_manifest(tmp_path, *rows), scores)
    assert calls == [(6, 1), (2, 0), (2, 1), (2, 0)]
    assert "nonfinite channel distance" in capsys.readouterr().err
    found = _read(scores)
    assert [row["pair_key"] for row in found] == ["before", "bad", "after"]
    assert found[1]["outputs"]["channel_distances"] == [
        {"status": "failed", "value": None, "reason": "candidate_scoring_error"}
    ] * 2
    for row, alone in zip((found[0], found[2]), expected, strict=True):
        channels = row["outputs"]["channel_distances"]
        assert all(v["status"] == "scored" and v["reason"] is None for v in channels)
        assert [v["value"] for v in channels] == pytest.approx(alone)


def test_bad_manifest_or_hash_never_replaces_previous_results(tmp_path):
    x = np.ones(33, dtype=np.float32)
    valid = _stage(tmp_path, "a", x, x)
    # Even an ineligible reference cannot excuse a stale estimate digest.
    stale = _stage(tmp_path, "b", 2 * x, x)
    stale["output_sha256"] = "0" * 64
    scores = tmp_path / "results"
    scores.write_text("original")
    for bad, reason in ((stale, "SHA-256"), (valid, "duplicate pair_key")):
        with pytest.raises(ValueError, match=reason):
            worker.score_pairs(_manifest(tmp_path, valid, bad), scores, batch_size=1)
        assert scores.read_text() == "original"
    with pytest.raises(ValueError, match="duplicate JSON field"):
        pairs = _manifest(tmp_path, valid)
        pairs.write_text('{"pair_key":"other",' + pairs.read_text()[1:])
        worker.score_pairs(pairs, scores)


def test_entire_inventory_precedes_decoding_and_each_snapshot_is_rechecked(tmp_path, monkeypatch):
    x = np.zeros(33, dtype=np.float32)
    first = _stage(tmp_path, "first", x, x)
    # Reusing both files does not excuse a stale digest on the second row.
    last = dict(first, pair_key="last", output_sha256="0" * 64)
    scores = tmp_path / "scores"
    scores.write_text("previous")
    decoded = []
    read = worker._channels
    replace_after_preflight = False

    def observe(path, digest):
        decoded.append(path)
        if replace_after_preflight:
            path.write_bytes(b"changed after preflight")
        return read(path, digest)

    monkeypatch.setattr(worker, "_channels", observe)
    with pytest.raises(ValueError, match="SHA-256"):
        worker.score_pairs(_manifest(tmp_path, first, last), scores, batch_size=1)
    assert not decoded and scores.read_text() == "previous"

    last["output_sha256"] = first["output_sha256"]
    pairs = _manifest(tmp_path, first, last)
    worker.score_pairs(pairs, scores, batch_size=1)
    result = _read(scores)
    assert [row["pair_key"] for row in result] == ["first", "last"]
    assert all(row["outputs"]["channel_distances"][0]["status"] == "scored" for row in result)

    # A successful inventory check cannot authorize different bytes at decode.
    replace_after_preflight = True
    with pytest.raises(ValueError, match="SHA-256"):
        worker.score_pairs(pairs, scores, batch_size=1)
    assert _read(scores) == result


@pytest.mark.parametrize(
    "reference,estimate,rate,reason",
    [
        ([0.1], [0.2], 44_100, "48 kHz"),
        ([[0.1, 0.2]], [0.2], 48_000, "mismatched"),
        ([0.1], [0.2, 0.3], 48_000, "mismatched"),
        ([0.1], [float("nan")], 48_000, "nonfinite"),
        ([0.1], [float("inf")], 48_000, "nonfinite"),
    ],
)
def test_invalid_staging(tmp_path, reference, estimate, rate, reason):
    row = _stage(
        tmp_path, "bad", np.asarray(reference, np.float32), np.asarray(estimate, np.float32), rate
    )
    valid = _stage(tmp_path, "good", np.ones(5, np.float32), np.zeros(5, np.float32))
    scores = tmp_path / "out"
    with pytest.raises(ValueError, match=reason):
        worker.score_pairs(_manifest(tmp_path, valid, row), scores, batch_size=1)
    assert not scores.exists()


def test_out_of_scope_duration_is_a_failed_row(tmp_path):
    # The public guard rejects this length before starting the sample recurrence.
    long = np.zeros(816_001, np.float32)
    short = np.zeros(22, np.float32)
    a = _stage(tmp_path, "long", long, long)
    b = _stage(tmp_path, "short", short, short)
    scores = tmp_path / "out"
    worker.score_pairs(_manifest(tmp_path, a, b), scores)
    failed, scored = _read(scores)
    assert failed["outputs"]["channel_distances"] == [
        {"status": "failed", "value": None, "reason": "candidate_scoring_error"}
    ]
    assert scored["outputs"]["channel_distances"][0]["status"] == "scored"
