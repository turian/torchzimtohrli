"""Exercise the opt-in candidate worker through real staged files and tensors."""

import hashlib
import json
import struct
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.io import wavfile

from integrations.audio_factors import score_pairs as worker
from torchzimtohrli._api import distance, distance_batch


EXPECTED_OUTPUT_KEYS = {
    "channel_distances",
    "reference_peak_absolute",
    "reference_samples_outside_unit_range",
    "estimate_peak_absolute",
    "estimate_samples_outside_unit_range",
}


def _f64_bits(value: float) -> bytes:
    return struct.pack("!d", value)


def _read_channels(path: str) -> torch.Tensor:
    data = wavfile.read(path)[1]
    if data.ndim == 1:
        data = data[:, None]
    return torch.from_numpy(data.T.copy())


def _assert_excursions(outputs: dict, expected: tuple[float, float, float, float]) -> None:
    for name, target in zip(worker.EXCURSION_OUTPUTS, expected, strict=True):
        entry = outputs[name]
        assert entry["status"] == "scored"
        assert entry["reason"] is None
        assert isinstance(entry["value"], float)
        assert _f64_bits(entry["value"]) == _f64_bits(target)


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


def test_worker_preserves_pairs_channels_and_clips_out_of_range_sides(tmp_path):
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
        "torchzimtohrli_0_9_3_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94"
    }
    for row in rows:
        assert set(row) == {"pair_key", "metric_name", "outputs"}
        assert set(row["outputs"]) == EXPECTED_OUTPUT_KEYS

    peak_08 = float(np.float32(0.8))
    peak_0625 = float(np.float32(0.625))
    peak_16 = float(np.float32(0.8) * np.float32(2.0))
    expected_excursions = {
        "right": (peak_08, 0.0, peak_0625, 0.0),
        "mono": (peak_08, 0.0, peak_08, 0.0),
        "both": (peak_16, 2.0, peak_16, 1.0),
        "left": (peak_08, 0.0, peak_08, 0.0),
        "estimate": (peak_08, 0.0, peak_16, 1.0),
    }

    expected = {}
    for row in (a, b, c, d, e):
        ref = _read_channels(row["reference_path"]).clamp(-1.0, 1.0)
        est = _read_channels(row["output_path"]).clamp(-1.0, 1.0)
        expected[row["pair_key"]] = distance_batch(
            ref.unsqueeze(0), est.unsqueeze(0), sample_rate=48_000, reduction="none"
        )[0].tolist()
    assert expected["left"][0] != expected["left"][1]
    for row in rows:
        channels = row["outputs"]["channel_distances"]
        assert all(v["status"] == "scored" and v["reason"] is None for v in channels)
        assert [v["value"] for v in channels] == pytest.approx(expected[row["pair_key"]])
        _assert_excursions(row["outputs"], expected_excursions[row["pair_key"]])

    # Verify the public library remains fail-closed on unclipped out-of-range inputs.
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        distance_batch(
            torch.from_numpy((x * 2).T.copy()).unsqueeze(0),
            torch.from_numpy((y * 2).T.copy()).unsqueeze(0),
            sample_rate=48_000,
            reduction="none",
        )

    # Change the order and remove all neighbors from each scoring call.
    worker.score_pairs(_manifest(tmp_path, e, a, d, c, b), scores, batch_size=1)
    for solo, prior in zip(_read(scores), reversed(rows), strict=True):
        assert solo["pair_key"] == prior["pair_key"]
        separate = solo["outputs"]["channel_distances"]
        together = prior["outputs"]["channel_distances"]
        for single, batch in zip(separate, together, strict=True):
            assert single["status"] == "scored" and single["reason"] is None
            assert single["value"] == pytest.approx(batch["value"])
        _assert_excursions(solo["outputs"], expected_excursions[solo["pair_key"]])
        assert [v["value"] for v in separate] == expected[solo["pair_key"]]


def test_clamp_matches_numpy_clip_bit_for_bit():
    f32 = np.float32
    max_subnormal = np.nextafter(f32(np.finfo(f32).tiny), f32(0.0))
    magnitudes = [
        f32(0.0),
        np.ldexp(f32(1.0), -149),
        max_subnormal,
        np.nextafter(f32(1.0), f32(0.0)),
        f32(32767 / 32768),
        f32(1.0),
        np.nextafter(f32(1.0), f32(2.0)),
        f32(1.557),
        np.finfo(f32).max,
    ]
    raw_np = np.array([val for m in magnitudes for val in (m, -m)], dtype=f32)
    expected_np = np.clip(raw_np, f32(-1.0), f32(1.0))

    raw_torch = torch.from_numpy(raw_np.copy())
    original_bits = raw_torch.view(torch.int32).clone()

    clamped_torch = raw_torch.clamp(-1.0, 1.0)
    expected_bits = torch.from_numpy(expected_np).view(torch.int32)
    assert torch.equal(clamped_torch.view(torch.int32), expected_bits)

    clipped = worker._clipped_side(raw_torch)
    assert torch.equal(clipped.samples.view(torch.int32), expected_bits)
    # Clamping is out-of-place and preserves the raw input buffer.
    assert torch.equal(raw_torch.view(torch.int32), original_bits)
    assert _f64_bits(clipped.peak_absolute) == _f64_bits(float(np.finfo(f32).max))
    assert clipped.samples_outside_unit_range == 6


def test_excursion_edge_cases_and_stereo_reduction(tmp_path):
    f32 = np.float32
    just_above = np.nextafter(f32(1.0), f32(2.0))

    # All -0.0 inputs must report +0.0 peak (cleared sign bit) and 0.0 count.
    neg_zero = np.full((32, 1), f32(-0.0), dtype=f32)
    # Boundary: +-1.0 is inside; +-(1 + 2^-23) is outside.
    unit_boundary = np.zeros((32, 1), dtype=f32)
    unit_boundary[0, 0], unit_boundary[1, 0] = f32(1.0), f32(-1.0)
    just_outside = np.zeros((32, 1), dtype=f32)
    just_outside[0, 0], just_outside[1, 0] = just_above, -just_above
    # Stereo combined reduction: peak from channel 1, count summed across both channels.
    stereo_ref = np.zeros((32, 2), dtype=f32)
    stereo_ref[2, 0], stereo_ref[5, 0] = f32(-1.5), f32(0.25)
    stereo_ref[3, 1], stereo_ref[7, 1] = f32(0.5), f32(2.25)
    stereo_est = np.zeros((32, 2), dtype=f32)
    stereo_est[4, 0], stereo_est[8, 1] = f32(0.375), f32(-0.75)

    rows_in = [
        _stage(tmp_path, "neg-zero", neg_zero, neg_zero),
        _stage(tmp_path, "boundary", unit_boundary, just_outside),
        _stage(tmp_path, "stereo", stereo_ref, stereo_est),
    ]
    scores = tmp_path / "scores.jsonl"
    worker.score_pairs(_manifest(tmp_path, *rows_in), scores, batch_size=1)
    found = _read(scores)

    _assert_excursions(found[0]["outputs"], (0.0, 0.0, 0.0, 0.0))
    _assert_excursions(found[1]["outputs"], (1.0, 0.0, float(just_above), 2.0))
    _assert_excursions(found[2]["outputs"], (2.25, 2.0, 0.75, 0.0))

    for row_in, row_out in zip(rows_in, found, strict=True):
        channels = row_out["outputs"]["channel_distances"]
        assert all(v["status"] == "scored" and v["reason"] is None for v in channels)
        ref = _read_channels(row_in["reference_path"])
        est = _read_channels(row_in["output_path"])
        expected = distance_batch(
            ref.clamp(-1.0, 1.0).unsqueeze(0),
            est.clamp(-1.0, 1.0).unsqueeze(0),
            sample_rate=48_000,
            reduction="none",
        )[0].tolist()
        assert [v["value"] for v in channels] == expected


def test_clipped_side_counts_exactly_beyond_float32_precision():
    # A float32 sum saturates at 2^24 = 16,777,216; int64 accumulation stays exact.
    count = (1 << 24) + 1
    expanded = torch.tensor([1.5], dtype=torch.float32).expand(1, count)
    clipped = worker._clipped_side(expanded)
    assert isinstance(clipped.samples_outside_unit_range, int)
    assert clipped.samples_outside_unit_range == count
    assert _f64_bits(float(clipped.samples_outside_unit_range)) == _f64_bits(float(count))
    assert _f64_bits(clipped.peak_absolute) == _f64_bits(1.5)


@pytest.mark.parametrize(
    "bad,reason",
    [
        (torch.tensor([0.5], dtype=torch.float64), "float32"),
        (torch.tensor([1], dtype=torch.int16), "float32"),
        (torch.empty((1, 0), dtype=torch.float32), "nonempty"),
        (torch.tensor([float("nan")], dtype=torch.float32), "finite"),
        (torch.tensor([float("inf")], dtype=torch.float32), "finite"),
        (torch.tensor([float("-inf")], dtype=torch.float32), "finite"),
    ],
)
def test_clipped_side_refuses_invalid_tensors(bad, reason):
    with pytest.raises(ValueError, match=reason):
        worker._clipped_side(bad)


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
    # Even an out-of-range reference cannot excuse a stale estimate digest.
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
    "reference,estimate,rate,dtype,reason",
    [
        ([0.1], [0.2], 44_100, np.float32, "48 kHz"),
        ([1], [2], 48_000, np.int16, "float32"),
        ([], [], 48_000, np.float32, "nonempty"),
        ([[0.1, 0.2, 0.3]], [[0.1, 0.2, 0.3]], 48_000, np.float32, "mono or stereo"),
        ([[0.1, 0.2]], [0.2], 48_000, np.float32, "mismatched"),
        ([0.1], [0.2, 0.3], 48_000, np.float32, "mismatched"),
        ([0.1], [float("nan")], 48_000, np.float32, "nonfinite"),
        ([0.1], [float("inf")], 48_000, np.float32, "nonfinite"),
        ([0.1], [float("-inf")], 48_000, np.float32, "nonfinite"),
    ],
)
def test_invalid_staging(tmp_path, reference, estimate, rate, dtype, reason):
    row = _stage(
        tmp_path, "bad", np.asarray(reference, dtype), np.asarray(estimate, dtype), rate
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


def test_score_pairs_rejects_wrong_installed_version(tmp_path, monkeypatch):
    assert worker.CANDIDATE == "0.9.3"
    x = np.zeros(33, dtype=np.float32)
    pairs = _manifest(tmp_path, _stage(tmp_path, "only", x, x))
    scores = tmp_path / "scores.jsonl"
    scores.write_text("original")
    for wrong in ("0.9.2", "0.9.4"):
        monkeypatch.setattr(worker, "version", lambda _name, v=wrong: v)
        with pytest.raises(ValueError, match=r"requires torchzimtohrli 0\.9\.3"):
            worker.score_pairs(pairs, scores)
        assert scores.read_text() == "original"


def test_load_candidate_version_rejects_standalone_or_foreign_checkout(tmp_path):
    assert worker._load_candidate_version(Path(worker.__file__)) == worker.CANDIDATE == "0.9.3"

    # Synthetic checkout layout passes with matching torchzimtohrli project metadata.
    synthetic_repo = tmp_path / "repo"
    synthetic_script = synthetic_repo / "integrations" / "audio_factors" / "score_pairs.py"
    synthetic_script.parent.mkdir(parents=True)
    synthetic_script.write_text("", encoding="utf-8")
    (synthetic_repo / "pyproject.toml").write_text(
        '[project]\nname = "torchzimtohrli"\nversion = "0.9.3"\n', encoding="utf-8"
    )
    assert worker._load_candidate_version(synthetic_script) == "0.9.3"

    # Planted standalone copy with no pyproject.toml raises a clear FileNotFoundError.
    standalone_script = tmp_path / "standalone" / "a" / "b" / "score_pairs.py"
    standalone_script.parent.mkdir(parents=True)
    standalone_script.write_text("", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing torchzimtohrli pyproject.toml"):
        worker._load_candidate_version(standalone_script)

    # Planted shallow path (< 3 parents) raises FileNotFoundError rather than IndexError.
    for shallow in (Path("/score_pairs.py"), Path("/no_such_dir/score_pairs.py")):
        with pytest.raises(FileNotFoundError, match="missing torchzimtohrli pyproject.toml"):
            worker._load_candidate_version(shallow)

    # Planted copy nested two levels inside another project is rejected rather than misread.
    foreign_repo = tmp_path / "foreign"
    foreign_script = foreign_repo / "metric_environments" / "zimtohrli" / "score_pairs.py"
    foreign_script.parent.mkdir(parents=True)
    foreign_script.write_text("", encoding="utf-8")
    (foreign_repo / "pyproject.toml").write_text(
        '[project]\nname = "audio-factors"\nversion = "1.2.3"\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"project\.name == 'torchzimtohrli'"):
        worker._load_candidate_version(foreign_script)

    # Planted missing/empty/non-string project.version is rejected.
    for bad_toml in (
        '[project]\nname = "torchzimtohrli"\n',
        '[project]\nname = "torchzimtohrli"\nversion = ""\n',
        '[project]\nname = "torchzimtohrli"\nversion = 93\n',
    ):
        (synthetic_repo / "pyproject.toml").write_text(bad_toml, encoding="utf-8")
        with pytest.raises(ValueError, match=r"project\.version"):
            worker._load_candidate_version(synthetic_script)

    # Planted pyproject.toml missing [project] (or with non-table project) is rejected.
    for missing_project in (
        "",
        "[build-system]\nrequires = []\n",
        'project = "torchzimtohrli"\n',
    ):
        (synthetic_repo / "pyproject.toml").write_text(missing_project, encoding="utf-8")
        with pytest.raises(ValueError, match=r"project\.name == 'torchzimtohrli'"):
            worker._load_candidate_version(synthetic_script)

    # Planted malformed TOML fails closed with tomllib.TOMLDecodeError.
    (synthetic_repo / "pyproject.toml").write_text(
        '[project\nname = "torchzimtohrli"\nversion = "0.9.3"\n', encoding="utf-8"
    )
    with pytest.raises(tomllib.TOMLDecodeError):
        worker._load_candidate_version(synthetic_script)
