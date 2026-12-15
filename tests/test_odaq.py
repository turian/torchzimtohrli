"""Tiny offline controls for the ODAQ reader, never listening-test evidence."""

import hashlib
import json
import struct

import pytest

from benchmarks import odaq


def seal(stage, pairs):
    record = {"version": "odaq-v1-bsu", "sample_rate": 48000, "pairs": pairs}
    data = json.dumps(record).encode()
    (stage / "manifest.json").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def pairs(tmp_path):
    def encode(samples):
        raw = struct.pack(f"<{len(samples)}f", *samples)
        digest = hashlib.sha256(raw).hexdigest()
        (tmp_path / f"{digest}.f32le").write_bytes(raw)
        return digest

    cases = []
    for group in range(30):
        n = 32 + group % 2
        signal = [0.0] * (n - 1) + [1.0]
        reference = encode(signal * 2)
        estimates = [encode(signal + [0.0] * n), encode([0.0] * n + signal)]
        for condition in range(7):
            cases.append(
                {
                    "id": f"trial{group}/UN{condition}.5k.wav",
                    "reference_sha256": reference,
                    "estimate_sha256": estimates[condition % 2],
                    "samples_per_channel": n,
                    "channels": 2,
                }
            )
    return cases


def test_complete_run_preserves_ids_and_channels(tmp_path, pairs):
    digest = seal(tmp_path, pairs)
    output = tmp_path / "result.json"
    odaq.run(tmp_path, digest, output, "cpu")
    record = json.loads(output.read_bytes())
    rows = record.pop("rows")
    assert record == {"version": "odaq-v1-bsu", "manifest_sha256": digest, "profile": "torch"}
    assert [r["id"] for r in rows] == [p["id"] for p in pairs]
    for i, row in enumerate(rows):
        identical_channel = (i % 7) % 2
        distances = row["distances"]
        assert distances[identical_channel] < distances[1 - identical_channel]
    with pytest.raises(FileExistsError):
        odaq.run(tmp_path, digest, output, "cpu")


def test_exact_length_buckets(tmp_path, pairs):
    groups = list(odaq.batches(odaq.inventory(tmp_path, seal(tmp_path, pairs))))
    assert sum(map(len, groups)) == 210
    assert all(1 <= len(group) <= 14 for group in groups)
    assert all(len({p["samples_per_channel"] for p in group}) == 1 for group in groups)


@pytest.mark.parametrize(
    "change",
    [
        {"id": "trial0/UN1.5k.wav"},  # duplicate
        {"id": "new_trial/UN0.5k.wav"},  # group mismatch
        {"id": "trial0/reference.wav"},
        {"id": "../escape.wav"},
        {"reference_sha256": "0" * 64},
        {"estimate_sha256": "../escape"},
        {"samples_per_channel": True},
        {"channels": 1},
    ],
)
def test_invalid_inventory(tmp_path, pairs, change):
    pairs[0].update(change)
    with pytest.raises(ValueError):
        odaq.inventory(tmp_path, seal(tmp_path, pairs))


def test_manifest_and_pcm_checks(tmp_path, pairs):
    digest = seal(tmp_path, pairs)
    with pytest.raises(ValueError, match="SHA-256"):
        odaq.inventory(tmp_path, "0" * 64)
    output = tmp_path / "scores.json"
    path = tmp_path / (pairs[-1]["estimate_sha256"] + ".f32le")
    original = path.read_bytes()
    path.write_bytes(bytes(len(original)))
    with pytest.raises(ValueError, match="SHA-256"):
        odaq.run(tmp_path, digest, output, "cpu")
    assert not output.exists()
    path.write_bytes(original[:-4])
    with pytest.raises(ValueError, match="length"):
        odaq.checked(path, pairs[-1]["estimate_sha256"], len(original))
    other = path.rename(tmp_path / "elsewhere")
    path.symlink_to(other)
    with pytest.raises(ValueError, match="regular file"):
        odaq.checked(path, pairs[-1]["estimate_sha256"])


def test_out_of_range_estimate_preserves_operand_role(tmp_path, pairs):
    raw = struct.pack("<64f", *([0.0] * 63 + [1.5]))
    digest = hashlib.sha256(raw).hexdigest()
    (tmp_path / f"{digest}.f32le").write_bytes(raw)
    pairs[0]["estimate_sha256"] = digest
    output = tmp_path / "scores.json"
    with pytest.raises(ValueError, match="estimate samples"):
        odaq.run(tmp_path, seal(tmp_path, pairs), output, "cpu")
    assert not output.exists()
