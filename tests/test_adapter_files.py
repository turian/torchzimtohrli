"""Exercise staged file checks before any waveform decoding."""

import hashlib
import json

import pytest

from integrations.audio_factors import score_pairs as worker


def _inventory(folder, audio, digest):
    row = {
        "pair_key": "pair", "item_key": None, "role": None,
        "reference_path": str(audio), "reference_sha256": digest,
        "output_path": str(audio), "output_sha256": digest,
    }
    manifest = folder / "pairs.jsonl"
    manifest.write_text(json.dumps(row))
    return manifest


@pytest.mark.parametrize("target", ["manifest", "audio"])
def test_scores_symlink_cannot_replace_input(tmp_path, target):
    audio = tmp_path / "audio"
    audio.write_bytes(b"staged")
    manifest = _inventory(tmp_path, audio, hashlib.sha256(b"staged").hexdigest())
    scores = tmp_path / "scores"
    scores.symlink_to(manifest if target == "manifest" else audio)
    with pytest.raises(ValueError, match="overwrite"):
        worker.read_manifest(manifest, scores)
    assert scores.is_symlink()


def test_linked_audio_rechecked_at_decode(tmp_path):
    audio = tmp_path / "audio"
    audio.write_bytes(b"staged")
    link = tmp_path / "link"
    link.symlink_to(audio)
    manifest = _inventory(tmp_path, link, hashlib.sha256(b"staged").hexdigest())
    scores = tmp_path / "scores"
    (pair,) = worker.read_manifest(manifest, scores)
    audio.unlink()
    with pytest.raises(FileNotFoundError):
        worker.read_manifest(manifest, scores)
    audio.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        worker.read_manifest(manifest, scores)
    with pytest.raises(ValueError, match="regular file"):
        worker._verified_bytes(pair.reference, pair.reference_hash)


def test_non_regular_manifest(tmp_path):
    with pytest.raises(ValueError, match="regular file"):
        worker.read_manifest(tmp_path, tmp_path / "scores")
