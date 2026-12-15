"""Check receipt rejection everywhere and run the probe in clean installs."""

import hashlib
import json
import os
import platform
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _observe(directory, run, python, archive, digest, module_digest):
    script = Path(__file__).resolve().parent / "tools" / "installed_tie.py"
    assert _sha(archive.read_bytes()) == digest
    commit = os.environ["TORCHZIMTOHRLI_TIE_COMMIT"]
    assert re.fullmatch("[0-9a-f]{40}", commit)
    result = subprocess.run(
        [python, "-I", script], cwd=directory, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr
    observed = json.loads(result.stdout)
    assert observed["schema"] == "installed-tie-v1"
    assert observed["module"] == "torchzimtohrli/_alignment.py"
    assert observed["module_sha256"] == module_digest
    assert observed["version"] == "0.9.0" and observed["device"] == "cpu"
    assert observed["python"] == platform.python_version()
    assert observed["torch"]
    receipt = {
        "run": run, "commit": commit, "archive_name": archive.name,
        "archive_sha256": digest, "observation": observed,
    }
    encoded = json.dumps(receipt, sort_keys=True, allow_nan=False, separators=(",", ":"))
    print("\nINSTALLED_TIE", encoded)
    return observed


def _check(observed):
    # Reconstruct the little-endian binary32 inputs without importing Torch.
    assert len(observed["rows"]) == 2
    zero, unique = observed["rows"]
    for row, name, last, costs in (
        (zero, "zero-features-3x128", 0.0, [0, 0, 0]),
        (unique, "unique-features-3x128", 1.0, [0, 1, 1]),
    ):
        features = bytes(2 * 128 * 4) + struct.pack("<f", last) + bytes(127 * 4)
        assert row["case"] == name and row["shape"] == [3, 128]
        assert row["reference_sha256"] == row["estimate_sha256"] == _sha(features)
        assert row["successors"] == costs
        assert row["path"] == row["diagnostic_path"]
        # JSON booleans otherwise compare equal to numeric 0 and 1.
        for value in (*row["successors"], row["distance"], row["similarity"]):
            assert type(value) in (int, float)
        for field in ("path", "diagnostic_path"):
            assert all(type(i) is int for pair in row[field] for i in pair)
        assert all(type(i) is int for i in row["terminal"])
        assert row["length"] == len(row["path"]) == 3
        assert row["path"][:2] == [[0, 0], [1, 1]]
        assert row["terminal"] == row["path"][-1]
        assert row["distance"] == 1 - row["similarity"] == 0
    assert unique["terminal"] == [2, 2]

    wave = observed["waveform"]
    assert wave["case"] == "first-31" and wave["sample_rate"] == 48_000
    assert wave["reference_sha256"] == _sha(struct.pack("<f", 0.75) + bytes(30 * 4))
    assert wave["estimate_sha256"] == _sha(bytes(31 * 4))
    assert all(type(wave[key]) in (int, float) for key in ("public_distance", "diagnostic_distance"))
    assert 0 < wave["public_distance"] == wave["diagnostic_distance"] <= 1
    assert zero["path"][2] == [2, 2], "zero-features-3x128 path[2] after (1, 1)"


def test_reject_altered_tie_observations():
    # Original wheel observation from verifyzimtohrli@b4f36d3, fixtures/installed-tie.jsonl.
    def row(case, digest, axial):
        return {
            "case": case, "shape": [3, 128],
            "reference_sha256": digest, "estimate_sha256": digest,
            "successors": [0.0, axial, axial], "length": 3, "terminal": [2, 2],
            "path": [[0, 0], [1, 1], [2, 2]], "diagnostic_path": [[0, 0], [1, 1], [2, 2]],
            "similarity": 1.0, "distance": 0.0,
        }

    zero = row(
        "zero-features-3x128",
        "80422bc3d307b4a25bdafcc84ac7fb01cb55a09810e8b0f37bb12e0edb5c48ca", 0.0,
    )
    unique = row(
        "unique-features-3x128",
        "d3f1231fb5562f3f78838e1bdfb32a1686d8d0e69b34998ae4e3ee0a67e11f05", 1.0,
    )
    wave = {
        "case": "first-31", "sample_rate": 48_000,
        "reference_sha256": "2590ceb142539e1933b812949682c224a63fac55951754fea9cc697e651f4293",
        "estimate_sha256": "7b8ec8dd836b564f0c85ad088fc744de820345204e154bc1503e04e9d6fdd9f1",
        "public_distance": 0.004815340042114258, "diagnostic_distance": 0.004815340042114258,
    }
    original = {"rows": [zero, unique], "waveform": wave}
    _check(original)
    wrong = [[0, 0], [1, 1], [2, 1]]
    for rows in (
        [zero], [zero, zero], [unique, zero],
        [zero | {"estimate_sha256": unique["estimate_sha256"]}, unique],
        [zero, unique | {"successors": [0, 0, 0]}],
        [zero | {"distance": False}, unique],
        [zero | {"diagnostic_path": wrong}, unique],
        [zero | {"path": [[0, 0], [True, 1], [2, 2]]}, unique],
    ):
        with pytest.raises(AssertionError):
            _check(original | {"rows": rows})
    with pytest.raises(AssertionError):
        _check(original | {"waveform": wave | {"public_distance": 0.5}})
    changed = zero | {"path": wrong, "diagnostic_path": wrong, "terminal": [2, 1]}
    with pytest.raises(AssertionError, match=r"zero-features-3x128 path\[2\]"):
        _check(original | {"rows": [changed, unique]})
    _check(original)


@pytest.mark.skipif(
    "TORCHZIMTOHRLI_INSTALLED_TIE" not in os.environ,
    reason="requires the clean distribution installation in tools/check_dist.py",
)
def test_installed_tie(tmp_path):
    mode = os.environ["TORCHZIMTOHRLI_INSTALLED_TIE"]
    assert mode in {"sdist", "pristine", "wheel"}
    # A fresh interpreter must ignore the working directory on every run.
    (tmp_path / "torchzimtohrli.py").write_text("raise RuntimeError('cwd shadow')\n")
    archive = Path(os.environ["TORCHZIMTOHRLI_TIE_ARCHIVE"])
    assert (mode == "sdist") == archive.name.endswith(".tar.gz")
    assert (mode == "wheel") == (archive.suffix == ".whl" and sys.version_info[:2] == (3, 13))
    digest = os.environ["TORCHZIMTOHRLI_TIE_ARCHIVE_SHA256"]
    module = os.environ["TORCHZIMTOHRLI_ALIGNMENT_SHA256"]
    original = _observe(tmp_path, "original", sys.executable, archive, digest, module)
    _check(original)
    if mode != "wheel":
        return

    changed_module = os.environ["TORCHZIMTOHRLI_TIE_MUTANT_SHA256"]
    changed_digest = os.environ["TORCHZIMTOHRLI_TIE_MUTANT_WHEEL_SHA256"]
    assert changed_digest != digest and changed_module != module
    changed = _observe(
        tmp_path, "changed", os.environ["TORCHZIMTOHRLI_TIE_MUTANT_PYTHON"],
        Path(os.environ["TORCHZIMTOHRLI_TIE_MUTANT_WHEEL"]), changed_digest, changed_module,
    )
    # Require the same check to identify the first wrong coordinate.
    with pytest.raises(AssertionError, match=r"zero-features-3x128 path\[2\]"):
        _check(changed)
    wrong_path = [[0, 0], [1, 1], [2, 1]]
    wrong = original["rows"][0] | {
        "path": wrong_path, "diagnostic_path": wrong_path, "terminal": [2, 1],
    }
    assert changed == original | {
        "module_sha256": changed_module, "rows": [wrong, original["rows"][1]],
    }
    restored = _observe(tmp_path, "restored", sys.executable, archive, digest, module)
    _check(restored)
    assert restored == original
