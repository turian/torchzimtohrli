"""Check the Google score observer with a stand-in for Google's two modules."""

import hashlib
from pathlib import Path
import struct
import subprocess
import sys

OBSERVER = Path(__file__).resolve().parents[1] / "tools/verification/observe_google_scores.py"
# The score depends on which signal is the reference, so swapped roles are visible.
WRAPPER = """import _pyohrli

class Pyohrli:
    sample_rate = 48000

    def distance(self, reference, estimate):
        return _pyohrli.distance(reference, estimate)
"""
EXTENSION = """def distance(reference, estimate):
    return float(2 * reference.sum() + estimate.sum())
"""


def run(tmp_path, pairs, names):
    build = tmp_path / "build"
    build.mkdir(exist_ok=True)
    (build / "pyohrli.py").write_text(WRAPPER)
    (build / "_pyohrli.py").write_text(EXTENSION)
    for name, waves in pairs.items():
        for role, wave in zip(("reference", "estimate"), waves):
            (tmp_path / f"{name}.{role}").write_bytes(struct.pack(f"<{len(wave)}f", *wave))
    out = subprocess.run(
        [sys.executable, "-I", "-B", OBSERVER, build, tmp_path, *names],
        capture_output=True, text=True,
    )
    return build.resolve(), out


def test_records_loaded_files_and_scores_unclipped_pairs_in_call_order(tmp_path):
    build, out = run(tmp_path, {"a": ([1.0], [0.25]), "b": ([2.5, -0.5], [4.0, 0.0])}, ["b", "a"])
    assert out.returncode == 0, out.stderr
    loaded = [
        f"loaded {path} {hashlib.sha256(path.read_bytes()).hexdigest()}"
        for path in (build / "pyohrli.py", build / "_pyohrli.py")
    ]
    assert out.stdout.splitlines() == [*loaded, "score b 8.0", "score a 2.25"]


def test_stops_before_a_nonfinite_pair(tmp_path):
    for bad in (float("nan"), float("inf")):
        for pair in (([0.0], [bad]), ([bad], [0.0])):
            _, out = run(tmp_path, {"a": ([0.0], [0.5]), "b": pair}, ["a", "b"])
            assert out.returncode != 0 and "b: nonfinite waveform sample" in out.stderr
            assert out.stdout.splitlines()[2:] == ["score a 0.5"]
