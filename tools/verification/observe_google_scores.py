"""Score supplied mono binary32 pairs with a supplied build of Google's Pyohrli, without clipping.

Usage: `observe_google_scores.py BUILD PAIRS NAME...`. `BUILD` holds `pyohrli.py` and its
extension. `PAIRS` holds `NAME.reference` and `NAME.estimate`, little-endian binary32.
We print `loaded PATH SHA256` for both Google modules, then `score NAME VALUE` for each
pair. The verifier checks the build and judges the scores.

The public Google caller accepts samples outside [-1, 1], so we pass them through and
refuse only nonfinite samples, which must not reach the C++ extension.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np


def observe(build, pairs, names):
    sys.path.insert(0, str(build))
    import pyohrli

    for module in (pyohrli, sys.modules["_pyohrli"]):
        path = Path(module.__file__).resolve()
        print("loaded", path, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    metric = pyohrli.Pyohrli()
    if metric.sample_rate != 48000:
        raise ValueError("expected 48 kHz")
    for name in names:
        reference, estimate = (
            np.fromfile(pairs / f"{name}.{role}", dtype="<f4") for role in ("reference", "estimate")
        )
        if not (np.isfinite(reference).all() and np.isfinite(estimate).all()):
            raise ValueError(f"{name}: nonfinite waveform sample")
        # One line per pair, so a crash still names the last completed case.
        print("score", name, repr(float(metric.distance(reference, estimate))), flush=True)


if __name__ == "__main__":
    build, pairs = map(Path, sys.argv[1:3])
    observe(build.resolve(), pairs, sys.argv[3:])
