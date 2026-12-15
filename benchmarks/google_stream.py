"""Time one pinned Google CPU stream per interpreter on the CUDA stream inputs."""

import argparse
import hashlib
import json
import math
import sys
import time
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from . import measure, stream
else:
    # Spawned workers need importable native_pair and load_native functions.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import measure
    import stream


def replay(inputs, reference, estimate, score):
    import numpy as np

    target, preds, hashes = inputs
    batch, channels, samples = reference.shape
    if len(hashes) != 4 * batch or len({tuple(pair) for pair in hashes}) != len(hashes):
        raise ValueError("expected four disjoint batches")

    def run(index):
        rows = slice(index * batch, (index + 1) * batch)
        reference[:] = target[rows]
        estimate[:] = preds[rows]
        # Include pool dispatch and result collection, exclude copies and hashing.
        start = time.perf_counter()
        values = score()
        elapsed = time.perf_counter() - start
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("invalid batch time")
        scores = measure.check_output(np.asarray(values, dtype="<f4"), (batch, channels))
        return dict(
            seconds=elapsed,
            inputs_sha256=hashlib.sha256(json.dumps(hashes[rows]).encode()).hexdigest(),
            scores_sha256=hashlib.sha256(scores).hexdigest(),
        )

    first, warm = run(0), run(0)
    if first["scores_sha256"] != warm["scores_sha256"]:
        raise ValueError("changed scores on replay")
    trials = [run(i) for i in range(1, 4)]
    return dict(
        first=first, warm=warm, trials=trials,
        **stream.summarize([row["seconds"] for row in trials], batch, samples),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(profile="google")
    parser.add_argument("--batch", type=int, required=True, choices=(16, 32))
    parser.add_argument("--workers", type=int, required=True, choices=(1, 4))
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--google-sha256", required=True)
    args = parser.parse_args(argv)
    args.native_dir = args.native_dir.resolve()
    measure.native_pins(args.profile, args.native_dir, args.google_sha256)
    samples = measure.SAMPLES["checkpoint"]
    inputs = measure.inputs(4 * args.batch, 2, samples)
    reference, estimate = (signal[:args.batch].copy() for signal in inputs[:2])
    report = dict(
        profile=args.profile, device="cpu", batch=args.batch, workers=args.workers,
        channels=2, samples=samples, training=False,
    )
    with ExitStack() as stack:
        score = measure.native_call(args, reference, estimate, stack, report)
        report.update(replay(inputs, reference, estimate, score))
    print(json.dumps(dict(report, status="MEASURED"), allow_nan=False))


if __name__ == "__main__":
    main()
