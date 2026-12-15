"""Time one pinned Google CPU stream per interpreter on the CUDA stream inputs."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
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
        raise measure.InvalidMeasurement("expected four disjoint batches")

    def run(index):
        rows = slice(index * batch, (index + 1) * batch)
        reference[:] = target[rows]
        estimate[:] = preds[rows]
        # Include pool dispatch and result collection, exclude copies and hashing.
        start = time.perf_counter()
        values = score()
        elapsed = time.perf_counter() - start
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise measure.InvalidMeasurement("invalid batch time")
        scores = measure.check_output(np.asarray(values, dtype="<f8"), (batch, channels))
        with np.errstate(over="raise"):
            legacy = hashlib.sha256(scores.astype("<f4")).hexdigest()
        return dict(
            seconds=elapsed,
            inputs_sha256=hashlib.sha256(json.dumps(hashes[rows]).encode()).hexdigest(),
            scores_f64_sha256=hashlib.sha256(scores).hexdigest(),
            scores_f32_sha256=legacy,
            scores_sha256=legacy,
        )

    first, warm = run(0), run(0)
    if any(first[k] != warm[k] for k in ("scores_f64_sha256", "scores_f32_sha256")):
        raise measure.InvalidMeasurement("changed scores on replay")
    trials = [run(i) for i in range(1, 4)]
    return dict(
        first=first, warm=warm, trials=trials,
        **stream.summarize([row["seconds"] for row in trials], batch, samples),
    )


def thread_setting(name):
    value = os.getenv(name)
    if value is None or re.fullmatch(r"[0-9]{1,6}(?:,[0-9]{1,6}){0,7}", value):
        return value
    return "unrecorded"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(profile="google")
    parser.add_argument("--batch", type=int, required=True, choices=(16, 32))
    parser.add_argument("--workers", type=int, required=True, choices=(1, 4))
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--google-sha256", required=True)
    args = parser.parse_args(argv)
    samples = measure.SAMPLES["checkpoint"]
    report = dict(
        profile=args.profile, device="cpu", batch=args.batch, workers=args.workers,
        channels=2, samples=samples, sample_rate=measure.RATE, training=False,
    )
    phase = "preflight"
    try:
        import numpy as np

        report.update(
            harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            python=platform.python_version(), numpy=np.__version__,
            platform=platform.platform(), processor=measure.cpu_name(),
            affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            thread_env={key: thread_setting(key) for key in (
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            )},
        )
        args.native_dir = args.native_dir.resolve()
        phase = "native pins"
        measure.native_pins(args.profile, args.native_dir, args.google_sha256)
        phase = "setup"
        inputs = measure.inputs(4 * args.batch, 2, samples)
        reference, estimate = (signal[:args.batch].copy() for signal in inputs[:2])
        with ExitStack() as stack:
            score = measure.native_call(args, reference, estimate, stack, report)
            phase = "replay"
            timings = replay(inputs, reference, estimate, score)
        output = json.dumps(dict(report, status="MEASURED", **timings), allow_nan=False)
    except Exception as exc:
        blocked = isinstance(exc, (FileNotFoundError, PermissionError, ImportError))
        reason = type(exc).__name__
        if isinstance(exc, measure.InvalidMeasurement) or (
            phase == "native pins" and isinstance(exc, (ValueError, FileNotFoundError))
            and not getattr(exc, "filename", None)
        ):
            reason = str(exc)
        report.update(status="BLOCKED" if blocked else "FAIL", phase=phase, reason=reason)
        print(json.dumps(report, allow_nan=False))
        return 2 if blocked else 1
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
