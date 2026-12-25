"""Time Google CPU and default CUDA scoring in one fresh process per width."""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from contextlib import ExitStack
from importlib.metadata import distribution
from pathlib import Path
from statistics import mean

if __package__:
    from . import measure
else:
    # The spawned Google workers must also be able to import measure.native_pair.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import measure


class Unavailable(RuntimeError):
    """A prerequisite for the paired measurement is missing."""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def batches(inputs, reference, estimate):
    """Reuse the buffers captured by native_call for both scorers."""
    target, preds, hashes = inputs
    batch = len(reference)
    if len(hashes) != 4 * batch or len({tuple(pair) for pair in hashes}) != len(hashes):
        raise measure.InvalidMeasurement("expected four disjoint batches")
    for index in (0, 0, 1, 2, 3):
        part = slice(index * batch, (index + 1) * batch)
        reference[:] = target[part]
        estimate[:] = preds[part]
        actual = [[digest(x), digest(y)] for x, y in zip(reference, estimate, strict=True)]
        if actual != hashes[part]:
            raise measure.InvalidMeasurement("staged input mismatch")
        yield index, digest(json.dumps(actual).encode())


def compare(google, cuda, batch):
    import numpy as np

    goal = measure.check_output(google, (batch, 2))
    scores = measure.check_output(cuda, (batch, 2))
    if goal.dtype != "<f8" or scores.dtype != "<f4":
        raise measure.InvalidMeasurement("unexpected score precision")
    error = np.abs(goal - scores)
    excess = error > 1e-6 + 1e-5 * np.abs(goal)
    if excess.any():
        pair, channel = map(int, np.argwhere(excess)[0])
        raise measure.InvalidMeasurement(
            f"channel cap exceeded at {pair=}, {channel=}, "
            f"google={float(goal[pair, channel])}, cuda={float(scores[pair, channel])}"
        )
    return dict(
        max_abs_error=float(error.max()),
        google_scores_sha256=digest(goal), cuda_scores_sha256=digest(scores),
    )


def observe_walks(stack):
    """Record each compiled alignment walk that actually launches, with its grid shape."""
    from torchzimtohrli import _alignment

    walk = getattr(_alignment, "_cuda_walk", None)
    if not callable(walk):
        raise Unavailable("installed scorer does not expose the compiled walk")
    launches = []

    def record(local, **options):
        launches.append(list(local.shape))
        return walk(local, **options)

    stack.callback(setattr, _alignment, "_cuda_walk", walk)
    _alignment._cuda_walk = record
    return launches


def scorer_order(row):
    """Alternate which scorer runs first, so neither always follows the other."""
    return ("google", "cuda") if row % 2 == 0 else ("cuda", "google")


def warm_drift(first, warm):
    """Compare two (Google, CUDA) score arrays for the same inputs.

    Google's CPU scorer must repeat its bits. CUDA gets the same cap as the
    comparison with Google.
    """
    import numpy as np

    if not np.array_equal(first[0], warm[0]):
        raise measure.InvalidMeasurement("Google scores changed on the warm replay")
    error = np.abs(np.asarray(warm[1], dtype="<f8") - first[1])
    if not (error <= 1e-6 + 1e-5 * np.abs(first[1])).all():
        raise measure.InvalidMeasurement("CUDA scores drifted on the warm replay")
    return dict(cuda_max_abs_difference=float(error.max()))


def timed_cuda(call, decisions, walks, count=1):
    import torch

    walks.clear()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = call()
    host = result.cpu()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if not result.is_cuda or decisions != ["cuda_fused"] * count:
        raise measure.InvalidMeasurement("unexpected CUDA dispatch")
    decisions.clear()
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise measure.InvalidMeasurement("invalid CUDA time")
    return host, dict(
        cuda_seconds=elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        walk_launches=list(walks),
    )


def run(args, stack, native):
    import numpy as np

    batch = args.batch
    samples = measure.SAMPLES["checkpoint"]
    x = np.empty((batch, 2, samples), dtype="<f4")
    y = np.empty_like(x)
    score = measure.native_call(args, x, y, stack, native)

    import torch
    import torchzimtohrli
    from torchzimtohrli._api import distance, distance_batch
    from torchzimtohrli._cuda_fused import available
    from torchzimtohrli.functional import zimtohrli

    package = distribution("torchzimtohrli")
    installed = package.locate_file("torchzimtohrli/__init__.py")
    if Path(torchzimtohrli.__file__).resolve() != installed.resolve():
        raise Unavailable("install the wheel outside the checkout")
    if not torch.cuda.is_available() or not available(torch.device("cuda")):
        raise Unavailable("fused CUDA unavailable")
    torch.set_num_threads(1)

    inputs = measure.inputs(4 * batch, 2, samples)
    target, preds = map(torch.from_numpy, (x, y))
    rows, controls = [], {}
    with torch.no_grad():
        decisions = measure.observe_dispatch(stack)
        walks = observe_walks(stack)
        repeated = []
        for row, (index, inputs_hash) in enumerate(batches(inputs, x, y)):
            order = scorer_order(row)
            for scorer in order:
                if scorer == "google":
                    start = time.perf_counter()
                    google = np.array(score(), dtype="<f8")
                    elapsed = time.perf_counter() - start
                    if not math.isfinite(elapsed) or elapsed <= 0:
                        raise measure.InvalidMeasurement("invalid Google time")
                else:
                    result, timing = timed_cuda(
                        lambda: zimtohrli(preds.cuda(), target.cuda()), decisions, walks
                    )
            rows.append(dict(
                inputs_sha256=inputs_hash, order=list(order), google_seconds=elapsed, **timing,
                **compare(google, result.numpy(), batch),
            ))
            if row < 2:
                repeated.append((google, result.numpy()))
            if row == 1:
                drift = warm_drift(*repeated)
            if index == 1:
                replay, controls["reference_first"] = timed_cuda(
                    lambda: distance_batch(target.cuda(), preds.cuda(), reduction="none"),
                    decisions, walks,
                )
                torch.testing.assert_close(replay, result, atol=1e-6, rtol=1e-5)
                if batch == 14:
                    sequential, controls["sequential"] = timed_cuda(
                        lambda: torch.stack([
                            distance(a.cuda(), b.cuda(), reduction="none")
                            for a, b in zip(target, preds, strict=True)
                        ]), decisions, walks, batch,
                    )
                    torch.testing.assert_close(sequential, result, atol=1e-6, rtol=1e-5)

    first, warm, *trials = rows
    summary = {}
    for name in ("google", "cuda"):
        times = [row[f"{name}_seconds"] for row in trials]
        stats = measure.stats(times, batch * samples / measure.RATE)
        del stats["seconds"]  # Already recorded alongside the input hashes.
        summary[name] = dict(mean_seconds=mean(times), **stats)
    return dict(
        first=first, warm=warm, warm_replay=drift, trials=trials, controls=controls,
        summary=summary,
        google_sha256=native["sha256"], wrapper_sha256=native["wrapper_sha256"],
        harness_sha256=digest(Path(__file__).read_bytes()),
        measure_sha256=digest(Path(measure.__file__).read_bytes()),
        scorer_sha256=measure.scorer_digest(installed.parent),
        torchzimtohrli=package.version, torch=torch.__version__, numpy=np.__version__,
        python=platform.python_version(), processor=measure.cpu_name(),
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        intraop=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda, driver=measure.nvidia_driver(),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        fp32_precision=measure.fp32_precision(torch.backends.cuda.matmul),
        backend="auto", resolved_backend="cuda_fused",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(profile="google")
    parser.add_argument("--batch", type=int, required=True, choices=measure.BATCHES)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--google-sha256", required=True)
    args = parser.parse_args(argv)
    args.workers = min(args.batch, 4)
    report = dict(
        batch=args.batch, workers=args.workers, channels=2, samples=measure.SAMPLES["checkpoint"],
        sample_rate=measure.RATE, recipe="zim-bench-v1",
    )
    native = {}
    try:
        args.native_dir = args.native_dir.resolve()
        with ExitStack() as stack:
            result = run(args, stack, native)
        output = json.dumps(dict(report, status="MEASURED", **result), allow_nan=False)
    except Exception as exc:
        blocked = isinstance(exc, (Unavailable, ImportError, FileNotFoundError, PermissionError))
        reason = type(exc).__name__
        if isinstance(exc, (Unavailable, measure.InvalidMeasurement)) or (
            not native and isinstance(exc, ValueError)
        ):
            reason = str(exc)
        report.update(status="BLOCKED" if blocked else "FAIL", reason=reason)
        print(json.dumps(report))
        return 2 if blocked else 1
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
