"""Compare host-scope measure.py Google CPU and functional CUDA diagnostics.

The ratio is median Google wall time divided by median functional wall time.
We check the synthetic inputs and recorded observations. Build provenance
and numerical qualification require independent evidence.
"""

import argparse
import hashlib
import json
import math
import re
import statistics
import struct
import sys
from array import array
from pathlib import Path

# Reviewed measure.py and native pins. Recheck the schema when the harness changes.
HARNESS = "9c10cb33c252ebf09af35e72393850932be8594242600fbe0ebd448e4b320a8d"
BEFORE_LOOPS = "2b15fadac05fea6749e76be61dfc7dcf3b50a9fc98bb625d3b9453c9d90083f5"
PREVIOUS_DISPATCH = "bcc7d2e06d972a6f8bde5285112196c007e1c85b9aa0959f7b937fdea2470905"
BEFORE_DISPATCH = "cd14f90454d55f84526ab4c70ef9e27982f33e4de8d113221456accc28068c0a"
PREVIOUS_HARNESS = "ae3ab4acc7eb61809061b7d4f26480455af39dcc25bdea0276b06cea8aa6a404"
DISPATCH_HARNESSES = {PREVIOUS_DISPATCH, BEFORE_LOOPS, HARNESS}
BATCHES_BY_HARNESS = {
    PREVIOUS_HARNESS: (1, 2, 8, 14, 32),
    BEFORE_DISPATCH: (1, 2, 8, 14, 16, 32),
    PREVIOUS_DISPATCH: (1, 2, 8, 14, 16, 32),
    BEFORE_LOOPS: (1, 2, 8, 14, 16, 32),
    HARNESS: (1, 2, 8, 14, 16, 32),
}
WRAPPER = "60e5b898692db1a81c3167b8f79fc83dd1493d71638571beec390f8d3cc57c27"
CHALLENGE = "12ff9334b8ea5685fd058411a198263cfad5c7220ff56eb7e35646f955e27dfd"
# Every field measure.py can write in a completed Google run, plus the optional mode.
# An allowed list also rejects Torch fields that the harness gains later.
GOOGLE_FIELDS = frozenset("""
    affinity audio_seconds_per_second case cgroup_peak_bytes channel_distances device dtype
    extension first_call_seconds harness_sha256 largest_child_peak_rss_bytes median_seconds mode
    numerical_parity numpy output_dtype p95_seconds pair_sha256 pair_sha256_order
    parent_peak_rss_bytes platform processor profile python recipe repeated_distances repeats
    sample_rate schema scope seconds setup_seconds sha256 shape speedup staging_seconds status
    synchronization thread_env timer unmeasured_profiles warmup workers wrapper_sha256
""".split())
SAMPLES = {"latency": 512, "checkpoint": 384_000, "stress": 480_000}


def _require(ok, field):
    if not ok:
        raise ValueError(f"invalid or unmatched {field}")


def _unique(items):
    obj = dict(items)
    _require(len(obj) == len(items), "JSON fields")
    return obj


def _finite(text):
    number = float(text)
    _require(math.isfinite(number), "JSON number")
    return number


def read_report(path):
    return json.loads(
        path.read_bytes(),
        object_pairs_hook=_unique,
        parse_float=_finite,
        parse_constant=_finite,
    )


def _hashes(batch, channels, samples):
    """Independently reconstruct the exact zim-bench-v1 little-endian PCM."""
    for pair in range(batch):
        reference, estimate = hashlib.sha256(), hashlib.sha256()
        for channel in range(channels):
            seed = f"zim-bench-v1/{pair}/{channel}".encode("ascii")
            words = array("h")
            words.frombytes(hashlib.shake_256(seed).digest(4 * samples))
            if sys.byteorder == "big":
                words.byteswap()
            a, b = memoryview(words)[:samples], memoryview(words)[samples:]
            # Both dyadic fractions are exactly representable in binary32.
            x = array("f", (v / 32768 for v in a))
            y = array("f", ((6 * v + n) / 262144 for v, n in zip(a, b, strict=True)))
            if sys.byteorder == "big":
                x.byteswap()
                y.byteswap()
            reference.update(x)
            estimate.update(y)
        yield [reference.hexdigest(), estimate.hexdigest()]


def _positive(value):
    return type(value) in (float, int) and 0 < value < math.inf


def _validate(row, *, google):
    _require(isinstance(row, dict), "report")
    fixed = dict(
        schema=1,
        status="MEASURED",
        repeated_distances="EXACT",
        speedup="BLOCKED",
        numerical_parity="UNMEASURED",
        recipe="zim-bench-v1",
        sample_rate=48_000,
        dtype="<f4",
        scope="host",
        timer="time.perf_counter",
        pair_sha256_order=["reference", "estimate"],
    )
    shape = row.get("shape")
    _require(
        isinstance(shape, list) and len(shape) == 3 and all(type(n) is int for n in shape),
        "shape",
    )
    batch, channels, samples = shape
    harness = row.get("harness_sha256")
    _require(isinstance(harness, str) and harness in BATCHES_BY_HARNESS, "harness_sha256")
    _require(batch in BATCHES_BY_HARNESS[harness] and channels in (1, 2), "batch or channels")
    case = row.get("case")
    _require(isinstance(case, str) and samples == SAMPLES.get(case), "case length")
    _require(samples <= 384_000 or batch * channels <= 28, "stress extent")
    if google:
        _require(GOOGLE_FIELDS.issuperset(row), "Google report fields")
    if not google and harness in DISPATCH_HARNESSES:
        fixed["backend"] = "auto"
        # The reviewed automatic selector always uses eager Torch for short inputs.
        allowed = ("torch",) if samples < 4096 else ("torch", "cuda_fused")
        _require(row.get("resolved_backend") in allowed, "resolved_backend")
    else:
        _require("backend" not in row and "resolved_backend" not in row, "backend metadata")
    for name in ("workers", "warmup", "repeats"):
        _require(type(row.get(name)) is int, name)
    _require(
        1 <= row["workers"] <= batch and row["warmup"] >= 0 and row["repeats"] > 0, "counts"
    )
    if google:
        fixed.update(
            profile="google",
            device="cpu",
            output_dtype="<f8",
            wrapper_sha256=WRAPPER,
            synchronization="synchronous CPU return",
        )
        _require(row.get("mode", "host") in ("host", "portable"), "Google mode")
        _require(row.get("sha256") != CHALLENGE, "Google extension")
        digests = ("sha256",)
    else:
        fixed.update(
            profile="functional",
            device="cuda",
            workers=1,
            output_dtype="<f4",
            api="torchzimtohrli.functional.zimtohrli",
            operand_order=["estimate", "reference"],
            inference_mode=True,
            ambient_autocast=False,
            synchronization="torch.cuda.synchronize before and after each call",
            call_shape=[batch, samples] if channels == 1 else shape,
        )
        _require(row.get("mode", "cuda") == "cuda", "functional mode")
        digests = ("scorer_sha256", "torch_build_sha256")
    for key, value in fixed.items():
        actual = row.get(key)
        _require(type(actual) is type(value) and actual == value, key)
    if not google:
        _require(all(type(n) is int for n in row["call_shape"]), "call shape")
    for key in digests:
        _require(isinstance(row.get(key), str) and re.fullmatch("[0-9a-f]{64}", row[key]), key)

    times = row.get("seconds")
    _require(
        isinstance(times, list) and len(times) == row["repeats"] and all(map(_positive, times)),
        "seconds",
    )
    median = statistics.median(times)
    for key in (
        "first_call_seconds",
        "staging_seconds",
        "setup_seconds",
        "median_seconds",
        "p95_seconds",
        "audio_seconds_per_second",
    ):
        _require(_positive(row.get(key)), key)
    _require(row["median_seconds"] == median, "median")
    _require(row["p95_seconds"] == sorted(times)[math.ceil(0.95 * len(times)) - 1], "p95")
    _require(
        row["audio_seconds_per_second"] == (batch * samples / 48_000) / median, "throughput"
    )

    values = row.get("channel_distances")
    _require(isinstance(values, list) and len(values) == batch, "distance batch")
    for scores in values:
        _require(isinstance(scores, list) and len(scores) == channels, "distance channels")
        for value in scores:
            _require(type(value) is float and 0 <= value <= 1, "distance")
            if not google:
                _require(
                    struct.unpack("<f", struct.pack("<f", value))[0] == value, "binary32 score"
                )


def compare(google, functional):
    """Return aggregate diagnostics only. No raw scores or host metadata escape."""
    _validate(google, google=True)
    _validate(functional, google=False)
    for key in ("harness_sha256", "shape", "warmup", "repeats", "pair_sha256"):
        _require(google.get(key) == functional.get(key), key)
    shape = google["shape"]
    hashes = google.get("pair_sha256")
    _require(isinstance(hashes, list) and len(hashes) == shape[0], "PCM hash count")
    for pair, expected in zip(hashes, _hashes(*shape), strict=True):
        _require(pair == expected, "PCM hashes")
    differences = [
        abs(a - b)
        for left, right in zip(
            google["channel_distances"], functional["channel_distances"], strict=True
        )
        for a, b in zip(left, right, strict=True)
    ]
    ratio = google["median_seconds"] / functional["median_seconds"]
    _require(_positive(ratio), "ratio")
    result = {
        "schema": "timing-comparison-v1",
        "status": "DESCRIPTIVE",
        "harness_sha256": google["harness_sha256"],
        "shape": shape,
        "google_workers": google["workers"],
        "warmup": google["warmup"],
        "repeats": google["repeats"],
        "channel_count": len(differences),
        "unequal_channels": sum(d != 0 for d in differences),
        "max_abs_difference": max(differences),
        "mean_abs_difference": statistics.fmean(differences),
        "google_median_seconds": google["median_seconds"],
        "functional_median_seconds": functional["median_seconds"],
        "google_over_functional_median_seconds": ratio,
        "numerical_parity": "UNMEASURED",
        "speedup": "BLOCKED",
    }
    # Reports from before dispatch was observed cannot say which backend ran.
    for key in ("backend", "resolved_backend"):
        result[key] = functional.get(key, "UNRECORDED")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("google", type=Path)
    parser.add_argument("functional", type=Path)
    args = parser.parse_args(argv)
    try:
        result = compare(read_report(args.google), read_report(args.functional))
    except (OSError, ValueError, TypeError, ArithmeticError, RecursionError):
        print(
            "Comparison blocked by unreadable, invalid or unmatched reports.", file=sys.stderr
        )
        return 2
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
