"""Measure one implementation in a fresh interpreter. See docs/benchmark.md."""

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import multiprocessing
import os
import platform
import re
import resource
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

RATE = 48_000
BATCHES = (1, 2, 8, 14, 16, 32)
SAMPLES = {"latency": 512, "checkpoint": 8 * RATE, "stress": 10 * RATE}
NATIVE = {"google": "pyohrli", "challenge": "zimtohrli"}
TORCH_APIS = {
    "functional": "torchzimtohrli.functional.zimtohrli",
    "batch": "torchzimtohrli._api.distance_batch",
    "sequential": "torchzimtohrli._api.distance",
}
WRAPPER = "60e5b898692db1a81c3167b8f79fc83dd1493d71638571beec390f8d3cc57c27"
CHALLENGE = "12ff9334b8ea5685fd058411a198263cfad5c7220ff56eb7e35646f955e27dfd"


class InvalidMeasurement(ValueError):
    """The scorer returned unusable or irreproducible observations."""


def inputs(batch, channels, samples):
    """Generate paired, little-endian binary32 lanes with stable prefixes across B."""
    import numpy as np

    x = np.empty((batch, channels, samples), dtype="<f4")
    y = np.empty_like(x)
    hashes = []
    for i in range(batch):
        for c in range(channels):
            seed = f"zim-bench-v1/{i}/{c}".encode()
            data = hashlib.shake_256(seed).digest(4 * samples)
            wave, noise = np.frombuffer(data, dtype="<i2").reshape(2, samples)
            x[i, c] = wave.astype("<f4") / 32768
            y[i, c] = x[i, c] * 0.75 + noise.astype("<f4") / 262144
        hashes.append([hashlib.sha256(signal[i]).hexdigest() for signal in (x, y)])
    return x, y, hashes


def stats(durations, audio_seconds):
    """Wall-clock seconds. Nearest-rank p95 includes slow outliers for small n."""
    if not durations or any(t <= 0 or not math.isfinite(t) for t in durations):
        raise ValueError("expected positive finite timings")
    mid = statistics.median(durations)
    return {
        "seconds": durations,
        "median_seconds": mid,
        "p95_seconds": sorted(durations)[math.ceil(0.95 * len(durations)) - 1],
        "audio_seconds_per_second": audio_seconds / mid,
    }


def check_output(values, shape, expected=None):
    import numpy as np

    actual = np.asarray(values)
    if actual.shape != shape or not np.isfinite(actual).all():
        raise InvalidMeasurement("invalid channel distances")
    if expected is not None and not np.array_equal(actual, expected):
        pair, channel = np.argwhere(actual != expected)[0]
        raise InvalidMeasurement(f"changed distance at {pair=}, {channel=}")
    return actual.copy()


def native_pins(profile, directory, digest):
    if directory is None:
        raise FileNotFoundError(f"{profile} requires --native-dir")
    wrapper = directory / (NATIVE[profile] + ".py")
    extensions = list(directory.glob("_pyohrli*.so"))
    if len(extensions) != 1 or not wrapper.is_file():
        raise FileNotFoundError(f"expected one {profile} extension and {wrapper.name}")
    if hashlib.sha256(wrapper.read_bytes()).hexdigest() != WRAPPER:
        raise ValueError("unexpected native wrapper")
    actual = hashlib.sha256(extensions[0].read_bytes()).hexdigest()
    if profile == "google":
        if not digest or actual == CHALLENGE or actual != digest:
            raise ValueError("Google extension needs its independent --google-sha256")
    elif actual != CHALLENGE:
        raise ValueError("challenge extension digest mismatch")
    return extensions[0], actual


def load_native(profile, directory, digest):
    global _metric
    extension, _ = native_pins(profile, directory, digest)
    if "_pyohrli" in sys.modules or NATIVE[profile] in sys.modules:
        raise RuntimeError("run one native profile per interpreter")
    sys.path.insert(0, str(directory))
    for name, expected in (
        ("_pyohrli", extension),
        (NATIVE[profile], directory / (NATIVE[profile] + ".py")),
    ):
        spec = importlib.util.find_spec(name)
        if not spec or not spec.origin or Path(spec.origin).resolve() != expected.resolve():
            raise RuntimeError(f"unexpected import path for {name}")
    wrapper = importlib.import_module(NATIVE[profile])
    _metric = wrapper.Pyohrli()
    if _metric.sample_rate != RATE:
        raise ValueError("unexpected native sample rate")


def native_pair(pair):
    return [_metric.distance(a, b) for a, b in zip(*pair, strict=True)]


def native_call(args, x, y, stack, report):
    params = args.profile, args.native_dir, args.google_sha256
    extension, digest = native_pins(*params)
    report.update(extension=extension.name, sha256=digest, wrapper_sha256=WRAPPER)
    if args.workers == 1:
        load_native(*params)
        return lambda: list(map(native_pair, zip(x, y, strict=True)))
    pool = stack.enter_context(
        ProcessPoolExecutor(
            args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=load_native,
            initargs=params,
        )
    )
    return lambda: list(pool.map(native_pair, zip(x, y, strict=True)))


def driver_release(output):
    # The driver is system-wide. Accept one version even on a multi-GPU host.
    versions = {line.strip() for line in output.splitlines() if line.strip()}
    if len(versions) == 1:
        version = versions.pop()
        if re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}", version):
            return version
    return None


def nvidia_driver():
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            timeout=3,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None
    return driver_release(raw)


def cuda_runtime_version(torch):
    """Query the runtime linked to the already loaded Torch extension on Linux."""
    import ctypes

    if not sys.platform.startswith("linux"):
        return None
    try:
        library = ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)
        query = library.cudaRuntimeGetVersion
        query.argtypes = [ctypes.POINTER(ctypes.c_int)]
        query.restype = ctypes.c_int
        value = ctypes.c_int()
        if query(ctypes.byref(value)) == 0 and value.value > 0:
            return value.value
    except (AttributeError, OSError):
        pass
    return None


def scorer_digest(directory):
    """Bind the record to the actual installed Python sources, without their local paths."""
    digest = hashlib.sha256()
    sources = sorted(directory.glob("*.py"))
    if not sources:
        raise ValueError("could not identify the installed scorer sources")
    for source in sources:
        digest.update(source.name.encode() + b"\0")
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def fp32_precision(backend):
    """A separately staged Torch build may predate the precision setting."""
    return getattr(backend, "fp32_precision", None)


def torch_call(args, x, y, stack, report):
    from importlib.metadata import version

    import torch
    import torchzimtohrli
    from torchzimtohrli._api import distance, distance_batch
    from torchzimtohrli.functional import zimtohrli

    device = torch.device(args.device)
    # Keep the build fingerprint even when this installation cannot run on CUDA.
    report.update(
        torch=torch.__version__,
        torch_git_version=torch.version.git_version,
        torch_build_sha256=hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        torch_cuda_build=torch.version.cuda,
        torchzimtohrli=version("torchzimtohrli"),
        scorer_sha256=scorer_digest(Path(torchzimtohrli.__file__).parent),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        fp32_precision=fp32_precision(torch.backends),
        default_dtype=str(torch.get_default_dtype()),
    )
    if device.type == "cuda":
        if torch.version.cuda is None or not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        report.update(
            gpu=torch.cuda.get_device_name(device),
            gpu_capability=torch.cuda.get_device_capability(device),
            cuda=torch.version.cuda,
            cuda_matmul_fp32_precision=fp32_precision(torch.backends.cuda.matmul),
            cudnn_fp32_precision=fp32_precision(torch.backends.cudnn),
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            baseline_allocated_bytes=torch.cuda.memory_allocated(device),
            baseline_reserved_bytes=torch.cuda.memory_reserved(device),
        )
        torch.cuda.reset_peak_memory_stats(device)
    # Stage the same reference-first PCM bytes for every profile. The
    # functional API uses [B,T] mono and preserves a stereo channel axis.
    host = (torch.from_numpy(x), torch.from_numpy(y))
    functional = args.profile == "functional"
    if functional and x.shape[1] == 1:
        host = tuple(t[:, 0] for t in host)
    report.update(
        api=TORCH_APIS[args.profile],
        call_shape=host[0].shape[1:] if args.profile == "sequential" else host[0].shape,
        operand_order=["estimate", "reference"] if functional else ["reference", "estimate"],
        torch=torch.__version__,
        torchzimtohrli=version("torchzimtohrli"),
        intraop=torch.get_num_threads(),
        interop=torch.get_num_interop_threads(),
    )
    stack.enter_context(torch.inference_mode())
    report.update(
        inference_mode=torch.is_inference_mode_enabled(),
        ambient_autocast=torch.is_autocast_enabled(device.type),
        autocast_dtype=str(torch.get_autocast_dtype(device.type)),
    )
    resident = tuple(t.to(device) for t in host) if args.scope == "resident" else None

    def score():
        reference, estimate = resident or tuple(t.to(device) for t in host)
        if functional:
            result = zimtohrli(preds=estimate, target=reference, fs=RATE)
        elif args.profile == "batch":
            result = distance_batch(reference, estimate, reduction="none")
        else:
            result = torch.stack(
                [
                    distance(r, e, reduction="none")
                    for r, e in zip(reference, estimate, strict=True)
                ]
            )
        if result.device != reference.device:
            raise InvalidMeasurement("scorer returned a different device")
        return result if resident else result.cpu()

    return score


def synchronize(device):
    if device == "cuda":
        import torch

        torch.cuda.synchronize()


def observe_dispatch(stack):
    """Observe actual auto selections in this single-scorer process, including warmup."""
    from torchzimtohrli import _api

    select = getattr(_api, "_forward_backend", None)
    if not callable(select):
        raise RuntimeError("installed scorer does not expose forward dispatch")
    decisions = []

    def record(pcm, chunk_size):
        backend = select(pcm, chunk_size)
        decisions.append(backend)
        return backend

    # Restore the installed selector even if scoring or validation fails.
    stack.callback(setattr, _api, "_forward_backend", select)
    _api._forward_backend = record
    return decisions


def observe_loops(stack):
    """Observe which sample loops a CPU call really runs, because scorer_sha256 covers no compiled file."""
    from torchzimtohrli import _filterbank, _resonator

    ran = set()

    def watch(module, choose):
        def record(tensor):
            loops = choose(tensor)
            ran.add("torch" if loops is None else "c")
            return loops

        stack.callback(setattr, module, "loops_for", choose)
        module.loops_for = record

    for module in (_filterbank, _resonator):
        # A release before 0.9.10 has only the PyTorch loops, and we then record none.
        if hasattr(module, "loops_for"):
            watch(module, module.loops_for)
    return ran


def workload(args, report):
    """Check the requested calls before allocating PCM. Count stereo time once."""
    shape = args.batch, args.channels, SAMPLES[args.case]
    report.update(shape=shape, sample_rate=RATE, dtype="<f4", recipe="zim-bench-v1")
    if args.profile in NATIVE:
        if args.device != "cpu" or args.scope != "host":
            raise ValueError("native baselines use CPU host arrays")
        if args.profile == "challenge" and shape[-1] <= 7 * 564:
            raise ValueError("challenge requires at least eight allocated frames")
    elif args.workers != 1:
        raise ValueError("Torch measurements use one process")
    elif args.profile in ("functional", "batch") and args.case == "stress":
        if args.batch * args.channels > 28:
            raise ValueError("ten-second Torch batches support at most 28 channel pairs")
    return shape, args.batch * shape[-1] / RATE


def measure(args, report):
    shape, audio_seconds = workload(args, report)

    import numpy as np

    report["numpy"] = np.__version__
    started = time.perf_counter()
    x, y, hashes = inputs(*shape)
    report.update(
        pair_sha256=hashes,
        pair_sha256_order=["reference", "estimate"],
        staging_seconds=time.perf_counter() - started,
    )
    with ExitStack() as stack:
        prepare = native_call if args.profile in NATIVE else torch_call
        start = time.perf_counter()
        call = prepare(args, x, y, stack, report)
        if args.profile not in NATIVE:
            decisions = observe_dispatch(stack)
            calls = args.batch if args.profile == "sequential" else 1
            loops = observe_loops(stack) if args.device == "cpu" else None
        synchronize(args.device)
        report["setup_seconds"] = time.perf_counter() - start
        samples = []
        first = None
        for i in range(1 + args.warmup + args.repeats):
            synchronize(args.device)
            start = time.perf_counter()
            result = call()
            synchronize(args.device)
            elapsed = time.perf_counter() - start
            if args.profile not in NATIVE:
                if len(decisions) != calls:
                    raise InvalidMeasurement("missing or extra forward dispatch")
                if i == 0:
                    resolved = decisions[0]
                if resolved not in ("torch", "cuda_fused") or decisions != [resolved] * calls:
                    raise InvalidMeasurement("unknown or changed forward backend")
                decisions.clear()
                result = result.cpu().numpy()
                if args.profile == "functional" and args.channels == 1:
                    # Restore [B,C] for cross-profile comparisons outside the timer.
                    result = result[..., None]
            checked = check_output(result, shape[:2], first)
            if i == 0:
                first = checked
                report.update(
                    first_call_seconds=elapsed,
                    channel_distances=first.tolist(),
                    output_dtype=first.dtype.str,
                )
            elif i > args.warmup:
                samples.append(elapsed)
        report.update(stats(samples, audio_seconds))
        if args.profile not in NATIVE:
            report.update(backend="auto", resolved_backend=resolved)
            if loops is not None:
                report["cpu_loops"] = sorted(loops)
        if args.device == "cuda":
            import torch

            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            # Keep driver/runtime probing outside the setup and scoring timers.
            report["gpu_free_after_bytes"], report["gpu_total_bytes"] = (
                torch.cuda.mem_get_info()
            )
            report["cuda_runtime_version"] = cuda_runtime_version(torch)
            report["nvidia_driver"] = nvidia_driver()
            report["cudnn_version"] = torch.backends.cudnn.version()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["parent_peak_rss_bytes"] = rss if sys.platform == "darwin" else 1024 * rss
    if args.profile in NATIVE and args.workers > 1 and sys.platform.startswith("linux"):
        # On Linux this is the largest single terminated child, never the sum.
        report["largest_child_peak_rss_bytes"] = (
            1024 * resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        )
    # Only record the root mount's total when our own cgroup is the namespace root.
    report["cgroup_peak_bytes"] = None
    try:
        if "0::/" in Path("/proc/self/cgroup").read_text().splitlines():
            report["cgroup_peak_bytes"] = int(Path("/sys/fs/cgroup/memory.peak").read_text())
    except (OSError, ValueError):
        pass


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=(*TORCH_APIS, *NATIVE))
    parser.add_argument("--case", choices=SAMPLES, default="latency")
    parser.add_argument("--batch", type=int, choices=BATCHES, default=1)
    parser.add_argument("--channels", type=int, choices=(1, 2), default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--scope", choices=("host", "resident"), default="host")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--native-dir", type=Path)
    parser.add_argument("--google-sha256")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= args.batch or args.warmup < 0 or args.repeats < 1:
        parser.error("require 1 <= workers <= batch, warmup >= 0, repeats >= 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    report = {
        "schema": 1,
        "profile": args.profile,
        "case": args.case,
        "device": args.device,
        "scope": args.scope,
        "workers": args.workers,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "timer": "time.perf_counter",
        "synchronization": (
            "torch.cuda.synchronize before and after each call"
            if args.device == "cuda"
            else "synchronous CPU return"
        ),
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": cpu_name(),
        "affinity": (
            sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        ),
        "thread_env": {
            k: os.getenv(k)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "numerical_parity": "UNMEASURED",
        "speedup": "BLOCKED",
        "unmeasured_profiles": sorted({*TORCH_APIS, *NATIVE, "application"} - {args.profile}),
    }
    try:
        measure(args, report)
    except (InvalidMeasurement, FloatingPointError) as error:
        report.update(status="FAIL", reason=str(error))
        print(json.dumps(report, allow_nan=False))
        return 1
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        report.update(status="BLOCKED", reason=str(error))
        print(json.dumps(report, allow_nan=False))
        return 2
    report.update(status="MEASURED", repeated_distances="EXACT")
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
