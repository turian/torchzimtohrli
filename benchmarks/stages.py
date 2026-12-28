"""Diagnose the installed functional scorer on the synthetic benchmark inputs."""

import argparse
import hashlib
import json
import math
import platform
import sys
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path
from time import perf_counter

if __package__:
    from . import measure
else:
    # Python -I excludes even the script directory. Only load our sibling here.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import measure

    sys.path.pop(0)

_STAGES = (
    "input_copy", "validation", "combine", "drive", "filterbank", "perceptual",
    "scaling", "alignment", "nsim", "fold", "output_copy",
)


def _record_timing(timings, label, elapsed):
    # A second write to a dict would silently discard the first observation.
    if label in timings:
        raise measure.InvalidMeasurement(f"duplicate stage timing for {label}")
    if elapsed <= 0 or not math.isfinite(elapsed):
        raise measure.InvalidMeasurement(f"{label} elapsed time must be positive and finite")
    timings[label] = elapsed


def _check_stages(durations, peaks, device, replay_index):
    for required, observed in zip_longest(_STAGES, durations):
        if required is None:
            raise measure.InvalidMeasurement(
                f"replay {replay_index} unexpected trailing timing for {observed}"
            )
        if observed != required:
            raise measure.InvalidMeasurement(
                f"replay {replay_index} expected {required} timing, got {observed}"
            )
    if tuple(peaks) != (_STAGES if device == "cuda" else ()):
        raise measure.InvalidMeasurement(f"unexpected stage peaks on replay {replay_index}")


def replay(host, device, *, progress=False):
    """Use the installed operations in functional order, preserving every lane."""
    import torch
    from torchzimtohrli import _api, functional

    timings, peaks = {}, {}
    cuda = device == "cuda"
    destination = (
        torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
    )

    def timed(label, operation, *args):
        if progress:
            print(f"{label} started", file=sys.stderr, flush=True)
        measure.synchronize(device)
        if cuda:
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        result = operation(*args)
        measure.synchronize(device)
        elapsed = perf_counter() - start
        _record_timing(timings, label, elapsed)
        if cuda:
            peaks[label] = torch.cuda.max_memory_allocated() - baseline
        # Keep these extra checks out of all stage timers.
        expected = torch.device("cpu") if label == "output_copy" else destination
        dtype = torch.long if label == "alignment" else torch.float32
        for value in result if isinstance(result, tuple) else (result,):
            if value.device != expected or value.dtype != dtype:
                raise measure.InvalidMeasurement(f"{label} changed device or dtype")
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise measure.InvalidMeasurement(f"nonfinite {label} result")
        if progress:
            print(f"{label} provisional seconds={elapsed}", file=sys.stderr, flush=True)
        return result

    reference, estimate = timed("input_copy", lambda: tuple(t.to(device) for t in host))
    a, b = timed("validation", functional._prepare_waveforms, estimate, reference, measure.RATE)
    with torch.autocast(device_type=device, enabled=False):
        combined = timed("combine", lambda: torch.cat((a.flatten(0, 1), b.flatten(0, 1))))
        # As in a public call, where a CPU runs the C loops if the package has them.
        signal = timed("drive", lambda: _api.drive(combined, compiled=True))
        del combined
        energy = timed("filterbank", lambda: _api.frame_energy(signal, compiled=True))
        left, right = timed("perceptual", lambda: _api.perceptual(energy, a.shape[-1]).chunk(2))
        x, y = timed("scaling", _api.scale_pair, left, right)
        with torch.no_grad():
            paths, lengths = timed("alignment", _api.align, x, y)
        similarity = timed("nsim", _api.nsim, x, y, paths, lengths)

        def fold():
            distances = (1 - similarity).reshape(a.shape[:2])
            if not torch.isfinite(distances).all():
                raise FloatingPointError("nonfinite channel distance")
            return distances.reshape(estimate.shape[:-1])

        result = timed("fold", fold)
    return timed("output_copy", result.cpu), timings, peaks


def profile(args, report):
    shape, audio_seconds = measure.workload(args, report)

    import numpy as np
    import torch

    x, y, hashes = measure.inputs(*shape)

    def check_pcm():
        # The public call and the replay share NumPy storage on CPU. A score
        # can stay unchanged even when one input word has been overwritten.
        for column, (role, pcm) in enumerate((("reference", x), ("estimate", y))):
            if (
                not isinstance(pcm, np.ndarray)
                or pcm.shape != shape
                or pcm.dtype != np.dtype("<f4")
                or not pcm.flags.c_contiguous
                or not (-1 <= pcm.min() and pcm.max() <= 1)
            ):
                raise measure.InvalidMeasurement(f"invalid {role} PCM")
            for pair, row in enumerate(pcm):
                if hashlib.sha256(row).hexdigest() != hashes[pair][column]:
                    raise measure.InvalidMeasurement(f"changed {role} PCM at pair {pair}")

    check_pcm()
    report.update(
        pair_sha256=hashes,
        pair_sha256_order=["reference", "estimate"],
        numpy=np.__version__,
    )
    host = tuple(torch.from_numpy(t[:, 0] if args.channels == 1 else t) for t in (x, y))

    def check(result, expected=None):
        check_pcm()
        if result.dtype != torch.float32 or result.shape != host[0].shape[:-1]:
            raise measure.InvalidMeasurement("wrong functional output shape or dtype")
        return measure.check_output(result.numpy().reshape(shape[:2]), shape[:2], expected)

    with ExitStack() as stack:
        public = measure.torch_call(args, x, y, stack, report)
        if args.progress:
            print("public control started", file=sys.stderr, flush=True)
        expected = check(public())
        report["public_control_origin"] = "executed_public_call"
        report["channel_distances"] = expected.tolist()
        seconds, peak_bytes = {}, {}
        for i in range(args.warmup + args.repeats):
            if args.progress:
                phase = "warmup" if i < args.warmup else "repeat"
                index = i + 1 if i < args.warmup else i + 1 - args.warmup
                print(f"{phase} {index}", file=sys.stderr, flush=True)
            result, durations, peaks = replay(host, args.device, progress=args.progress)
            check(result, expected)
            # Check each replay before discarding warmups or pooling samples.
            _check_stages(durations, peaks, args.device, i + 1)
            if i >= args.warmup:
                for name, elapsed in durations.items():
                    seconds.setdefault(name, []).append(elapsed)
                for name, peak in peaks.items():
                    peak_bytes.setdefault(name, []).append(peak)
        stages = {}
        for name, values in seconds.items():
            summary = measure.stats(values, audio_seconds)
            del summary["audio_seconds_per_second"]
            stages[name] = dict(
                summary,
                extra_peak_allocated_bytes=peak_bytes.get(name),
                observation_origin="diagnostic_replay",
            )
        if args.device == "cuda":
            report.update(
                nvidia_driver=measure.nvidia_driver(),
                cuda_runtime_version=measure.cuda_runtime_version(torch),
            )
        report.update(
            observation_origin="diagnostic_replay",
            stages=stages,
            slowest_stage_by_median=max(
                stages, key=lambda name: stages[name]["median_seconds"]
            ),
            input_pcm_agreement="EXACT",
            public_channel_agreement="EXACT",
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=measure.SAMPLES, default="latency")
    parser.add_argument("--batch", type=int, choices=measure.BATCHES, default=1)
    parser.add_argument("--channels", type=int, choices=(1, 2), default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--progress", action="store_true", help="show provisional stages on stderr"
    )
    parser.set_defaults(profile="functional", scope="host", workers=1)
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.repeats < 1:
        parser.error("require warmup >= 0 and repeats >= 1")
    report = dict(
        {key: value for key, value in vars(args).items() if key != "workers"},
        schema="stages-v1",
        observation_origin="diagnostic_replay",
        python=platform.python_version(),
        processor=measure.cpu_name(),
        timer="time.perf_counter",
        synchronization=(
            "torch.cuda.synchronize before and after each stage"
            if args.device == "cuda"
            else "synchronous CPU return"
        ),
        stages_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        harness_sha256=hashlib.sha256(Path(measure.__file__).read_bytes()).hexdigest(),
        numerical_parity="UNMEASURED",
        speedup="BLOCKED",
    )
    try:
        profile(args, report)
    except (measure.InvalidMeasurement, FloatingPointError) as error:
        report.update(status="FAIL", reason=str(error))
        code = 1
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        report.update(status="BLOCKED", reason=str(error))
        code = 2
    else:
        report.update(status="MEASURED")
        code = 0
    print(json.dumps(report, allow_nan=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
