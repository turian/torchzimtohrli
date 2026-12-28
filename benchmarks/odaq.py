"""Score a verified ODAQ stage offline and publish only a complete set of rows."""

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext, suppress
try:
    from itertools import batched
except ImportError:
    from itertools import islice

    def batched(iterable, n):
        if n < 1:
            raise ValueError("n must be at least one")
        iterator = iter(iterable)
        while batch := tuple(islice(iterator, n)):
            yield batch
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, perf_counter_ns

VERSION = "odaq-v1-bsu"
RATE = 48_000
MAX_SAMPLES = 17 * RATE  # At most 14 stereo pairs per forward call.
DIGEST = re.compile("[0-9a-f]{64}")
# Match the verifier's trial and estimate stems. IDs never become filenames.
NAME = r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*"
PAIR_ID = re.compile(rf"({NAME})/({NAME})\.wav")


class _Blocked(ValueError):
    """A diagnostic safe for the CLI, containing no paths, identifiers or values."""


def checked(path, digest, size=None):
    if os.name != "posix" or not hasattr(os, "O_NOFOLLOW"):
        raise _Blocked("staging requires POSIX O_NOFOLLOW support")
    if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
        raise _Blocked("invalid SHA-256 pin")

    def open_regular(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    try:
        with open(path, "rb", opener=open_regular) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise _Blocked("expected a regular file")
            if size is not None and info.st_size != size:
                raise _Blocked("wrong PCM length")
            data = stream.read() if size is None else stream.read(size + 1)
    except OSError:
        raise _Blocked("expected a readable regular file") from None
    if size is not None and len(data) != size:
        raise _Blocked("wrong PCM length")
    if hashlib.sha256(data).hexdigest() != digest:
        raise _Blocked("SHA-256 mismatch")
    return data


def _unique_fields(items):
    data = dict(items)
    if len(data) != len(items):
        raise _Blocked("duplicate JSON field")
    return data


def _reject_constant(_):
    raise _Blocked("nonfinite JSON number")


def inventory(stage, manifest_sha256):
    if stage.is_symlink() or not stage.is_dir():
        raise _Blocked("expected a staging directory, without a symlink")
    try:
        raw = checked(stage / "manifest.json", manifest_sha256)
    except _Blocked as exc:
        raise _Blocked(f"manifest: {exc}") from None
    manifest = json.loads(
        raw,
        object_pairs_hook=_unique_fields,
        parse_constant=_reject_constant,
    )
    if (
        not isinstance(manifest, dict) or manifest.get("version") != VERSION
        or type(manifest.get("sample_rate")) is not int or manifest["sample_rate"] != RATE
    ):
        raise _Blocked("expected odaq-v1-bsu at 48000 Hz")
    pairs = manifest.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != 210:
        raise _Blocked("expected 210 ODAQ pairs")
    seen, trials, references, lengths = set(), Counter(), {}, {}
    for index, pair in enumerate(pairs, 1):
        key = pair.get("id") if isinstance(pair, dict) else None
        match = PAIR_ID.fullmatch(key) if isinstance(key, str) else None
        if not match or key in seen or match[2].lower() == "reference":
            raise _Blocked(f"duplicate or invalid ODAQ identifier at row {index}")
        trial = match[1]
        seen.add(key)
        trials[trial] += 1
        # The shared v1 + BSU stage pools 26 + 16 responses for every row.
        votes, mos = pair.get("ratings"), pair.get("mos")
        if type(votes) is not int or votes != 42:
            raise _Blocked(f"expected 42 ratings at row {index}")
        if type(mos) not in (int, float) or not 0 <= mos <= 100:
            raise _Blocked(f"invalid mean rating at row {index}")
        n, channels = pair.get("samples_per_channel"), pair.get("channels")
        if type(channels) is not int or channels != 2 or type(n) is not int or n <= 0:
            raise _Blocked(f"expected nonempty stereo PCM at row {index}")
        if n > MAX_SAMPLES:
            raise _Blocked(f"at most {MAX_SAMPLES} samples per channel at row {index}")
        for value in (pair.get("reference_sha256"), pair.get("estimate_sha256")):
            if not isinstance(value, str) or not DIGEST.fullmatch(value):
                raise _Blocked(f"invalid PCM digest at row {index}")
            # A shared payload has one length, even across trials and roles.
            if lengths.setdefault(value, n) != n:
                raise _Blocked(f"inconsistent PCM length at row {index}")
        reference = (pair["reference_sha256"], n)
        if references.setdefault(trial, reference) != reference:
            raise _Blocked(f"inconsistent trial reference at row {index}")
    if len(trials) != 30 or set(trials.values()) != {7}:
        raise _Blocked("expected 30 trials with seven estimates each")
    return pairs


def _pcm(stage, pair, role, index, phase):
    digest = pair[f"{role}_sha256"]
    try:
        return checked(stage / f"{digest}.f32le", digest, 8 * pair["samples_per_channel"])
    except _Blocked as error:
        raise _Blocked(f"{phase}: {role} PCM at row {index}: {error}") from None


def preflight(stage, pairs, chosen=None):
    """Validate each distinct payload before the first expensive forward call.

    chosen limits the check to these pair IDs and keeps their manifest row numbers.
    """
    if sys.byteorder != "little":
        raise _Blocked("this reader requires a little-endian host")
    range_scan_ns = 0
    lengths = {}
    for index, pair in enumerate(pairs, 1):
        if chosen is not None and pair["id"] not in chosen:
            continue
        n = pair["samples_per_channel"]
        for role in ("reference", "estimate"):
            digest = pair[f"{role}_sha256"]
            if digest in lengths:
                if lengths[digest] != n:
                    raise _Blocked(f"inconsistent PCM length at row {index}")
                continue
            data = _pcm(stage, pair, role, index, "preflight")
            start = perf_counter_ns()
            # This comparison also rejects NaN and infinities. Inspect the
            # little-endian binary32 words without making a tensor or a copy.
            if not all(-1 <= x <= 1 for x in memoryview(data).cast("f")):
                raise _Blocked(f"{role} samples must be finite and in [-1, 1] at row {index}")
            range_scan_ns += perf_counter_ns() - start
            lengths[digest] = n
    return range_scan_ns


def batches(pairs):
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair["samples_per_channel"]].append(pair)
    for group in groups.values():
        yield from batched(group, 14)


def _selected(groups, only):
    """The chosen (number, batch) pairs of the full plan. We number batches from one."""
    numbered = list(enumerate(groups, 1))
    if only is None:
        return numbered
    if not only or list(only) != sorted(set(only)) or only[0] < 1 or only[-1] > len(groups):
        raise _Blocked(f"expected increasing batch numbers from 1 to {len(groups)}")
    return [numbered[number - 1] for number in only]


def workload(pairs):
    """Count ordered PCM pairs without collapsing trials or allocating their tensors."""
    keys = [(p["reference_sha256"], p["estimate_sha256"]) for p in pairs]
    return {
        "trial_rows": len(keys),
        "channel_comparisons": 2 * len(keys),
        "distinct_references": len({a for a, _ in keys}),
        "distinct_ordered_pairs": len(set(keys)),
        "identity_rows": sum(a == b for a, b in keys),
        "batches": [
            {
                "pairs": len(batch),
                "samples_per_channel": batch[0]["samples_per_channel"],
                "input_bytes": 2 * len(batch) * 2 * batch[0]["samples_per_channel"] * 4,
            }
            for batch in batches(pairs)
        ],
    }


def _peak_rss_bytes():
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "linux":
        return peak * 1024
    return peak if sys.platform == "darwin" else None


def _packed(stage, batch, role, row_numbers):
    # Recheck every occurrence, including repeated references. Fill one
    # writable buffer so frombuffer can use it directly without a second stack.
    stride = 8 * batch[0]["samples_per_channel"]
    packed = bytearray(stride * len(batch))
    view = memoryview(packed)
    for i, pair in enumerate(batch):
        view[i * stride : (i + 1) * stride] = _pcm(
            stage, pair, role, row_numbers[pair["id"]], "batch recheck"
        )
    return packed


def _checked_batches(pairs, device):
    """Check every requested shape against the installed scorer without reading PCM."""
    import torch
    from torchzimtohrli._inputs import check_extent

    if sys.byteorder != "little":
        raise _Blocked("this reader requires a little-endian host")
    if not isinstance(device, str) or device not in ("cpu", "cuda"):
        raise _Blocked("expected device cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise _Blocked("CUDA unavailable")

    groups = list(batches(pairs))
    for index, batch in enumerate(groups, 1):
        try:
            check_extent(2 * len(batch), batch[0]["samples_per_channel"])
        except ValueError:
            raise _Blocked(f"unsupported forward extent at batch {index}") from None
    return groups


@contextmanager
def _progress(pairs):
    """Estimate remaining scoring time from completed waveform samples."""
    total = sum(pair["samples_per_channel"] for pair in pairs)
    done = samples = 0
    tty = sys.stderr.isatty()
    start = monotonic()

    def duration(seconds):
        minutes, seconds = divmod(seconds, 60)
        return f"{minutes:02}:{seconds:02}"

    def advance(count, length):
        nonlocal done, samples
        done += count
        samples += count * length
        elapsed = monotonic() - start
        eta = duration(ceil(elapsed * (total - samples) / samples)) if samples else "--:--"
        line = f"ODAQ {done}/{len(pairs)} [elapsed {duration(int(elapsed))}, ETA {eta}]"
        if tty:
            show(f"\r{line:<48}", end="")
        else:
            show(line)

    def show(text, end="\n"):
        # Progress is advisory. A closed pipe or stream must not discard the scores.
        try:
            print(text, end=end, file=sys.stderr, flush=True)
        except (OSError, ValueError):
            # The stream keeps the unwritten text and Python exits 120 if it
            # cannot flush it at shutdown. Send it to the null device instead.
            with suppress(OSError, ValueError), open(os.devnull, "w") as null:
                os.dup2(null.fileno(), sys.stderr.fileno())

    advance(0, 0)
    try:
        yield advance
    finally:
        if tty:
            show("")


def score(stage, pairs, device, *, timings=None, resources=None, advance=None, only=None):
    import torch
    from torchzimtohrli._perceptual import spectrogram_steps
    from torchzimtohrli.functional import zimtohrli

    # Direct callers can bypass the study preflight. Recheck the actual plan.
    groups = _selected(_checked_batches(pairs, device), only)
    row_numbers = {pair["id"]: i for i, pair in enumerate(pairs, 1)}

    def waveforms(batch, role):
        n = batch[0]["samples_per_channel"]
        data = _packed(stage, batch, role, row_numbers)
        return torch.frombuffer(data, dtype=torch.float32).view(len(batch), 2, n).to(device)

    results = {}
    with torch.inference_mode():
        for number, batch in groups:
            preds = waveforms(batch, "estimate")
            target = waveforms(batch, "reference")
            if resources is not None:
                resources.setdefault("device", str(preds.device))
                resources.setdefault("torch_version", torch.__version__)
                item = resources["batches"][number - 1]
                frames = spectrogram_steps(preds.shape[-1])
                item["frames"] = frames
                item["alignment_cells"] = 2 * len(batch) * (frames - 1) ** 2
                item["process_peak_before_bytes"] = _peak_rss_bytes()
            if timings is not None or resources is not None:
                if preds.is_cuda:
                    torch.cuda.synchronize(preds.device)
                    if resources is not None:
                        # Absolute allocator peak includes the resident input tensors.
                        torch.cuda.reset_peak_memory_stats(preds.device)
                start = perf_counter_ns()
            values = zimtohrli(preds, target, fs=RATE)
            if timings is not None or resources is not None:
                if preds.is_cuda:
                    torch.cuda.synchronize(preds.device)
                elapsed = perf_counter_ns() - start
                if timings is not None:
                    timings["forward_ns"] += elapsed
                if resources is not None:
                    item["forward_ns"] = elapsed
                    item["process_peak_after_bytes"] = _peak_rss_bytes()
                    item["cuda_peak_allocated_bytes"] = (
                        torch.cuda.max_memory_allocated(preds.device) if preds.is_cuda else None
                    )
            if preds.device.type != device or values.device != preds.device or values.shape != (len(batch), 2):
                raise _Blocked("unexpected channel output shape or device")
            if not torch.isfinite(values).all():
                raise _Blocked("nonfinite channel distance")
            for pair, channels in zip(batch, values.tolist(), strict=True):
                results[pair["id"]] = channels
            del preds, target, values
            if advance is not None:
                advance(len(batch), batch[0]["samples_per_channel"])
    chosen = {pair["id"] for _, batch in groups for pair in batch}
    return [{"id": p["id"], "distances": results[p["id"]]} for p in pairs if p["id"] in chosen]


def _replay(stage, manifest_sha256, device, *, timings, measure, progress, only=None):
    start = perf_counter_ns()
    pairs = inventory(stage, manifest_sha256)
    # A first import can dominate preflight, so report it separately.
    import_start = perf_counter_ns()
    import torchzimtohrli.functional  # noqa: F401
    import_ns = perf_counter_ns() - import_start
    groups = _selected(_checked_batches(pairs, device), only)
    chosen = {pair["id"] for _, batch in groups for pair in batch}
    scan_ns = preflight(stage, pairs) if only is None else preflight(stage, pairs, chosen)
    report = None
    if timings:
        report = {
            "preflight_ns": perf_counter_ns() - start,
            "import_ns": import_ns,
            "range_scan_ns": scan_ns,
            "forward_ns": 0,
        }
    measurements = workload(pairs) if measure else None
    shown = [pair for pair in pairs if pair["id"] in chosen]
    with _progress(shown) if progress else nullcontext() as advance:
        rows = score(stage, pairs, device, timings=report, resources=measurements, advance=advance,
                     only=only)
    if measurements is not None:
        measurements["batches"] = [measurements["batches"][number - 1] for number, _ in groups]
        measurements["scored_rows"] = len(rows)
        measurements["scored_channels"] = sum(len(row["distances"]) for row in rows)
    result = {
        "version": VERSION,
        "manifest_sha256": manifest_sha256,
        "profile": "torch",
        "device": device,
        "rows": rows,
    }
    if only is not None:
        # A reader of complete results must not take a part for one.
        result["batches"] = list(only)
    return result, report, measurements


def _publish(files):
    """Link the complete score file last, without replacing another writer."""
    def undo(path, temp):
        with suppress(FileNotFoundError):
            if os.path.samestat(path.lstat(), os.fstat(temp.fileno())):
                path.unlink()

    with ExitStack() as rollback:
        for path, temp in reversed(files.items()):
            # An interrupt can arrive after link succeeds but before it returns.
            rollback.callback(undo, path, temp)
            os.link(temp.name, path)
        rollback.pop_all()


def run(stage, manifest_sha256, output, device, *, timings=False, resource_report=None, progress=False,
        only=None):
    # Open private scratch files in the actual destination directories before
    # reading recordings. Keep the final names absent until the replay succeeds.
    with ExitStack() as stack:
        files = {}
        for path in (output, resource_report):
            if path is None:
                continue
            path = path.parent.resolve(strict=True) / path.name
            if path in files:
                raise FileExistsError("choose a new output file")
            # Only ENOENT means the name is available. Path.exists() can
            # suppress other errors, including an overlong final component.
            try:
                path.lstat()
            except FileNotFoundError:
                pass
            else:
                raise FileExistsError("choose a new output file")
            files[path] = stack.enter_context(NamedTemporaryFile(mode="w", dir=path.parent))

        result, report, measurements = _replay(
            stage, manifest_sha256, device,
            timings=timings or resource_report is not None,
            measure=resource_report is not None,
            progress=progress and not timings and resource_report is None,
            only=only,
        )
        records = [result]
        if resource_report is not None:
            records.append({"timings": report, "resources": measurements})
        for temp, record in zip(files.values(), records, strict=True):
            json.dump(record, temp, allow_nan=False)
            temp.flush()

        _publish(files)
    return report if timings else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("manifest_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--progress", action="store_true",
        help="show scoring progress even on redirected stderr (disabled during measurements)",
    )
    parser.add_argument("--timings", action="store_true", help="emit aggregate timings on stderr")
    parser.add_argument("--resource-report", type=Path, help="new private timing and workload file")
    parser.add_argument(
        "--batches", type=lambda text: [int(number) for number in text.split(",")], metavar="N,N",
        help="score only these batches of the full plan, numbered from 1 (tools/verification/odaq_split.py)",
    )
    args = parser.parse_args(argv)
    try:
        report = run(
            args.stage, args.manifest_sha256, args.output, args.device, timings=args.timings,
            resource_report=args.resource_report,
            progress=args.progress or sys.stderr.isatty(),
            only=args.batches,
        )
    except _Blocked as exc:
        parser.exit(2, f"ODAQ blocked: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "ODAQ interrupted\n")
    except FileExistsError:
        parser.exit(2, "ODAQ blocked: choose a new output file\n")
    except OSError:
        parser.exit(2, "ODAQ blocked: stage or result I/O failed\n")
    except (ValueError, TypeError, KeyError, RuntimeError, FloatingPointError, ImportError):
        # Third-party exceptions can include paths or private data.
        parser.exit(2, "ODAQ blocked: invalid manifest or scoring failure\n")
    if report is not None:
        print(json.dumps(report), file=sys.stderr)


if __name__ == "__main__":
    main()
