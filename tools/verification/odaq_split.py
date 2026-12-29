"""Score every ODAQ pair in several CPU processes, and write what one process would write.

Our CPU scorer loops over samples in Python, so more threads do not help and more processes do.
We keep the batches of benchmarks/odaq.py, because another grouping could change the last bits.
Each repeat scores all batches in its own processes. We merge the parts of a repeat only if
they cover every batch exactly once, and we accept the repeats only if they agree bit for bit.

Run it with the Python of an environment that holds the wheel, as for verify_wheel.py:

    export VIRTUAL_ENV=/path/to/env ZIMT_WHEEL_SHA256=<digest>
    $VIRTUAL_ENV/bin/python -I -B odaq_split.py SCORER STAGE MANIFEST_SHA256 NEW_DIR

For each repeat R, NEW_DIR then holds the private files R.json, R.json.installed.json,
R.json.calls.json, R.json.paths, R.json.peaks, R.json.resources and R.json.process.
"""

import argparse
from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import secrets
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

DEVICE = "cpu"  # An A100 needs 35 seconds for all pairs, so we split only on the CPU.
MAX_PARTS = 16
# One process that scores all pairs peaked at 1.78 GB, in its largest batch.
PROCESS_BYTES = 2 * 1024**3
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
DIGEST = re.compile("[0-9a-f]{64}")
# The files that must agree bit for bit between repeats.
EXACT = ("", ".installed.json", ".calls.json", ".paths", ".peaks")
# The signals that asked us to stop.
_stops = []


class Refused(ValueError):
    """A diagnostic without paths, trial names or values."""


def require(condition, reason):
    if not condition:
        raise Refused(reason)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def dumps(value):
    return json.dumps(value, allow_nan=False).encode()


def sources(scorer):
    """Digests of the code that runs in every part."""
    here = Path(__file__).resolve().parent
    files = [here / name for name in ("odaq_split.py", "verify_wheel.py", "odaq_device.py")]
    return {path.name: sha256(path.read_bytes()) for path in [*files, Path(scorer)]}


# Choose the parts.


def _cgroup_folders(root):
    """The control groups that limit this process, from its own up to the root."""
    with suppress(OSError):
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::/"):
                own = root / line[4:]
                return [own, *(p for p in own.parents if p == root or root in p.parents)]
    return [root]


def _limits(root=Path("/sys/fs/cgroup")):
    """The CPUs and the bytes of memory that this process may use."""
    affinity = getattr(os, "sched_getaffinity", None)
    cpus = [len(affinity(0)) if affinity else os.cpu_count() or 1]
    memory = [os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")]
    for folder in _cgroup_folders(root):
        with suppress(OSError, ValueError):
            quota, period = (folder / "cpu.max").read_text().split()
            cpus.append(max(1, int(quota) // int(period)))
        with suppress(OSError, ValueError):
            memory.append(int((folder / "memory.max").read_text()))
    # The files of cgroup v1.
    with suppress(OSError, ValueError):
        memory.append(int((root / "memory/memory.limit_in_bytes").read_text()))
    with suppress(OSError, ValueError):
        quota = int((root / "cpu/cpu.cfs_quota_us").read_text())
        if quota > 0:
            cpus.append(max(1, quota // int((root / "cpu/cpu.cfs_period_us").read_text())))
    return min(cpus), min(memory)


def split(lengths, parts):
    """Assign batch numbers to parts, longest audio first, each to the shortest part so far.

    The time of a batch follows its samples per channel, because the scorer steps through
    the samples once for the whole batch.
    """
    chosen = [[0, []] for _ in range(parts)]
    for number, length in sorted(enumerate(lengths, 1), key=lambda item: (-item[1], item[0])):
        part = min(chosen, key=lambda item: item[0])
        part[0] += length
        part[1].append(number)
    return [sorted(numbers) for _, numbers in chosen]


def choose_parts(lengths, processes, repeats):
    """The fewest parts per repeat that finish as early as these processes allow."""
    limit = max(1, min(processes // repeats, len(lengths), MAX_PARTS))

    def longest(parts):
        return max(sum(lengths[n - 1] for n in numbers) for numbers in split(lengths, parts))

    return min(range(1, limit + 1), key=lambda parts: (longest(parts), parts))


# Score one part, in its own process.


def score_part(spec, output):
    """Score one part through the installed-wheel launcher and write one record of it."""
    started = monotonic()
    import ctypes
    import platform
    import resource
    from unittest.mock import patch

    import torch

    torch.use_deterministic_algorithms(True)
    settings = {
        "python": platform.python_version(), "torch": torch.__version__,
        "capability": torch.backends.cpu.get_cpu_capability(),
        "threads": torch.get_num_threads(),
        "environment": {name: os.environ.get(name) for name in THREADS},
        "deterministic": torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled(),
        "files": sources(spec["scorer"]),
    }
    check_settings(settings, spec["capability"])

    from torchzimtohrli import _api, _perceptual

    paths, peaks = [], []
    scale_pair, nsim = _api.scale_pair, _api.nsim

    def observe_scaling(reference, estimate):
        result = scale_pair(reference, estimate)
        found = _perceptual.scale_fingerprint(reference, estimate)
        shapes = [list(reference.shape[1:]), list(estimate.shape[1:])]
        peaks.append([
            [*shapes, indices, branch, active]
            for indices, branch, active in zip(
                found.indices.tolist(), found.branch.tolist(), (found.maxima > 0).tolist(),
                strict=True)
        ])
        return result

    def observe_nsim(reference, estimate, walks, lengths, **options):
        digests = []
        for walk, length in zip(walks.cpu(), lengths.tolist(), strict=True):
            walk = walk[:length].to(torch.int64).contiguous()
            digests.append(sha256(ctypes.string_at(walk.data_ptr(), walk.nbytes)))
        paths.append(digests)
        return nsim(reference, estimate, walks, lengths, **options)

    scores = output.with_name(output.name + ".scores")
    launcher = str(Path(__file__).with_name("verify_wheel.py"))
    numbers = ",".join(map(str, spec["batches"]))
    require(os.environ["ZIMT_ODAQ_BATCHES"] == numbers, "wrong batches")
    sys.argv = [
        launcher, spec["scorer"], spec["stage"], spec["manifest_sha256"], str(scores),
        "--device", DEVICE, "--batches", numbers, "--resource-report", f"{scores}.resources",
    ]
    with patch.object(_api, "scale_pair", observe_scaling), patch.object(_api, "nsim", observe_nsim):
        runpy.run_path(launcher, run_name="__main__")

    def read(suffix):
        return Path(f"{scores}{suffix}").read_text()

    record = dumps({
        "schema": "odaq-part-v1", "run": spec["run"], "repeat": spec["repeat"],
        "part": spec["part"], "batches": spec["batches"], "pid": os.getpid(),
        "settings": settings, "scores": read(""), "installed": json.loads(read(".installed.json")),
        "calls": json.loads(read(".calls.json")), "paths": paths, "peaks": peaks,
        "resources": json.loads(read(".resources")),
        "elapsed_s": round(monotonic() - started, 3),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    })
    write(output, record)
    print(sha256(record))


def check_settings(settings, capability):
    require(settings["threads"] == 1 and set(settings["environment"].values()) == {"1"},
            "expected one thread")
    require(settings["deterministic"], "expected deterministic algorithms")
    require(capability in (None, settings["capability"]), "wrong CPU capability")


# Merge the parts of one repeat.


def merge(batches, pairs, parts, expected):
    """Check the parts of one repeat and return the bytes that one process would have written.

    parts holds (bytes, SHA-256 that the process printed) for each part. expected holds the
    run, repeat, wheel_sha256, manifest_sha256, capability and files that every part must name.
    """
    done, processes, resources, settings = {}, [], None, None
    for raw, digest in parts:
        require(sha256(raw) == digest, "altered part")
        part = json.loads(raw)
        require(part["schema"] == "odaq-part-v1" and part["run"] == expected["run"],
                "part of another run")
        require(part["repeat"] == expected["repeat"], "part of another repeat")
        name = f"part {part['part']}"
        numbers, installed = part["batches"], part["installed"]
        require(numbers and all(type(n) is int and 1 <= n <= len(batches) for n in numbers),
                f"{name}: unknown batch")
        repeated = sorted(set(numbers) & set(done))
        require(not repeated and len(set(numbers)) == len(numbers),
                f"{name}: batch scored twice in one repeat")

        scores = json.loads(part["scores"])
        rows = scores.pop("rows")
        for record in (scores, installed):
            require(record.get("manifest_sha256") == expected["manifest_sha256"],
                    f"{name}: another manifest")
            require(record.get("device") == DEVICE, f"{name}: another device")
        require(installed.get("wheel_sha256") == expected["wheel_sha256"], f"{name}: another wheel")
        check_settings(part["settings"], expected["capability"])
        require(part["settings"]["files"] == expected["files"], f"{name}: other code")
        settings = settings or part["settings"]
        require(part["settings"] == settings, f"{name}: other settings")
        require(scores == {"version": "odaq-v1-bsu", "manifest_sha256": expected["manifest_sha256"],
                           "profile": "torch", "device": DEVICE, "batches": numbers}
                and installed == {
                    "schema": "installed-odaq-part-v1", "qualification": "UNMEASURED",
                    "manifest_sha256": expected["manifest_sha256"],
                    "wheel_sha256": expected["wheel_sha256"], "device": DEVICE,
                    "channels": 2 * len(rows), "batches": numbers,
                    "predictions_sha256": sha256(part["scores"].encode())},
                f"{name}: scores and receipt disagree")

        # Every row, call, path and peak must belong to its own place in the plan.
        by_id = {row["id"]: row["distances"] for row in rows}
        wanted = {pair["id"] for number in numbers for pair in batches[number - 1]}
        require(len(rows) == len(by_id) and set(by_id) == wanted, f"{name}: wrong pairs")
        measured = part["resources"]["resources"]
        observed = [part["calls"], part["paths"], part["peaks"], measured["batches"]]
        require(all(len(items) == len(numbers) for items in observed), f"{name}: missing observation")
        for number, call, paths, peaks, usage in zip(numbers, *observed, strict=True):
            batch = batches[number - 1]
            lanes = 2 * len(batch)
            require(call == {
                "fs": 48_000, "dtype": "torch.float32",
                "preds": [pair["estimate_sha256"] for pair in batch],
                "target": [pair["reference_sha256"] for pair in batch],
                "distances": [by_id[pair["id"]] for pair in batch],
            }, f"{name}: call and scores disagree")
            require(len(paths) == len(peaks) == lanes
                    and all(isinstance(path, str) and DIGEST.fullmatch(path) for path in paths)
                    and all(len(peak) == 5 for peak in peaks), f"{name}: wrong path or peak count")
            require(usage["pairs"] == len(batch) and usage["forward_ns"] > 0
                    and usage["samples_per_channel"] == batch[0]["samples_per_channel"],
                    f"{name}: wrong measurements")
            done[number] = (call, paths, peaks, usage)
        resources = _add(resources, part["resources"])
        processes.append({
            "part": part["part"], "pid": part["pid"], "batches": len(numbers),
            "channels": 2 * len(rows), "elapsed_s": part["elapsed_s"],
            "peak_rss_kib": part["peak_rss_kib"], "part_sha256": digest,
        })
    missing = len(batches) - len(done)
    require(not missing, f"{missing} batches missing")
    require(len({process["pid"] for process in processes}) == len(processes),
            "one process scored two parts")

    plan = [done[number] for number in range(1, len(batches) + 1)]
    values = {pair["id"]: distances for batch, item in zip(batches, plan, strict=True)
              for pair, distances in zip(batch, item[0]["distances"], strict=True)}
    rows = [{"id": pair["id"], "distances": values[pair["id"]]} for pair in pairs]
    peaks = [peak for item in plan for peak in item[2]]
    require(len(rows) == 210 and sum(len(row["distances"]) for row in rows) == 420
            and sum(len(peak[2]) for peak in peaks) == 840, "expected 210 pairs and 420 channels")
    scores = dumps({
        "version": "odaq-v1-bsu", "manifest_sha256": expected["manifest_sha256"],
        "profile": "torch", "device": DEVICE, "rows": rows,
    })
    resources["resources"]["batches"] = [item[3] for item in plan]
    return {
        "": scores,
        ".installed.json": dumps({
            "schema": "installed-odaq-v1", "qualification": "UNMEASURED",
            "manifest_sha256": expected["manifest_sha256"],
            "wheel_sha256": expected["wheel_sha256"], "device": DEVICE,
            "channels": 420, "predictions_sha256": sha256(scores),
        }),
        ".calls.json": dumps([item[0] for item in plan]),
        ".paths": dumps([path for item in plan for path in item[1]]),
        ".peaks": dumps(peaks),
        ".resources": dumps(resources),
    }, processes, settings


def _add(total, part):
    """Add the durations and the scored counts. The other fields describe the whole manifest."""
    counted = ("scored_rows", "scored_channels")
    if total is None:
        return {"timings": dict(part["timings"]), "resources": dict(part["resources"])}
    for name, value in part["timings"].items():
        total["timings"][name] += value
    for name, value in part["resources"].items():
        if name in counted:
            total["resources"][name] += value
        elif name != "batches":
            require(total["resources"][name] == value, "parts disagree about the manifest")
    return total


def compare_repeats(repeats):
    """Refuse repeats that differ in one bit, or that share a process."""
    first = repeats[0][0]
    for files, _ in repeats[1:]:
        for suffix in EXACT:
            require(files[suffix] == first[suffix], f"repeats differ in {suffix or 'scores'}")
    pids = [process["pid"] for _, processes in repeats for process in processes]
    require(len(set(pids)) == len(pids), "one process served two repeats")


# Run everything.


def _stop_if_asked():
    if _stops:
        sys.exit(128 + _stops[0])


def write(path, data):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)


def launch(jobs, limit):
    """Run at most limit processes at once. The first failure stops the others."""
    waiting, running, printed, times = list(jobs.items()), {}, {}, {}
    try:
        while waiting or running:
            _stop_if_asked()
            while waiting and len(running) < limit:
                key, (command, env) = waiting.pop(0)
                running[key] = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True)
                times[key] = [monotonic(), None]
            for key, child in list(running.items()):
                if child.poll() is None:
                    continue
                times[key][1] = monotonic()
                output = child.communicate()[0]
                del running[key]
                require(child.returncode == 0,
                        f"part {key[1]} of repeat {key[0]} exited {child.returncode}")
                printed[key] = output.strip()
                print(f"part {key[1]} of repeat {key[0]} done in "
                      f"{times[key][1] - times[key][0]:.1f} s, {len(waiting) + len(running)} left",
                      file=sys.stderr, flush=True)
            sleep(0.05)
    finally:
        for child in running.values():
            child.kill()
        for child in running.values():
            child.wait()
    return printed, times


def run(args):
    scorer = runpy.run_path(str(args.scorer))
    pairs = scorer["inventory"](args.stage, args.manifest_sha256)
    batches = list(scorer["batches"](pairs))
    lengths = [batch[0]["samples_per_channel"] for batch in batches]
    cpus, memory = _limits()
    if args.cpus is not None:
        cpus = min(cpus, args.cpus)
    processes = max(1, min(cpus, memory // PROCESS_BYTES))
    count = args.parts or choose_parts(lengths, processes, args.repeats)
    require(1 <= count <= min(MAX_PARTS, len(batches)), "invalid number of parts")
    plan = split(lengths, count)
    at_once = min(processes, count * args.repeats)
    print(f"{args.repeats} repeats of {count} parts, {at_once} processes at once on {cpus} CPUs. "
          f"They need up to {at_once * PROCESS_BYTES / 1024**3:.0f} GiB of memory.",
          file=sys.stderr, flush=True)

    wheel = os.environ["ZIMT_WHEEL_SHA256"]
    common = {
        "run": secrets.token_hex(16), "scorer": str(args.scorer.resolve()),
        "stage": str(args.stage), "manifest_sha256": args.manifest_sha256,
        "capability": args.capability,
    }
    expected = {
        "run": common["run"], "manifest_sha256": args.manifest_sha256, "wheel_sha256": wheel,
        "capability": args.capability, "files": sources(args.scorer),
    }
    try:
        args.output.mkdir(mode=0o700)
    except OSError:
        raise Refused("cannot create a new output directory") from None
    try:
        result = _run_parts(args, plan, at_once, cpus, batches, pairs, common, expected)
        _stop_if_asked()
        return result
    except BaseException:
        # We made this directory, and it holds no complete result.
        shutil.rmtree(args.output, ignore_errors=True)
        raise


def _run_parts(args, plan, at_once, cpus, batches, pairs, common, expected):
    count = len(plan)
    # The parts hold private distances. We delete them on success and on failure.
    with TemporaryDirectory(dir=args.output, prefix="parts-") as folder:
        jobs = {}
        by_length = sorted(
            range(count),
            key=lambda i: -sum(batches[n - 1][0]["samples_per_channel"] for n in plan[i]))
        for i in by_length:
            for repeat in range(1, args.repeats + 1):
                spec = dict(common, repeat=repeat, part=i + 1, batches=plan[i])
                env = dict(os.environ, ZIMT_ODAQ_DEVICE=DEVICE, ZIMT_OBSERVE_CALLS="1",
                           ZIMT_ODAQ_BATCHES=",".join(map(str, plan[i])),
                           **dict.fromkeys(THREADS, "1"))
                jobs[repeat, i + 1] = (
                    [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--part",
                     json.dumps(spec), str(Path(folder) / f"{repeat}-{i + 1}")], env)
        printed, times = launch(jobs, at_once)
        repeats, settings = [], None
        for repeat in range(1, args.repeats + 1):
            keys = [(repeat, i + 1) for i in range(count)]
            for r, i in keys:
                require((Path(folder) / f"{r}-{i}").is_file(), f"part {i} of repeat {r} wrote no record")
            parts = [((Path(folder) / f"{r}-{i}").read_bytes(), printed[r, i]) for r, i in keys]
            files, details, used = merge(batches, pairs, parts, dict(expected, repeat=repeat))
            settings = settings or used
            require(used == settings, "repeats used other settings")
            files[".process"] = dumps({
                # The release reader compares one process ID for each repeat. We give the first part's.
                "pid": details[0]["pid"],
                "elapsed_s": round(max(times[key][1] for key in keys)
                                   - min(times[key][0] for key in keys), 3),
                "peak_rss_kib": max(process["peak_rss_kib"] for process in details),
                "peak_gpu_bytes": None,
                "receipt_sha256": sha256(files[".installed.json"]),
                "parts": details,
            })
            repeats.append((files, details))
        compare_repeats(repeats)
    for repeat, (files, _) in enumerate(repeats, 1):
        for suffix, data in files.items():
            write(args.output / f"{repeat}.json{suffix}", data)
    return {
        "repeats": args.repeats, "parts": count, "processes_at_once": at_once, "cpus": cpus,
        "pairs": len(pairs), "channels": 2 * len(pairs), "settings": settings,
        "elapsed_s": round(max(t[1] for t in times.values()) - min(t[0] for t in times.values()), 3),
        "peak_rss_kib": max(process["peak_rss_kib"] for _, d in repeats for process in d),
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--part"]:
        spec, output = argv[1:]
        try:
            return score_part(json.loads(spec), Path(output))
        except Refused as error:
            raise SystemExit(f"ODAQ part refused: {error}") from None
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scorer", type=Path, help="benchmarks/odaq.py")
    parser.add_argument("stage", type=Path)
    parser.add_argument("manifest_sha256")
    parser.add_argument("output", type=Path, help="new private directory")
    parser.add_argument("--repeats", type=int, choices=range(2, 5), default=2)
    parser.add_argument("--cpus", type=int, help="use at most this many CPUs")
    parser.add_argument("--parts", type=int, help="parts per repeat, instead of our own choice")
    parser.add_argument("--capability", help="require this PyTorch CPU capability, such as AVX512")
    args = parser.parse_args(argv)
    if args.cpus is not None and args.cpus < 1:
        parser.error("--cpus must be at least 1")
    if args.parts is not None and args.parts < 1:
        parser.error("--parts must be at least 1")
    # Python would leave the other processes running if one of these signals ended this one.
    # We only note a signal, so that none can end us between starting a process and keeping it.
    # nohup ignores SIGHUP, and we leave that as it is.
    for number in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(number) != signal.SIG_IGN:
            signal.signal(number, lambda number, _: _stops.append(number))
    try:
        print(json.dumps(run(args)))
    except (ValueError, KeyError) as error:
        # The scorer's own refusals are ValueErrors, and also name no private value.
        parser.exit(2, f"ODAQ split refused: {error if isinstance(error, ValueError) else 'invalid input'}\n")


if __name__ == "__main__":
    main()
