"""Replay the independent synthetic-v1 regression export through the public CPU API."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import struct
import sys
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

# The inventory and native observations are independent of the candidate.
# https://github.com/turian/verifyzimtohrli/issues/18#issuecomment-7727507983
INVENTORY_SHA256 = "bfb6fba02f9cb89e24056236aeb1bb56ff3b5e3b26c291d0da29339f16042bee"
GOOGLE_SHA256 = "570a4b78aec9c0845194a13c75705f237cf953e69531d3c2b7e9f1d15e0974be"
PROFILE = "google_latest"

# Published input SHA-256 pairs and Google distance words for channel zero.
# https://github.com/turian/verifyzimtohrli/issues/17#issuecomment-7729565718
CPU_CONTROLS = {
    "first-31": (
        "2590ceb142539e1933b812949682c224a63fac55951754fea9cc697e651f4293",
        "7b8ec8dd836b564f0c85ad088fc744de820345204e154bc1503e04e9d6fdd9f1",
        "3b9dca00",
    ),
    "final-31": (
        "7b8ec8dd836b564f0c85ad088fc744de820345204e154bc1503e04e9d6fdd9f1",
        "84def411d21e7f6b8b45a68e8880c8a5272db630661f6f51f4bea3996e71814c",
        "3c6e37c0",
    ),
}


class Pair(NamedTuple):
    reference: bytearray
    estimate: bytearray
    channels: list[dict]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path, expected=None):
    def unique(items):
        value = dict(items)
        if len(items) != len(value):
            raise ValueError("duplicate JSON key")
        return value

    if path.is_symlink() or not path.is_file():
        raise ValueError("expected regular file")
    data = path.read_bytes()
    if expected is not None and sha256(data) != expected:
        raise ValueError("inventory SHA-256")
    return json.loads(data, object_pairs_hook=unique)


def exact(actual, expected, label):
    # JSON numbers in integer fields must exclude booleans and floats.
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True):
        raise ValueError(label)


def decode(case, fixture):
    name, shape = case["id"], case["shape"]
    channels, samples = shape
    exact(
        {k: v for k, v in fixture.items() if k not in ("reference", "estimate")},
        {"recipe": "synthetic-v1/" + name, "sample_rate": 48000, "units": "normalized"},
        name + " fixture",
    )
    rows = [{"id": name, "channel": i, "samples": samples} for i in range(channels)]
    signals = []
    for role in ("reference", "estimate"):
        array = fixture[role]
        key = role + "_sha256"
        exact(
            {k: v for k, v in array.items() if k != "words"},
            {
                "dtype": "f32", "axes": ["channel", "sample"], "origin": [0, 0],
                "shape": shape, "valid": shape, "sha256": case[key],
            },
            f"{name} {role} metadata",
        )
        words = array["words"]
        if (
            not isinstance(words, list) or len(words) != channels * samples
            or not all(isinstance(w, str) and re.fullmatch("[0-9a-f]{8}", w) for w in words)
        ):
            raise ValueError(f"{name} {role} words")
        data = bytearray(struct.pack(f"<{len(words)}I", *(int(w, 16) for w in words)))
        if sha256(data) != case[key]:
            raise ValueError(f"{name} {role} SHA-256")
        stride = 4 * samples
        for i, row in enumerate(rows):
            row[key] = sha256(data[i * stride : (i + 1) * stride])
        signals.append(data)
    return Pair(*signals, rows)


def preflight(inventory, directory, *, cpu_diagnostic=False):
    cases = read_json(inventory, INVENTORY_SHA256)
    if cpu_diagnostic:
        cases = [case for case in cases if case["id"] in CPU_CONTROLS]
        expected = [
            {"id": name, "shape": [1, 31], "reference_sha256": ref, "estimate_sha256": est}
            for name, (ref, est, _) in CPU_CONTROLS.items()
        ]
        exact(cases, expected, "CPU diagnostic inventory")
    names = {case["id"] + ".json" for case in cases}
    if directory.is_symlink() or (
        not cpu_diagnostic and {p.name for p in directory.iterdir()} != names
    ):
        raise ValueError("incomplete or unexpected synthetic-v1 files")
    # Score the same bytes checked here, even if the files change.
    return [decode(case, read_json(directory / (case["id"] + ".json"))) for case in cases]


def score_word(value):
    if type(value) is not float or not math.isfinite(value):
        raise ValueError("expected finite float distance")
    try:
        packed = struct.pack(">f", value)
    except OverflowError as error:
        raise ValueError("expected binary32 distance") from error
    if struct.unpack(">f", packed)[0] != value:
        raise ValueError("expected binary32 distance")
    return packed.hex()


def score_digest(rows):
    """Encode either observation set in the verifier's target comparison domain."""
    observations = [
        [row["id"], row["channel"], "scored", score_word(row["distance"])] for row in rows
    ]
    payload = ["synthetic-scores-v1", INVENTORY_SHA256, PROFILE, observations]
    return sha256(json.dumps(payload, separators=(",", ":")).encode("ascii"))


def native_rows(report, pairs):
    profile = report["profiles"][PROFILE]
    exact(
        [report["schema"], report["sample_rate"], report["dtype"], profile["exit_status"]],
        ["native-smoke-v1", 48000, "f32le", 0],
        "native profile",
    )
    rows = profile["rows"]
    expected = [channel for pair in pairs for channel in pair.channels]
    for row, channel in zip(rows, expected, strict=True):
        exact({k: v for k, v in row.items() if k != "distance"}, channel, "native channel")
    if score_digest(rows) != GOOGLE_SHA256:
        raise ValueError("native scores SHA-256")
    return rows


def compare(rows, native):
    digest = score_digest(rows)
    result = {
        "target_profile": PROFILE,
        "target_score_sha256": GOOGLE_SHA256,
        "candidate_score_sha256": digest,
        "exact_digest_match": digest == GOOGLE_SHA256,
        "channel_differences": None,
    }
    if native is not None:
        changes = []
        for row, expected in zip(rows, native, strict=True):
            exact({**row, "distance": None}, {**expected, "distance": None}, "candidate channel")
            actual, target = score_word(row["distance"]), score_word(expected["distance"])
            if actual != target:
                changes.append({
                    "id": row["id"], "channel": row["channel"],
                    "candidate_word": actual, "native_word": target,
                    "absolute_error": abs(row["distance"] - expected["distance"]),
                })
        result["channel_differences"] = changes
    return result


def cpu_identity(machine, dispatch, version, cpuinfo):
    """Keep numeric identifiers for the first processor, never free-form host strings."""
    ids = {}
    for line in cpuinfo:
        if not line.strip():
            break
        key, _, value = line.partition(":")
        if key.strip() in ("cpu family", "model") and re.fullmatch(r"[0-9]{1,3}", value.strip()):
            ids[key.strip()] = int(value)
    capabilities = {"DEFAULT", "NO AVX", "AVX", "AVX2", "AVX512", "NEON", "SVE256"}
    release = re.fullmatch(r"[0-9]{1,3}([.][0-9]{1,3}){2}([+]cpu)?", version)
    return {
        "machine": machine if machine in {"x86_64", "aarch64", "arm64"} else "UNKNOWN",
        "cpu_family": ids.get("cpu family"), "cpu_model": ids.get("model"),
        "cpu_dispatch": dispatch if dispatch in capabilities else "UNKNOWN",
        "torch": version if release else "UNKNOWN",
    }


def cpu_settings():
    import torch

    identity = platform.machine(), torch.backends.cpu.get_cpu_capability(), str(torch.__version__)
    try:
        with open("/proc/cpuinfo", encoding="ascii", errors="replace") as stream:
            settings = cpu_identity(*identity, stream)
    except OSError:
        settings = cpu_identity(*identity, ())
    return {
        **settings, "python": ".".join(map(str, sys.version_info[:3])),
        "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def diagnostic_rows(rows):
    witnesses = []
    for row, (name, (ref, est, word)) in zip(rows, CPU_CONTROLS.items(), strict=True):
        expected = {
            "id": name, "channel": 0, "samples": 31,
            "reference_sha256": ref, "estimate_sha256": est,
        }
        exact({k: v for k, v in row.items() if k != "distance"}, expected, "CPU diagnostic row")
        actual = score_word(row["distance"])
        target = struct.unpack(">f", bytes.fromhex(word))[0]
        witnesses.append({
            **expected, "native_word": word, "candidate_word": actual,
            "exact_match": actual == word, "signed_error": row["distance"] - target,
        })
    return witnesses


def permuted_batches(pairs):
    """Rotate each exact shape by one position, leaving singletons intact."""
    groups = {}
    for index, pair in enumerate(pairs):
        shape = len(pair.channels), pair.channels[0]["samples"]
        groups.setdefault(shape, []).append(index)
    return [indices[1:] + indices[:1] for indices in groups.values()]


def measure(pairs, *, cpu_diagnostic=False, batches=None):
    import torch
    import torchzimtohrli
    from torchzimtohrli.functional import zimtohrli

    if sys.byteorder != "little":
        raise ValueError("the CPU replay requires little-endian float32")

    def waveform(data, count):
        return torch.frombuffer(data, dtype=torch.float32).reshape(count, -1)

    # Preserve the original [C,T] public call for individual controls.
    calls = batches if batches is not None else [[i] for i in range(len(pairs))]
    completed = []
    results = {}
    with torch.inference_mode():
        for indices in calls:
            count = len(pairs[indices[0]].channels)
            estimates = [waveform(pairs[i].estimate, count) for i in indices]
            references = [waveform(pairs[i].reference, count) for i in indices]
            if batches is None:
                preds, target = estimates[0], references[0]
            else:
                preds, target = torch.stack(estimates), torch.stack(references)
            scores = zimtohrli(preds, target, fs=48000)
            if (
                scores.shape != preds.shape[:-1] or scores.dtype != torch.float32
                or scores.device.type != "cpu"
            ):
                raise ValueError("unexpected channel output")
            for index, distances in zip(indices, scores.reshape(-1, count).tolist(), strict=True):
                if index in results:
                    raise ValueError("duplicate replay pair")
                results[index] = distances
            if batches is not None:
                completed.append({"shape": list(preds.shape), "indices": indices.copy()})
    rows = [
        {**channel, "distance": distance}
        for index, pair in enumerate(pairs)
        for channel, distance in zip(pair.channels, results[index], strict=True)
    ]
    if cpu_diagnostic:
        return rows, cpu_settings(), completed
    package = Path(torchzimtohrli.__file__).parent
    return rows, {
        "module_sha256": {p.name: sha256(p.read_bytes()) for p in sorted(package.glob("*.py"))},
        "python": platform.python_version(), "torch": torch.__version__,
        "machine": platform.machine(), "cpu_dispatch": torch.backends.cpu.get_cpu_capability(),
        "threads": torch.get_num_threads(),
    }, completed


def staged_output(destination):
    try:
        destination.lstat()  # Includes dangling symlinks and preserves other I/O errors.
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError("choose a new output file")
    return NamedTemporaryFile(mode="w", dir=destination.parent)


@contextmanager
def private_output(destination, order_path=None):
    """Publish the report last and undo our sidecar if the report link fails."""
    with staged_output(destination) as stream, (
        staged_output(order_path) if order_path is not None else nullcontext()
    ) as order:
        yield stream, order
        stream.flush()
        if order is not None:
            order.flush()
            os.link(order.name, order_path)
        try:
            os.link(stream.name, destination)
        except OSError:
            if order is not None:
                with suppress(FileNotFoundError):
                    if os.path.samestat(order_path.lstat(), os.fstat(order.fileno())):
                        order_path.unlink()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--native", type=Path)
    mode.add_argument(
        "--native-batches", type=Path, metavar="FILE",
        help="compare native rows after rotating each exact [channels, samples] group by one "
        "and scoring [batch, channels, samples] in a single call per group. "
        "Groups of one stay as they are. "
        "Write the call order to OUTPUT.batch-order.json",
    )
    mode.add_argument("--cpu-diagnostic", action="store_true", help="replay only first-31 and final-31")
    args = parser.parse_args(argv)
    pairs = preflight(args.inventory, args.directory, cpu_diagnostic=args.cpu_diagnostic)
    native_path = args.native or args.native_batches
    native = native_rows(read_json(native_path), pairs) if native_path else None
    batches = permuted_batches(pairs) if args.native_batches else None
    order_path = Path(str(args.output) + ".batch-order.json") if batches is not None else None
    with private_output(args.output, order_path) as (stream, order):
        rows, environment, completed = measure(
            pairs, cpu_diagnostic=args.cpu_diagnostic, batches=batches
        )
        if args.cpu_diagnostic:
            diagnostic = {
                "schema": "torch-cpu-diagnostic-v1", "inventory_sha256": INVENTORY_SHA256,
                "sample_rate": 48000, "dtype": "f32le", "target_profile": PROFILE,
                "full_native_score_sha256": GOOGLE_SHA256,
                "settings": environment, "rows": diagnostic_rows(rows), "benchmark_pairs": 0,
            }
            json.dump(diagnostic, stream, allow_nan=False)
            return
        comparison = compare(rows, native)
        report = {
            "schema": "torch-cpu-controls-v1", "inventory_sha256": INVENTORY_SHA256,
            "sample_rate": 48000, "dtype": "f32le", "environment": environment,
            "pairs": len(pairs), "channels": len(rows), "benchmark_pairs": 0,
            "rows": rows, "comparison": comparison,
        }
        json.dump(report, stream, allow_nan=False)
        if order is not None:
            json.dump({
                "schema": "torch-cpu-batch-order-v1",
                "inventory_sha256": INVENTORY_SHA256,
                "candidate_score_sha256": comparison["candidate_score_sha256"],
                "calls": completed,
            }, order, allow_nan=False)
    if batches is not None:
        print("Permuted CPU batches", len(completed))
    print(f"CPU controls {len(pairs)} pairs, {len(rows)} channels, 0 benchmark pairs")
    print("Candidate score SHA-256", comparison["candidate_score_sha256"])
    print("Exact Google digest match", comparison["exact_digest_match"])
    changes = comparison["channel_differences"]
    print("Differing channels", len(changes) if changes is not None else "UNMEASURED")


if __name__ == "__main__":
    main()
