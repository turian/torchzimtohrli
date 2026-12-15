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
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

# The inventory and native observations are independent of the candidate.
# https://github.com/turian/verifyzimtohrli/issues/18#issuecomment-7727507983
INVENTORY_SHA256 = "bfb6fba02f9cb89e24056236aeb1bb56ff3b5e3b26c291d0da29339f16042bee"
GOOGLE_SHA256 = "570a4b78aec9c0845194a13c75705f237cf953e69531d3c2b7e9f1d15e0974be"
PROFILE = "google_latest"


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


def preflight(inventory, directory):
    cases = read_json(inventory, INVENTORY_SHA256)
    names = {case["id"] + ".json" for case in cases}
    if directory.is_symlink() or {p.name for p in directory.iterdir()} != names:
        raise ValueError("incomplete or unexpected synthetic-v1 files")
    # Check the complete export first. Score the same bytes even if the files change.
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


def measure(pairs):
    import torch
    import torchzimtohrli
    from torchzimtohrli.functional import zimtohrli

    if sys.byteorder != "little":
        raise ValueError("the CPU replay requires little-endian float32")
    rows = []
    with torch.inference_mode():
        for pair in pairs:
            count = len(pair.channels)
            preds = torch.frombuffer(pair.estimate, dtype=torch.float32).reshape(count, -1)
            target = torch.frombuffer(pair.reference, dtype=torch.float32).reshape(count, -1)
            scores = zimtohrli(preds, target, fs=48000)
            if (
                scores.shape != (count,) or scores.dtype != torch.float32
                or scores.device.type != "cpu"
            ):
                raise ValueError("unexpected channel output")
            for channel, distance in zip(pair.channels, scores.tolist(), strict=True):
                rows.append({**channel, "distance": distance})
    package = Path(torchzimtohrli.__file__).parent
    return rows, {
        "module_sha256": {p.name: sha256(p.read_bytes()) for p in sorted(package.glob("*.py"))},
        "python": platform.python_version(), "torch": torch.__version__,
        "machine": platform.machine(), "cpu_dispatch": torch.backends.cpu.get_cpu_capability(),
        "threads": torch.get_num_threads(),
    }


@contextmanager
def private_output(destination):
    """Check availability before scoring and publish exclusively after success."""
    try:
        destination.lstat()  # Includes dangling symlinks and preserves other I/O errors.
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError("choose a new output file")
    with NamedTemporaryFile(mode="w", dir=destination.parent) as stream:
        yield stream
        stream.flush()
        # Another process may have claimed the name since the initial check.
        os.link(stream.name, destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args(argv)
    pairs = preflight(args.inventory, args.directory)
    native = native_rows(read_json(args.native), pairs) if args.native else None
    with private_output(args.output) as stream:
        rows, environment = measure(pairs)
        comparison = compare(rows, native)
        report = {
            "schema": "torch-cpu-controls-v1", "inventory_sha256": INVENTORY_SHA256,
            "sample_rate": 48000, "dtype": "f32le", "environment": environment,
            "pairs": len(pairs), "channels": len(rows), "benchmark_pairs": 0,
            "rows": rows, "comparison": comparison,
        }
        json.dump(report, stream, allow_nan=False)
    print(f"CPU controls {len(pairs)} pairs, {len(rows)} channels, 0 benchmark pairs")
    print("Candidate score SHA-256", comparison["candidate_score_sha256"])
    print("Exact Google digest match", comparison["exact_digest_match"])
    changes = comparison["channel_differences"]
    print("Differing channels", len(changes) if changes is not None else "UNMEASURED")


if __name__ == "__main__":
    main()
