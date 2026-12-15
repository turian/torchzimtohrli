"""Score a verified ODAQ stage offline and publish only a complete set of rows."""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile

VERSION = "odaq-v1-bsu"
RATE = 48_000


def checked(path, digest, size=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file for {path.name}")
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"wrong PCM length for {path.name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def inventory(stage, manifest_sha256):
    manifest = json.loads(checked(stage / "manifest.json", manifest_sha256))
    if manifest["version"] != VERSION or manifest["sample_rate"] != RATE:
        raise ValueError("expected odaq-v1-bsu at 48000 Hz")
    pairs = manifest["pairs"]
    if not isinstance(pairs, list) or len(pairs) != 210:
        raise ValueError("expected 210 ODAQ pairs")
    seen, trials, references = set(), Counter(), {}
    for pair in pairs:
        key = pair["id"]
        if not isinstance(key, str) or not re.fullmatch(
            r"[^/\\\x00-\x1f]+/[^/\\\x00-\x1f]+\.wav", key
        ):
            raise ValueError("expected a trial/file.wav identifier")
        trial, name = key.split("/")
        if key in seen or trial in (".", "..") or name == "reference.wav":
            raise ValueError(f"duplicate or invalid ODAQ identifier {key}")
        seen.add(key)
        trials[trial] += 1
        n = pair["samples_per_channel"]
        if pair["channels"] != 2 or type(n) is not int or n <= 0:
            raise ValueError(f"expected nonempty stereo PCM for {key}")
        for value in (pair["reference_sha256"], pair["estimate_sha256"]):
            if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
                raise ValueError(f"invalid PCM digest for {key}")
        reference = (pair["reference_sha256"], n)
        if references.setdefault(trial, reference) != reference:
            raise ValueError(f"inconsistent reference for {trial}")
    if len(trials) != 30 or set(trials.values()) != {7}:
        raise ValueError("expected 30 trials with seven estimates each")
    return pairs


def batches(pairs):
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair["samples_per_channel"]].append(pair)
    for group in groups.values():
        yield from batched(group, 14)


def score(stage, pairs, device):
    import torch
    from torchzimtohrli.functional import zimtohrli

    if sys.byteorder != "little":
        raise RuntimeError("this reader requires a little-endian host")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    def waveforms(batch, field):
        n = batch[0]["samples_per_channel"]
        signals = []
        for pair in batch:
            digest = pair[field]
            data = checked(stage / f"{digest}.f32le", digest, 2 * n * 4)
            signals.append(torch.frombuffer(bytearray(data), dtype=torch.float32).view(2, n))
        return torch.stack(signals).to(device)

    results = {}
    with torch.inference_mode():
        for batch in batches(pairs):
            preds = waveforms(batch, "estimate_sha256")
            target = waveforms(batch, "reference_sha256")
            values = zimtohrli(preds, target, fs=RATE)
            if values.device != preds.device or values.shape != (len(batch), 2):
                raise ValueError("unexpected channel output shape or device")
            if not torch.isfinite(values).all():
                raise ValueError("nonfinite channel distance")
            for pair, channels in zip(batch, values.tolist(), strict=True):
                results[pair["id"]] = channels
    return [{"id": p["id"], "distances": results[p["id"]]} for p in pairs]


def run(stage, manifest_sha256, output, device):
    if output.exists() or output.is_symlink():
        raise FileExistsError("choose a new output file")
    pairs = inventory(stage, manifest_sha256)
    rows = score(stage, pairs, device)
    result = {
        "version": VERSION,
        "manifest_sha256": manifest_sha256,
        "profile": "torch",
        "rows": rows,
    }
    # Publish the completed file atomically, without replacing an existing receipt.
    with NamedTemporaryFile(mode="w", dir=output.parent) as temp:
        json.dump(result, temp, allow_nan=False)
        temp.flush()
        os.link(temp.name, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("manifest_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    try:
        run(args.stage, args.manifest_sha256, args.output, args.device)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, FloatingPointError) as exc:
        parser.exit(2, f"ODAQ blocked: {exc}\n")
