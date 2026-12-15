"""Score a verified ODAQ stage offline and publish only a complete set of rows."""

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile

VERSION = "odaq-v1-bsu"
RATE = 48_000
MAX_SAMPLES = 17 * RATE  # At most 14 stereo pairs per forward call.
DIGEST = re.compile("[0-9a-f]{64}")
# Match the verifier's trial and estimate stems. IDs never become filenames.
NAME = r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*"
PAIR_ID = re.compile(rf"({NAME})/({NAME})\.wav")


def checked(path, digest, size=None):
    if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
        raise ValueError("invalid SHA-256 pin")

    def open_regular(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    try:
        with open(path, "rb", opener=open_regular) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("expected a regular file")
            if size is not None and info.st_size != size:
                raise ValueError("wrong PCM length")
            data = stream.read() if size is None else stream.read(size + 1)
    except OSError as error:
        raise ValueError("expected a readable regular file") from error
    if size is not None and len(data) != size:
        raise ValueError("wrong PCM length")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("SHA-256 mismatch")
    return data


def _unique_fields(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("duplicate JSON field")
    return data


def _reject_constant(_):
    raise ValueError("nonfinite JSON number")


def inventory(stage, manifest_sha256):
    if stage.is_symlink() or not stage.is_dir():
        raise ValueError("expected a staging directory, without a symlink")
    manifest = json.loads(
        checked(stage / "manifest.json", manifest_sha256),
        object_pairs_hook=_unique_fields,
        parse_constant=_reject_constant,
    )
    if (
        not isinstance(manifest, dict) or manifest.get("version") != VERSION
        or type(manifest.get("sample_rate")) is not int or manifest["sample_rate"] != RATE
    ):
        raise ValueError("expected odaq-v1-bsu at 48000 Hz")
    pairs = manifest.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != 210:
        raise ValueError("expected 210 ODAQ pairs")
    seen, trials, references = set(), Counter(), {}
    for index, pair in enumerate(pairs, 1):
        key = pair.get("id") if isinstance(pair, dict) else None
        match = PAIR_ID.fullmatch(key) if isinstance(key, str) else None
        if not match or key in seen or match[2].lower() == "reference":
            raise ValueError(f"duplicate or invalid ODAQ identifier at row {index}")
        trial = match[1]
        seen.add(key)
        trials[trial] += 1
        n, channels = pair.get("samples_per_channel"), pair.get("channels")
        if type(channels) is not int or channels != 2 or type(n) is not int or n <= 0:
            raise ValueError(f"expected nonempty stereo PCM at row {index}")
        if n > MAX_SAMPLES:
            raise ValueError(f"at most {MAX_SAMPLES} samples per channel at row {index}")
        for value in (pair.get("reference_sha256"), pair.get("estimate_sha256")):
            if not isinstance(value, str) or not DIGEST.fullmatch(value):
                raise ValueError(f"invalid PCM digest at row {index}")
        reference = (pair["reference_sha256"], n)
        if references.setdefault(trial, reference) != reference:
            raise ValueError(f"inconsistent trial reference at row {index}")
    if len(trials) != 30 or set(trials.values()) != {7}:
        raise ValueError("expected 30 trials with seven estimates each")
    return pairs


def preflight(stage, pairs):
    """Validate each distinct payload before the first expensive forward call."""
    if sys.byteorder != "little":
        raise RuntimeError("this reader requires a little-endian host")
    lengths = {}
    for index, pair in enumerate(pairs, 1):
        n = pair["samples_per_channel"]
        for role in ("reference", "estimate"):
            digest = pair[f"{role}_sha256"]
            if digest in lengths:
                if lengths[digest] != n:
                    raise ValueError(f"inconsistent PCM length at row {index}")
                continue
            try:
                data = checked(stage / f"{digest}.f32le", digest, 2 * n * 4)
            except ValueError as error:
                raise ValueError(f"{role} PCM at row {index}: {error}") from error
            # This comparison also rejects NaN and infinities. Inspect the
            # little-endian binary32 words without making a tensor or a copy.
            if not all(-1 <= x <= 1 for x in memoryview(data).cast("f")):
                raise ValueError(f"{role} samples must be finite and in [-1, 1] at row {index}")
            lengths[digest] = n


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
    preflight(stage, pairs)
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
