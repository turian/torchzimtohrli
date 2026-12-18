"""Opt-in staged-pair worker for the proposed Google profile. See docs/adapter.md."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import tomllib
import warnings
from collections import defaultdict
from dataclasses import dataclass
from importlib.metadata import version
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
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _load_candidate_version(script_path: Path) -> str:
    """Read the torchzimtohrli version from the enclosing checkout's pyproject.toml."""
    resolved = script_path.resolve()
    if len(resolved.parents) <= 2:
        raise FileNotFoundError(
            f"{resolved}: missing torchzimtohrli pyproject.toml; run score_pairs.py from a torchzimtohrli checkout"
        )
    pyproject_path = resolved.parents[2] / "pyproject.toml"
    if not pyproject_path.is_file():
        raise FileNotFoundError(
            f"{pyproject_path}: missing torchzimtohrli pyproject.toml; run score_pairs.py from a torchzimtohrli checkout"
        )
    project = tomllib.loads(pyproject_path.read_text(encoding="utf-8")).get("project")
    if (
        not isinstance(project, dict)
        or project.get("name") != "torchzimtohrli"
        or not isinstance(project.get("version"), str)
        or not project["version"]
    ):
        raise ValueError(
            f"{pyproject_path}: expected project.name == 'torchzimtohrli' with a non-empty string project.version"
        )
    return project["version"]


GOOGLE_PIN = "bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94"
CANDIDATE = _load_candidate_version(Path(__file__))
METRIC = f"torchzimtohrli_{CANDIDATE.replace('.', '_')}_{GOOGLE_PIN}"
FIELDS = {
    "pair_key", "item_key", "role",
    "reference_path", "reference_sha256", "output_path", "output_sha256",
}
EXCURSION_OUTPUTS = (
    "reference_peak_absolute",
    "reference_samples_outside_unit_range",
    "estimate_peak_absolute",
    "estimate_samples_outside_unit_range",
)


@dataclass(frozen=True)
class Pair:
    key: str
    reference: Path
    reference_hash: str
    estimate: Path
    estimate_hash: str


@dataclass(frozen=True, slots=True)
class ClippedSide:
    """One side clipped to [-1, 1] on CPU alongside its raw excursion levels."""

    samples: torch.Tensor
    peak_absolute: float
    samples_outside_unit_range: int


def _unique(entries: list[tuple[str, object]]) -> dict:
    obj = dict(entries)
    if len(obj) != len(entries):
        raise ValueError("duplicate JSON field")
    return obj


def _regular(path: Path) -> Path:
    # Follow staged links, but avoid blocking on a pipe before reading.
    if not S_ISREG(path.stat().st_mode):
        raise ValueError(f"{path}: expected a regular file")
    return path


def _jsonl_lines(text: str) -> list[str]:
    if not text:
        return []
    # Translate CR/CRLF/LF like universal newlines without splitting on Unicode
    # line separators (\u2028, \u2029, \x85, etc.), which are valid in JSON strings.
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if normalized.endswith("\n"):
        normalized = normalized[:-1]
    return normalized.split("\n")


def _check_scores_path(scores: Path) -> None:
    if scores.is_dir():
        raise ValueError(f"{scores}: scores path must not be a directory")
    if not scores.parent.is_dir():
        raise ValueError(f"{scores.parent}: scores parent must be an existing directory")


def read_manifest(path: Path, scores: Path) -> list[Pair]:
    """Keys are opaque. Reject ambiguous input before writing any results."""
    _check_scores_path(scores)
    destination = scores.resolve()
    if destination == path.resolve():
        raise ValueError("scores would overwrite the manifest")
    pairs = []
    seen = set()
    raw = _regular(path).read_bytes().decode("utf-8")
    for number, line in enumerate(_jsonl_lines(raw), 1):
        row = json.loads(line, object_pairs_hook=_unique)
        if not isinstance(row, dict) or row.keys() != FIELDS:
            raise ValueError(f"line {number}: invalid pair fields")
        for field, value in row.items():
            if field in ("item_key", "role") and value is None:
                continue
            if not isinstance(value, str) or not value:
                raise ValueError(f"line {number}: invalid {field}")
            if field.endswith("_sha256") and not re.fullmatch("[0-9a-f]{64}", value):
                raise ValueError(f"line {number}: invalid {field}")
        key = row["pair_key"]
        if key in seen:
            raise ValueError(f"line {number}: duplicate pair_key")
        seen.add(key)
        ref, est = Path(row["reference_path"]), Path(row["output_path"])
        if destination in (ref.resolve(), est.resolve()):
            raise ValueError(f"line {number}: scores would overwrite audio")
        pairs.append(Pair(key, ref, row["reference_sha256"], est, row["output_sha256"]))
    if not pairs:
        raise ValueError("empty pair manifest")
    _verify_inventory(pairs)
    return pairs


def _verify_inventory(pairs: list[Pair]) -> None:
    """Authenticate every row before scoring, streaming each distinct file once."""
    digests = {}
    for pair in pairs:
        for path, expected in (
            (pair.reference, pair.reference_hash), (pair.estimate, pair.estimate_hash),
        ):
            if path not in digests:
                with _regular(path).open("rb") as stream:
                    digests[path] = hashlib.file_digest(stream, "sha256").hexdigest()
            if digests[path] != expected:
                raise ValueError(f"{path}: staged SHA-256 mismatch")


def _verified_bytes(path: Path, digest: str) -> bytes:
    data = _regular(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path}: staged SHA-256 mismatch")
    return data


def _channels(path: Path, digest: str) -> torch.Tensor:
    import numpy as np
    import torch
    from scipy.io import wavfile

    # Hash and decode the same snapshot, even if the path later changes.
    with warnings.catch_warnings():
        warnings.simplefilter("error", wavfile.WavFileWarning)
        rate, data = wavfile.read(io.BytesIO(_verified_bytes(path, digest)))
    if rate != 48_000 or data.dtype != np.float32:
        raise ValueError(f"{path}: expected 48 kHz float32 WAV")
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or not data.size or data.shape[1] not in (1, 2):
        raise ValueError(f"{path}: expected nonempty mono or stereo WAV")
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: nonfinite sample")
    return torch.from_numpy(data.T.copy())


def _clipped_side(samples: torch.Tensor) -> ClippedSide:
    """Clip nonempty finite float32 samples to [-1, 1] and measure raw levels."""
    import torch

    if samples.dtype != torch.float32 or samples.numel() == 0:
        raise ValueError(
            f"expected nonempty float32 samples, got {samples.dtype} {tuple(samples.shape)}"
        )
    if not bool(torch.isfinite(samples).all().item()):
        raise ValueError("samples must be finite")
    magnitudes = samples.abs()
    return ClippedSide(
        samples=samples.clamp(-1.0, 1.0),
        peak_absolute=float(magnitudes.max().item()),
        samples_outside_unit_range=int((magnitudes > 1.0).sum(dtype=torch.int64).item()),
    )


def _scored(value: float) -> dict:
    return {"value": value, "status": "scored", "reason": None}


def _excursion_outputs(reference: ClippedSide, estimate: ClippedSide) -> dict[str, dict]:
    values = (
        reference.peak_absolute,
        float(reference.samples_outside_unit_range),
        estimate.peak_absolute,
        float(estimate.samples_outside_unit_range),
    )
    return {
        name: _scored(value)
        for name, value in zip(EXCURSION_OUTPUTS, values, strict=True)
    }


def _missing(channels: int, status: str, reason: str) -> list[dict]:
    return [{"value": None, "status": status, "reason": reason} for _ in range(channels)]


def _score(group, device: str) -> list[list[dict]]:
    """Isolate a failed call by retrying its members individually on the same device."""
    import torch
    from torchzimtohrli import zimtohrli

    channels = group[0][1].shape[0]
    try:
        with torch.inference_mode():
            ref = torch.stack([a for _, a, _ in group]).to(device)
            est = torch.stack([b for _, _, b in group]).to(device)
            values = zimtohrli(est, ref, fs=48_000).cpu()
    except (ValueError, RuntimeError, FloatingPointError) as error:
        print(f"scoring failed for {[key for key, _, _ in group]!r}: {error}", file=sys.stderr)
        if len(group) == 1:
            return [_missing(channels, "failed", "candidate_scoring_error")]
    else:
        if values.shape != (len(group), channels):
            raise ValueError("unexpected candidate result shape")
        # zimtohrli raises FloatingPointError for any nonfinite lane.
        # Only the native workers can report an undefined upstream measurement.
        return [
            [_scored(value) for value in row]
            for row in values.tolist()
        ]
    return [_score([item], device)[0] for item in group]


def _result(key: str, channels: list[dict], excursions: dict[str, dict]) -> dict:
    return {
        "pair_key": key,
        "metric_name": METRIC,
        "outputs": {"channel_distances": channels, **excursions},
    }


def _batches(groups):
    """Split equal shapes before stacking or transferring the waveforms."""
    for (channels, samples), group in groups.items():
        # docs/api.md allows 28 lanes beyond eight seconds. The public
        # scorer still decides whether an individual duration is supported.
        size = 28 // channels if samples > 8 * 48_000 else len(group)
        yield from batched(group, size)


def _results(block: tuple[Pair, ...], device: str):
    groups = defaultdict(list)
    outcomes = {}
    excursions = {}
    for pair in block:
        ref = _channels(pair.reference, pair.reference_hash)
        est = _channels(pair.estimate, pair.estimate_hash)
        if ref.shape != est.shape:
            raise ValueError(f"{pair.key}: mismatched WAV shapes")
        clipped_ref = _clipped_side(ref)
        clipped_est = _clipped_side(est)
        excursions[pair.key] = _excursion_outputs(clipped_ref, clipped_est)
        groups[ref.shape].append((pair.key, clipped_ref.samples, clipped_est.samples))

    for batch in _batches(groups):
        for (key, _, _), scores in zip(batch, _score(batch, device), strict=True):
            outcomes[key] = scores
    for pair in block:
        yield _result(pair.key, outcomes[pair.key], excursions[pair.key])


def score_pairs(
    pairs: Path, scores: Path, *, device: str = "cpu", batch_size: int = 14,
    timings: bool = False,
) -> None:
    start = perf_counter_ns()
    import torch

    torch_import_ns = perf_counter_ns() - start

    if version("torchzimtohrli") != CANDIDATE:
        raise ValueError(f"this worker requires torchzimtohrli {CANDIDATE}")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"unavailable device: {device}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch size must be an integer")
    if not 1 <= batch_size <= 32:
        raise ValueError("batch size must be in [1, 32]")
    start = perf_counter_ns()
    manifest = read_manifest(pairs, scores)
    if timings:
        preflight_ns = perf_counter_ns() - start
        report = {"torch_import_ns": torch_import_ns, "preflight_ns": preflight_ns}
        print(json.dumps(report), file=sys.stderr)
    with TemporaryDirectory(dir=scores.parent) as temporary:
        result_path = Path(temporary) / "candidate.jsonl"
        with result_path.open("w", encoding="utf-8") as stream:
            for block in batched(manifest, batch_size):
                for result in _results(block, device):
                    stream.write(json.dumps(result, allow_nan=False) + "\n")
        result_path.replace(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=14)
    parser.add_argument(
        "--timings", action="store_true",
        help="Report Torch import and manifest validation (including hashing) in ns on stderr",
    )
    args = parser.parse_args()
    score_pairs(
        args.pairs, args.scores, device=args.device, batch_size=args.batch_size, timings=args.timings
    )
