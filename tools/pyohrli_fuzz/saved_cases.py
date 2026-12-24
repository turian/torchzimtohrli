"""Save Google comparisons as short records that rebuild their inputs exactly.

A record holds the recipe of a synthetic input, hashes of its samples, both
results and the versions used. It never holds samples or a campaign seed. We save
finite results only. A nonfinite score may be security-relevant, so we count it
as withheld and leave the campaign to report the kind of failure.
"""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from importlib.metadata import PackageNotFoundError, version
import inspect
import json
import math
import os
from pathlib import Path
import platform
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace

SCHEMA = 1
FILE = "GOOGLE_CASES"
SAVED, COUNTED = "Saved comparison ", "Comparisons "
FAILURES = 5  # We save the first few failures of a stage and then its largest difference.


def samples_sha256(channels):
    return [hashlib.sha256(channel.astype("<f4").tobytes()).hexdigest() for channel in channels]


def source_sha256(*sources):
    """Identify a generator by its source, so an edit cannot go unnoticed."""
    text = "\n".join(s if isinstance(s, str) else inspect.getsource(s) for s in sources)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@lru_cache(maxsize=None)
def versions(commit, google, highway, compiler):
    import numpy
    import torch
    import torchzimtohrli

    package, digest = Path(torchzimtohrli.__file__).parent, hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    try:
        installed = version("torchzimtohrli")
    except PackageNotFoundError:
        installed = "not installed"
    return {
        "torchzimtohrli": installed, "scorer_commit": commit, "scorer_sha256": digest.hexdigest()[:16],
        "google_zimtohrli": google, "highway": highway, "google_compiler": compiler,
        "torch": torch.__version__, "torch_cpu": torch.backends.cpu.get_cpu_capability(),
        "numpy": numpy.__version__, "python": platform.python_version(), "machine": platform.machine(),
    }


def number(word):
    return struct.unpack(">f", bytes.fromhex(word))[0]


def result(score, path_length=None, path_sha256=None):
    """Describe one score by its exact binary32 word, and its alignment path if we checked it."""
    return {"score": score, "path_length": path_length, "path_sha256": path_sha256}


def difference(row):
    return abs(number(row["torch"]["score"]) - number(row["google"]["score"]))


class SavedGoogle:
    """Answer with a record's saved Google results, so a replay needs no C++ compiler."""

    def __init__(self, record):
        hashes = record["samples_sha256"]
        self.results = {}
        for row in record["results"]:
            key = tuple(hashes[name][row["channel"]] for name in ("reference", "estimate"))
            self.results[key] = row["google"]
        self.ready_info = SimpleNamespace(compiler_version=record["versions"]["google_compiler"])

    def eval_f32_files(self, reference, estimate, samples, *, verify_distance=False):
        saved = self.results[tuple(hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (reference, estimate))]
        return SimpleNamespace(dist_f32_hex=saved["score"], distance=number(saved["score"]),
                               path_len=saved["path_length"], path_sha256=saved["path_sha256"])


def read(text):
    """Return the records in a job log or cases file, ignoring other lines."""
    lines = [line.partition(SAVED)[2] for line in text.splitlines() if SAVED in line]
    records = [json.loads(line) for line in lines] or ([json.loads(text)] if text.lstrip().startswith("{") else [])
    if any(record.get("schema") != SCHEMA for record in records):
        raise ValueError("The saved comparison uses another schema. Replay it from the commit that saved it.")
    return records


def write(line):
    if path := os.environ.get(FILE):
        with open(path, "a", encoding="utf-8") as out:
            out.write(line + "\n")


class Cases:
    """Count one stage's comparisons and keep its failures and largest difference."""

    def __init__(self, stage, *pins):
        self.stage, self.pins = stage, pins
        self.compared = self.failures = self.withheld = self.tie_checked = self.tied = self.tied_sound = 0
        self.inputs, self.saved, self.worst, self.rank = set(), [], None, (False, -1.0)

    def ties(self, tied, tied_with_sound):
        self.tie_checked += 1
        self.tied += tied
        self.tied_sound += tied_with_sound

    def add(self, generator, recipe, reference, estimate, rows, *, failed, private=False):
        """Record [channels, samples] inputs with one result pair per backend and channel."""
        hashes = {"reference": samples_sha256(reference), "estimate": samples_sha256(estimate)}
        self.compared += len(rows)
        self.failures += failed
        self.inputs.add(json.dumps(hashes))
        largest = max(map(difference, rows))
        if private or not math.isfinite(sum(map(difference, rows))):
            self.withheld += 1
            return
        record = {
            "schema": SCHEMA, "stage": self.stage, "failed": failed, "difference": largest,
            "generator": generator, "recipe": recipe, "samples_sha256": hashes, "results": rows,
            "versions": versions(*self.pins),
        }
        if failed and len(self.saved) < FAILURES:
            self._save(record)
        # A later equal difference wins, so shortening replaces the longer case.
        if (failed, largest) >= self.rank:
            self.worst, self.rank = record, (failed, largest)

    def _save(self, record):
        # We write at once, so a later crash or timeout cannot lose the record.
        self.saved.append(record)
        write(SAVED + json.dumps(record, allow_nan=False))

    def finish(self):
        """Save the largest difference, even when every comparison agreed."""
        if self.worst is not None and self.worst not in self.saved:
            self._save(self.worst)
        summary = {
            "stage": self.stage, "compared": self.compared, "distinct_inputs": len(self.inputs),
            "failed_inputs": self.failures, "withheld": self.withheld,
            "largest_difference": None if self.worst is None else self.rank[1],
            "checked_for_ties": self.tie_checked, "tied": self.tied, "tied_with_sound_in_both": self.tied_sound,
        }
        write(COUNTED + json.dumps(summary, allow_nan=False))
        return summary


def compared(text):
    """Return how many comparisons finished stages report in a cases file."""
    return sum(json.loads(line[len(COUNTED):])["compared"]
               for line in text.splitlines() if line.startswith(COUNTED))


@contextmanager
def published():
    """Print the records however the run ends, and fail a run that compared nothing."""
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "cases"
        path.touch(mode=0o600)
        os.environ[FILE] = str(path)
        try:
            yield path
        finally:
            del os.environ[FILE]
            text = path.read_text(encoding="utf-8")
            print(text, end="", flush=True)
        if not compared(text):
            raise SystemExit("No comparison with Google ran")
