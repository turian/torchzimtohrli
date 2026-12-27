"""Save Google comparisons as short records that rebuild their inputs exactly.

A record holds the recipe of a synthetic input, hashes of its samples, both
results and the versions used. It never holds samples or a campaign seed. A nonfinite
score may be security-relevant, so we withhold an input if any of its scores is
nonfinite or its comparison did not end normally. We only count it, and the run fails.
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
import signal
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace

SCHEMA = 1
FILE = "GOOGLE_CASES"
SAVED, COUNTED = "Saved comparison ", "Comparisons "
REFUSED = "Refused comparison hashes "  # Only in the cases file. We never print these lines.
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


def _pairs(reference, estimate):
    return set(zip(reference, estimate))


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
    """Return the records in a job log or cases file, ignoring other lines.

    An unreadable record becomes None, so the ones after it still replay.
    """
    lines = [line.partition(SAVED)[2] for line in publishable(text).splitlines() if SAVED in line]
    records = []
    for line in lines or ([text] if text.lstrip().startswith("{") else []):
        try:
            records.append(json.loads(line))
        except (ValueError, RecursionError):
            records.append(None)
    return records


def publishable(text):
    """Leave out every record that shares samples with a refused input, and the list of those inputs."""
    lines = text.splitlines(keepends=True)
    refused = {tuple(pair) for line in lines if line.startswith(REFUSED) for pair in json.loads(line[len(REFUSED):])}
    return "".join(line for line in lines if not line.startswith(REFUSED) and not (
        refused and line.startswith(SAVED)
        and refused & _pairs(**json.loads(line[len(SAVED):])["samples_sha256"])))


def write(line):
    if path := os.environ.get(FILE):
        with open(path, "a", encoding="utf-8") as out:
            out.write(line + "\n")


class Cases:
    """Count one stage's comparisons and keep its failures and largest difference.

    Use it as a context manager, so a stage reports its counts however it ends.
    """

    previous = frozenset()  # The hash pairs of the last input that this process compared, in any stage.

    def __init__(self, stage, *pins):
        self.stage, self.pins = stage, pins
        self.compared = self.failures = self.withheld = self.tie_checked = self.tied = self.tied_sound = 0
        self.excused = self.interrupted = 0
        self.inputs, self.saved, self.worst, self.rank = set(), [], None, (False, -1.0)
        self.refused = set()  # Hashes of the input pairs that we withhold.
        self.largest_spectrogram_difference = None  # Among the inputs that we may save.
        self.summary = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.finish()

    def ties(self, tied, tied_with_sound):
        self.tie_checked += 1
        self.tied += tied
        self.tied_sound += tied_with_sound

    @contextmanager
    def scoring(self, worker, reference, estimate):
        """Withhold this [channels, samples] input unless its comparison ends normally and the worker still runs."""
        restarts = getattr(worker, "unexpected_restart_count", None)
        try:
            yield
            if restarts is not None:
                worker.ping()
        except BaseException as error:
            stopped = isinstance(error, KeyboardInterrupt) and getattr(worker, "unexpected_restart_count", None) == restarts
            self._ended_abnormally(reference, estimate, stopped)
            raise
        if restarts is not None and worker.unexpected_restart_count != restarts:
            self._ended_abnormally(reference, estimate, False)
        else:
            Cases.previous = _pairs(samples_sha256(reference), samples_sha256(estimate))

    def _ended_abnormally(self, reference, estimate, stopped):
        """Refuse this input, the one before it and the stage's unsaved largest difference."""
        if stopped:
            self.interrupted += 1
            self._refuse(_pairs(samples_sha256(reference), samples_sha256(estimate)))
        else:
            self.withhold(reference, estimate)
        self._refuse(Cases.previous)
        self.worst, self.rank = None, (False, -1.0)

    def withhold(self, reference, estimate):
        """Count this input once and refuse every record that shares one of its channels."""
        pairs = _pairs(samples_sha256(reference), samples_sha256(estimate))
        self.withheld += not pairs <= self.refused
        self._refuse(pairs)

    def _refuse(self, pairs):
        if not pairs <= self.refused:
            self.refused |= pairs
            write(REFUSED + json.dumps(sorted(pairs)))
        if self.worst is not None and self._refuses(self.worst["samples_sha256"]):
            self.worst, self.rank = None, (False, -1.0)

    def _refuses(self, hashes):
        return not self.refused.isdisjoint(_pairs(**hashes))

    def add(self, generator, recipe, reference, estimate, rows, *, failed, scores=(), excused=0, ranked=True,
            spectrogram_difference=None):
        """Record [channels, samples] inputs with one result pair per backend and channel.

        `scores` holds every other score taken for this input, whichever call returned it.
        An input that is not `ranked` never counts as the stage's largest difference.
        """
        hashes = {"reference": samples_sha256(reference), "estimate": samples_sha256(estimate)}
        self.compared += len(rows)
        self.failures += failed
        self.excused += excused
        self.inputs.add(json.dumps(hashes))
        scores = [*scores, *(number(row[name]["score"]) for row in rows for name in ("google", "torch"))]
        if not all(map(math.isfinite, scores)):
            self.withhold(reference, estimate)
        if self._refuses(hashes):
            return
        largest = max(map(difference, rows))
        record = {
            "schema": SCHEMA, "stage": self.stage, "failed": failed, "difference": largest,
            "generator": generator, "recipe": recipe, "samples_sha256": hashes, "results": rows,
            "versions": versions(*self.pins),
        }
        if spectrogram_difference is not None:
            record["spectrogram_difference"] = spectrogram_difference
            self.largest_spectrogram_difference = max(spectrogram_difference, self.largest_spectrogram_difference or 0.0)
        # We know the clip of the near-tie check, and a replay would report the excused one as a failure.
        if (failed or excused and self.stage != "near_tie") and len(self.saved) < FAILURES:
            self._save(record)
        # A later equal difference wins, so shortening replaces the longer case.
        if ranked and (failed, largest) >= self.rank:
            self.worst, self.rank = record, (failed, largest)

    def _save(self, record):
        # We write at once, so a later crash of this process cannot lose the record.
        self.saved.append(record)
        write(SAVED + json.dumps(record, allow_nan=False))

    def finish(self):
        """Save the largest difference, even when every comparison agreed."""
        if self.summary is not None:
            return self.summary
        if self.worst is not None and self.worst not in self.saved:
            self._save(self.worst)
        self.summary = {
            "stage": self.stage, "compared": self.compared, "distinct_inputs": len(self.inputs),
            "failed_inputs": self.failures, "withheld": self.withheld, "interrupted": self.interrupted,
            "excused_tie_flips": self.excused,
            "largest_difference": None if self.worst is None else self.rank[1],
            "largest_spectrogram_difference": self.largest_spectrogram_difference,
            "checked_for_ties": self.tie_checked, "tied": self.tied, "tied_with_sound_in_both": self.tied_sound,
        }
        write(COUNTED + json.dumps(self.summary, allow_nan=False))
        return self.summary


def counts(text):
    """Return the counts that each stage reported in a cases file."""
    return [json.loads(line[len(COUNTED):]) for line in text.splitlines() if line.startswith(COUNTED)]


def require_stages(expected):
    """Fail unless exactly these stages compared something, in order, and withheld no input."""
    stages = counts(Path(os.environ[FILE]).read_text(encoding="utf-8"))
    if withheld := sum(stage["withheld"] for stage in stages):
        raise SystemExit(f"Withheld inputs: {withheld}. Investigate privately.")
    if interrupted := sum(stage["interrupted"] for stage in stages):
        raise SystemExit(f"Interrupted inputs: {interrupted}. The run did not finish.")
    ran = [stage["stage"] for stage in stages if stage["compared"]]
    if ran != list(expected):
        raise SystemExit(f"Expected comparisons in {', '.join(expected)} but got {', '.join(ran) or 'none'}")


@contextmanager
def stopped_cleanly():
    """Let `finally` blocks run when we are asked to terminate, so counts and records are reported."""
    def stop(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        # Hypothesis lets this through at once, unlike SystemExit.
        raise KeyboardInterrupt("terminated")

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


@contextmanager
def published():
    """Print the records however the run ends, except when it is killed, and fail one that compared nothing."""
    with stopped_cleanly(), TemporaryDirectory() as tmp:
        path = Path(tmp) / "cases"
        path.touch(mode=0o600)
        os.environ[FILE] = str(path)
        try:
            yield path
        finally:
            del os.environ[FILE]
            text = publishable(path.read_text(encoding="utf-8"))
            print(text, end="", flush=True)
        if not sum(stage["compared"] for stage in counts(text)):
            raise SystemExit("No comparison with Google ran")
