"""Steer short inputs into rare scoring branches and keep the worst Google difference.

Each case is a small JSON recipe. We save the first failing cases, or the worst
case after minimization, as `saved_cases.py` describes. `replay.py` scores them again.
"""
from collections import Counter
from contextlib import nullcontext
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from fuzz_driver import (DEFAULT_ABS_TOL, GOOGLE_ZIMTOHRLI_COMMIT, HIGHWAY_COMMIT,
                         _write_f32, exact_tie, float32_to_hex, hash_alignment_path)
import saved_cases
from torchzimtohrli import _api, _perceptual
from torchzimtohrli.functional import zimtohrli

HOP = 564
SHAPES = ("blocks", "silence", "onset", "gain", "clip")
LENGTHS = tuple(sorted({1, 2, 31, 32, 33} | {HOP * k + d for k in range(1, 15) for d in (-1, 0, 1)}))
# Exponents of two. Below 2^-126 the samples are subnormal, and 2^-149 is the smallest.
GAINS = (0, -1, -6, -12, -20, -60, -126, -149)
BRANCHES = ("exact tie", "exact tie with sound in both", "off-diagonal path", "reference peak larger", "estimate peak larger",
            "equal peaks", "silent input", "subnormal input", "single frame")
# Two costs so close that rounding before the alignment picks the path. We saw this about once
# in 3,000 cases, so we do not excuse a second one in a campaign of 200.
NEAR_TIE, NEAR_TIES_ALLOWED = "near tie", 1
# The clip that first failed the weekly job (https://github.com/turian/torchzimtohrli/issues/598).
NEAR_TIE_CLIP = {"shape": "onset", "samples": 5177, "gain": -6, "swap": False, "seed": 358714395}
# Spectrogram values run from 6 to about 64. In 77,000 cases ours differed from Google's by at most 7.8e-4.
WRONG_SPECTROGRAM, SPECTROGRAM_TOL = "wrong spectrogram", 1e-3


def recipe(seed, index):
    rng = np.random.default_rng([seed, index])
    return {
        "shape": SHAPES[index % len(SHAPES)],
        "samples": int(rng.choice(LENGTHS) if rng.random() < 0.7 else rng.integers(1, LENGTHS[-1])),
        "gain": int(rng.choice(GAINS)) if rng.random() < 0.5 else 0,
        "swap": bool(rng.integers(2)),
        "seed": int(rng.integers(2**31)),
    }


def make(case):
    """Return a (reference, estimate) pair. Shortening a recipe keeps the same prefix."""
    n, rng = case["samples"], np.random.default_rng(case["seed"])
    full = LENGTHS[-1]
    noise = rng.uniform(-1, 1, full)
    tone = np.sin(np.arange(full) * rng.uniform(0.004, 2.2))
    if case["shape"] == "blocks":
        # Reorder a few exactly repeated blocks, one of them silent.
        bank = np.stack((noise[:HOP], tone[:HOP], np.zeros(HOP)))
        order = rng.integers(3, size=(2, full // HOP + 1))
        if rng.random() < 0.5:
            order[1] = np.roll(order[0], 1)
        a, b = (bank[row].ravel()[:full] for row in order)
    elif case["shape"] == "silence":
        a, b = noise, np.full(full, rng.choice([0.0, -0.0]))
        if rng.random() < 0.3:
            a = np.zeros(full)
    elif case["shape"] == "onset":
        first = int(rng.integers(0, 5)) * HOP + int(rng.integers(-1, 2))
        second = first + int(rng.choice([-HOP, -1, 0, 1, HOP]))
        a, b = (np.where(np.arange(full) < start, 0, tone) for start in (first, second))
    elif case["shape"] == "gain":
        a, b = noise, noise * 2.0 ** int(rng.choice(GAINS)) * rng.choice([-1, 1])
    else:
        a = np.where(tone >= 0, 1.0, -1.0)
        b = np.where(np.arange(full) % 2, 1.0, -1.0) if rng.random() < 0.5 else np.ones(full)
    if case["swap"]:
        a, b = b, a
    return tuple((x[:n] * 2.0 ** case["gain"]).astype(np.float32) for x in (a, b))


def score(ref, est):
    """Score with the installed public call, then replay the same input for its path."""
    x, y = torch.from_numpy(ref), torch.from_numpy(est)
    with torch.no_grad():
        value = zimtohrli(y, x, backend="torch").item()
        _, stages = _api._score(x[None, None], y[None, None], diagnostics=True, backend="torch")
        if float32_to_hex(value) != float32_to_hex(stages.distances.item()):
            raise AssertionError("Public and diagnostic scores differ")
        tie = exact_tie(stages.scaled_reference, stages.scaled_estimate)
        maxima, _ = _perceptual._maxima(stages.reference, stages.estimate)
    length = int(stages.lengths)
    path = [tuple(pair) for pair in stages.paths[0, :length].tolist()]
    peak_a, peak_b = maxima[0].tolist()
    tiny = np.finfo(np.float32).tiny
    hit = {
        "exact tie": tie,
        "exact tie with sound in both": tie and bool(ref.any() and est.any()),
        "off-diagonal path": any(i != j for i, j in path),
        "reference peak larger": peak_a > peak_b,
        "estimate peak larger": peak_a < peak_b,
        "equal peaks": peak_a == peak_b,
        "silent input": not ref.any() or not est.any(),
        "subnormal input": any(0 < abs(z).max() < tiny for z in (ref, est)),
        "single frame": stages.scaled_reference.shape[1] == 1,
    }
    return value, length, hash_alignment_path(path), {name for name in BRANCHES if hit[name]}


GENERATOR = {"name": "branch", "sha256": saved_cases.source_sha256(make, repr((HOP, LENGTHS, GAINS)))}


def compare(google, case, cases=None, near_ties=NEAR_TIES_ALLOWED):
    """Return (absolute score difference, same path, branches reached).

    The branches also name a spectrogram that differs by more than rounding, or else a near
    tie that explains another path. We excuse at most `near_ties` of those in one stage.
    """
    ref, est = make(case)
    # A stand-in for Google's program has no worker to check.
    with nullcontext() if cases is None else cases.scoring(getattr(google, "worker", None), ref[None], est[None]):
        value, length, path, hit = score(ref, est)
        expected = google(ref, est)
        same_path = (length, path) == (expected.path_len, expected.path_sha256)
        # A stand-in may return no spectrograms.
        apart = getattr(expected, "spectrogram_difference", 0.0)
        scores = [value, expected.distance, apart]
        # Written so that a nonfinite difference also fails.
        if not apart <= SPECTROGRAM_TOL:
            hit = hit | {WRONG_SPECTROGRAM}
        elif not same_path and hasattr(google, "near_tie") and np.isfinite(scores).all():
            near, probed = google.near_tie(expected, value, length, path)
            scores.append(probed)
            if near and (cases is None or cases.excused < near_ties):
                hit = hit | {NEAR_TIE}
    difference, near = abs(value - expected.distance), NEAR_TIE in hit
    if cases is not None:
        cases.add(GENERATOR, case, ref[None], est[None], [{
            "backend": "cpu/torch", "channel": 0,
            "google": saved_cases.result(float32_to_hex(expected.distance), expected.path_len, expected.path_sha256),
            "torch": saved_cases.result(float32_to_hex(value), length, path),
        }], failed=WRONG_SPECTROGRAM in hit or not near and (not same_path or not difference <= DEFAULT_ABS_TOL),
            scores=scores, excused=near, ranked=not near,
            spectrogram_difference=getattr(expected, "spectrogram_difference", None))
    return difference, same_path, hit


def minimize(google, case, difference, cases, near_ties=NEAR_TIES_ALLOWED):
    """Shorten the case, then drop its gain, without reducing the difference."""
    for key, choices in (("samples", LENGTHS), ("gain", (0,))):
        for value in choices:
            if key == "samples" and value >= case["samples"]:
                break
            smaller = {**case, key: value}
            found, same_path, hit = compare(google, smaller, cases, near_ties)
            if NEAR_TIE in hit and not cases.withheld:
                continue
            # A nonfinite difference also fails.
            if cases.withheld or WRONG_SPECTROGRAM in hit or not same_path or not found <= DEFAULT_ABS_TOL:
                raise SystemExit(f"Branch campaign failed while shortening{largest_spectrogram(cases)}. "
                                 "Saved comparisons replay finite failures.")
            if found >= difference:
                case, difference = smaller, found
                break
    return case, difference


def largest_spectrogram(cases):
    found = cases.largest_spectrogram_difference
    return "" if found is None else f" (largest spectrogram difference {found:.3g})"


def start_cases(stage, google):
    return saved_cases.Cases(stage, os.environ.get("GITHUB_SHA", "local"), GOOGLE_ZIMTOHRLI_COMMIT, HIGHWAY_COMMIT,
                             getattr(google, "compiler", None))


def check_near_tie(google):
    """Check on one known clip that we excuse a near tie, whichever path this build of Google's program takes."""
    with start_cases("near_tie", google) as cases:
        _, same_path, hit = compare(google, NEAR_TIE_CLIP, cases)
        if same_path and not cases.failures and not cases.withheld:
            def another_path(ref, est):
                given = google(ref, est)
                given.path_sha256 = "0" * 64
                return given

            another_path.near_tie = google.near_tie
            _, _, hit = compare(another_path, NEAR_TIE_CLIP)
        if NEAR_TIE not in hit:
            raise SystemExit(f"The known near tie is not excused{largest_spectrogram(cases)}")
    print("Known near tie excused. Google's own path:", "ours" if same_path else "another", flush=True)


def campaign(google, seed, count, near_ties=NEAR_TIES_ALLOWED):
    worst, largest, reached, failed, exact = None, -1.0, Counter(), Counter(), 0
    with start_cases("branches", google) as cases:
        for index in range(count):
            case = recipe(seed, index)
            difference, same_path, hit = compare(google, case, cases, near_ties)
            reached.update(hit)
            cases.ties("exact tie" in hit, "exact tie with sound in both" in hit)
            if NEAR_TIE in hit:
                continue
            exact += difference == 0
            failed["path"] += not same_path
            failed["spectrogram"] += WRONG_SPECTROGRAM in hit
            # Written so that a nonfinite difference also fails.
            failed["score"] += not difference <= DEFAULT_ABS_TOL
            # The saved comparison is also the last of equal ones.
            if difference >= largest:
                worst, largest = case, difference
        if failed.total() or cases.withheld:
            raise SystemExit(f"Branch campaign failed ({failed['path']} paths, {failed['score']} scores, "
                             f"{failed['spectrogram']} spectrograms, "
                             f"{cases.withheld} withheld){largest_spectrogram(cases)}. "
                             "Saved comparisons replay finite failures. Investigate the rest privately.")
        missing = [name for name in BRANCHES if not reached[name]]
        if missing:
            raise SystemExit(f"Branch campaign never reached: {', '.join(missing)}")
        print("branch examples", count, "exact scores", exact, "reached", json.dumps(reached), flush=True)
        try:
            worst, largest = minimize(google, worst, largest, cases, near_ties)
        except BaseException:
            # Only a finite failure may name the longer case that we were shortening.
            if cases.withheld or not cases.failures:
                cases.worst = None
            raise
    # The saved comparison names the case.
    print("Worst branch case", json.dumps({"difference_in_2^-24": largest * 2**24}), flush=True)
    return worst, largest


def native(worker, directory):
    directory = Path(directory)

    def write(pair):
        files = directory / "branch_ref.f32", directory / "branch_est.f32"
        for file, values in zip(files, pair):
            _write_f32(file, values.ravel())
        return files

    def google(ref, est):
        """Return Google's result, our spectrograms and their largest difference from Google's."""
        files = write((ref, est))
        given = worker.analyze_f32_files(*files, len(ref))
        with torch.no_grad():
            _, stages = _api._score(*(torch.from_numpy(x)[None, None] for x in (ref, est)), diagnostics=True, backend="torch")
        ours = [side[0].numpy() for side in (stages.reference, stages.estimate)]
        theirs = [np.fromfile(f"{file}.spectrogram", dtype="<f4").reshape(-1, side.shape[1]) for file, side in zip(files, ours)]
        # np.max keeps a NaN from either side.
        apart = np.max([np.abs(a - b).max() if a.shape == b.shape else np.inf for a, b in zip(ours, theirs)])
        return SimpleNamespace(distance=given.distance, path_len=given.path_len, path_sha256=given.path_sha256,
                               spectrograms=ours, spectrogram_difference=float(apart))

    def near_tie(expected, value, length, path):
        """Return whether Google's alignment takes our path from our spectrograms, and its score.

        A mistake in our scaling, alignment or final score would prevent that. The caller checks
        the spectrograms.
        """
        given = worker.eval_spectra_files(*write(expected.spectrograms), *map(len, expected.spectrograms))
        same = (given.path_len, given.path_sha256) == (length, path) and abs(given.distance - value) <= DEFAULT_ABS_TOL
        return same, given.distance

    google.near_tie = near_tie
    google.compiler, google.worker = worker.ready_info.compiler_version, worker
    return google
