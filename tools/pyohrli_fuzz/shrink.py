"""Search for, and shorten, inputs on which the scorer and pinned Google C++ differ.

We only observe. Comparisons go to a private file, one JSON object per line, in the order
they ran, so the first differing input and its shortened form both stay in it. The verdict
belongs to verifyzimtohrli's `differential-fuzz check`. Our own threshold decides only what
Hypothesis shortens. We exit 0 when the search completed, whatever it found.

A near tie that `fuzz_driver.NearTies` proves does not end the search, for at most three
distinct inputs of each kind. We keep it in memory and write it with its proof only in the
last line, so a search that stops early loses it. The verifier judges each proof again.

Inputs may be security-relevant, so we print counts only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fuzz_driver as driver
from fuzz_driver import FRAME_HOP, float32_to_hex, hash_alignment_path
import saved_cases

SCHEMA = 1
BANDS = 128
LAYOUTS = ("interleaved", "every_other_sample", "every_other_channel", "repeated_channel")
SURFACES = ("short", "boundary", "unequal", "channels", "views", "spectra")
# Among 200 inputs of one kind we met at most two unrelated near ties. verifyzimtohrli has its own limit.
NEAR_TIES_ALLOWED = 3


class Difference(AssertionError):
    """The scorers differ, so Hypothesis should shorten this input."""


def package_sha256():
    """Identify the scorer under test by its Python files."""
    import torchzimtohrli

    package, digest = Path(torchzimtohrli.__file__).parent, hashlib.sha256()
    for path in sorted(package.rglob("*.py"), key=lambda p: p.relative_to(package).as_posix()):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def waveforms(recipe):
    """Return [channels, samples] reference and estimate, which may differ in length."""
    lengths = recipe["samples"], recipe.get("estimate_samples", recipe["samples"])
    lanes = [
        driver._make_waveform_pair(
            family=recipe["family"], samples=max(lengths), channels=1, seed=recipe["seed"] + 7919 * lane,
            amp=recipe["amp"], freq_hz=recipe["freq_hz"], shift=recipe["shift"], noise_level=recipe["noise"],
        )
        for lane in range(recipe.get("channels", 1))
    ]
    return tuple(
        np.concatenate([lane[side] for lane in lanes])[:, :length] for side, length in enumerate(lengths)
    )


def spectra(recipe):
    """Return two [steps, 128] spectrograms built from a few shared frames.

    Repeated frames tie alignment costs exactly. Moving single values by one unit in the
    last place then turns some of those ties into near ties.
    """
    rng = np.random.default_rng(recipe["seed"])
    bank = rng.integers(0, 8, size=(recipe["frames"], BANDS)).astype(np.float32) * np.float32(recipe["scale"])
    pair = [bank[rng.integers(recipe["frames"], size=steps)] for steps in recipe["steps"]]
    for _ in range(recipe["nudges"]):
        side = pair[rng.integers(2)]
        at = rng.integers(side.shape[0]), rng.integers(BANDS)
        side[at] = np.nextafter(side[at], np.float32(rng.choice([0, 1000])), dtype=np.float32)
    return pair


def view(signal, layout, device):
    """Return a view that is not contiguous but holds `signal`, beside samples that differ from it."""
    x = torch.from_numpy(signal.copy()).to(device)
    other = torch.where(x > 0, -0.5, 0.5)
    if layout == "interleaved":
        return x.T.contiguous().T
    if layout == "every_other_sample":
        return torch.stack((other, x), -1).flatten(-2)[:, 1::2]
    if layout == "every_other_channel":
        return torch.stack((x, other), 1).flatten(0, 1)[::2]
    return x[:1].expand(x.shape)


def observed(score, path):
    """Describe one score by its exact word and one path by its length and hash."""
    pairs = [(int(i), int(j)) for i, j in path]
    return {"score": float32_to_hex(score), "path_length": len(pairs), "path_sha256": hash_alignment_path(pairs)}


def public(reference, estimate, backend):
    """Call the public scorer on [channels, samples], then once more for its paths."""
    from torchzimtohrli.functional import zimtohrli, zimtohrli_details

    scores = zimtohrli(estimate, reference, backend=backend).tolist()
    details, alignment = zimtohrli_details(
        reference=reference, degraded=estimate, backend=backend, return_alignment=True
    )
    return [
        observed(score, alignment.paths[lane, 0, : int(alignment.lengths[lane, 0])].tolist())
        | {"details_score": float32_to_hex(details.distance[lane].item())}
        for lane, score in enumerate(scores)
    ]


def frames(signal, backend):
    """Run the scorer's own front end on one clip. The public call takes only equal lengths."""
    from torchzimtohrli import _cuda_fused, _filterbank, _perceptual, _resonator

    pair = signal[None].expand(2, -1).contiguous()  # The fused kernels take pairs of clips.
    if backend == "cuda_fused":
        energy = _cuda_fused.frontend(pair)[1]
    else:
        energy = _filterbank.frame_energy(_resonator.drive(pair))
    return _perceptual.perceptual(energy, signal.numel())[:1]


def stages(reference, estimate, backend):
    """Scale, align and compare two [1, steps, 128] spectrograms with the scorer's own stages."""
    from torchzimtohrli import _alignment, _nsim, _perceptual

    a, b = _perceptual.scale_pair(reference, estimate)
    paths, lengths = _alignment.align(a, b, fused=backend == "cuda_fused")
    score = 1 - _nsim.nsim(a, b, paths, lengths)
    return [observed(score.item(), paths[0, : int(lengths[0])].tolist())]


def margins(reference, estimate):
    """Report an exact tie on the path, and the closest other choice relative to its cost.

    We keep them apart, because an exact tie often sits on the same path as a near tie.
    """
    from torchzimtohrli import _alignment, _perceptual

    trace = _alignment.alignment_trace(*_perceptual.scale_pair(reference, estimate))
    steps = int(trace.lengths[0]) - 1
    best, second = trace.successors[0, :steps].sort(-1).values[:, :2].unbind(-1)
    real = second < _alignment._BORDER
    near = ((second - best) / best)[real & (second > best) & (best > 0)]
    return {"exact_tie": bool((real & (second == best)).any()),
            "smallest_margin": near.min().item() if len(near) else None}


class Observer:
    def __init__(self, worker, directory, backends, out):
        self.worker, self.directory, self.backends, self.out = worker, directory, backends, out
        self.cases = 0
        self.near_ties = []  # The records that near ties explain entirely, for the last line.
        self.excuses = {surface: driver.NearTies(worker, directory, NEAR_TIES_ALLOWED) for surface in SURFACES}

    def write(self, line):
        self.out.write(json.dumps(line, allow_nan=False) + "\n")
        self.out.flush()

    def finish(self):
        self.write({"complete": True, "cases": self.cases, "near_ties": self.near_ties,
                    "worker_restarts": self.worker.unexpected_restart_count})

    def google(self, reference, estimate, *, spectrogram=False):
        paths = [self.directory / name for name in ("reference.f32", "estimate.f32")]
        for path, values in zip(paths, (reference, estimate)):
            driver._write_f32(path, values.ravel())
        call = self.worker.eval_spectra_files if spectrogram else self.worker.eval_f32_files
        count = len(estimate)
        result = call(*paths, len(reference), count) if spectrogram else call(
            *paths, len(reference), est_samples=count, verify_distance=True
        )
        return {"score": result.dist_f32_hex, "path_length": result.path_len, "path_sha256": result.path_sha256}

    @torch.no_grad()
    def compare(self, surface, recipe, threshold=driver.DEFAULT_ABS_TOL):
        """Score one input everywhere, save what we saw or set it aside, and return it."""
        record = {"surface": surface, "recipe": recipe}
        pair = spectra(recipe) if surface == "spectra" else waveforms(recipe)
        if recipe.get("layout") == "repeated_channel":
            pair = [np.repeat(x[:1], len(x), 0) for x in pair]
        record["shapes"] = [list(x.shape) for x in pair]
        record["samples_sha256"] = [driver._array_sha256(x) for x in pair]
        try:
            record["google"] = (
                [self.google(*pair, spectrogram=True)] if surface == "spectra"
                else [self.google(a, b) for a, b in zip(*pair)]
            )
            record["torch"] = {}
            for key in self.backends:
                device, backend = key.split("/")
                if surface == "views":
                    x, y = (view(signal, recipe["layout"], device) for signal in pair)
                    record["contiguous"] = x.is_contiguous() or y.is_contiguous()
                else:
                    x, y = (torch.from_numpy(signal.copy()).to(device) for signal in pair)
                if surface == "spectra":
                    record["torch"][key] = stages(x[None], y[None], backend)
                elif surface == "unequal":
                    record["torch"][key] = stages(frames(x[0], backend), frames(y[0], backend), backend)
                    record.setdefault("public_refusal", {})[key] = self.refusal(x, y, backend)
                else:
                    record["torch"][key] = public(x, y, backend)
            if surface == "spectra":
                record |= margins(*(torch.from_numpy(x.copy())[None] for x in pair))
            elif proofs := self.prove(surface, pair, record):
                record["near_ties"] = proofs
                # An input may come back with fewer channels, so the verifier counts inputs by their channels.
                record["channels_sha256"] = [driver._pair_sha256(*channel) for channel in zip(*pair)]
        except Exception as error:
            # The type alone: a message could quote the input.
            record["error"] = type(error).__name__
        # A looser threshold must not hide a difference from the verdict.
        if "near_ties" in record and not differs(record, min(threshold, driver.DEFAULT_ABS_TOL)) and calls_agree(record):
            self.near_ties.append(record)
            return record
        self.cases += 1
        self.write(record)
        return record

    def prove(self, surface, pair, record):
        """Return a proof for each channel whose other path is a near tie.

        Supplied spectrograms never reach this, because both programs then start from the same values.
        """
        proofs, pair = [], [np.ascontiguousarray(side) for side in pair]
        for key, rows in record["torch"].items():
            device, backend = key.split("/")

            def spectrograms(*clips):
                return [frames(torch.from_numpy(x.copy()).to(device), backend)[0].cpu().numpy() for x in clips]

            for channel, (row, google) in enumerate(zip(rows, record["google"], strict=True)):
                if same_path(row, google):
                    continue
                theirs, ours = (driver.EvalSnapshot(saved_cases.number(x["score"]), x["path_length"], x["path_sha256"])
                                for x in (google, row))
                near, measured = self.excuses[surface].excuse(*pair, channel, theirs, ours, spectrograms)
                if near:
                    proofs.append({"backend": key, "channel": channel} | measured)
        return proofs

    @staticmethod
    def refusal(reference, estimate, backend):
        from torchzimtohrli.functional import zimtohrli

        try:
            zimtohrli(estimate, reference, backend=backend)
        except (RuntimeError, ValueError) as error:
            return type(error).__name__
        return None


def same_path(row, google):
    return all(row[key] == google[key] for key in ("path_length", "path_sha256"))


def calls_agree(record):
    """Return whether both public calls gave the same score on every channel."""
    return all(row.get("details_score", row["score"]) == row["score"] for rows in record["torch"].values() for row in rows)


def differs(record, threshold):
    """Return whether anything but a proven near tie differs."""
    if "error" in record or not all(record.get("public_refusal", {"": True}).values()):
        return True
    near = {(proof["backend"], proof["channel"]) for proof in record.get("near_ties", ())}
    for key, rows in record["torch"].items():
        for channel, (row, google) in enumerate(zip(rows, record["google"], strict=True)):
            distance = abs(saved_cases.number(row["score"]) - saved_cases.number(google["score"]))
            if (key, channel) not in near and not (distance <= threshold and same_path(row, google)):
                return True
    return False


def strategies():
    from hypothesis import strategies as st

    sound = {
        "family": st.sampled_from(driver.ALL_FAMILIES),
        "seed": st.integers(0, 2**31 - 1),
        "amp": st.floats(0.05, 1.0),
        "freq_hz": st.floats(30.0, 16000.0),
        "shift": st.integers(0, 4096),
        "noise": st.floats(0.0, 0.5),
    }
    # Hypothesis shortens towards one frame.
    near_frame = st.builds(lambda k, d: FRAME_HOP * k + d, st.integers(1, 20), st.sampled_from((0, -1, 1)))
    length = st.one_of(st.integers(1, 6000), near_frame)
    wide = {"samples": length, "channels": st.integers(2, 8)}
    return {
        "short": st.fixed_dictionaries(sound | {"samples": st.integers(1, FRAME_HOP - 1)}),
        "boundary": st.fixed_dictionaries(sound | {"samples": near_frame}),
        "unequal": st.fixed_dictionaries(sound | {"samples": length, "estimate_samples": length}).filter(
            lambda recipe: recipe["samples"] != recipe["estimate_samples"]
        ),
        "channels": st.fixed_dictionaries(sound | wide),
        "views": st.fixed_dictionaries(
            sound | wide | {"samples": st.integers(2, 6000), "layout": st.sampled_from(LAYOUTS)}
        ),
        "spectra": st.fixed_dictionaries({
            "seed": st.integers(0, 2**31 - 1),
            # The fused CUDA walk takes only equal lengths.
            "steps": st.one_of(
                st.integers(1, 40).map(lambda n: [n, n]), st.lists(st.integers(1, 40), min_size=2, max_size=2)
            ),
            "frames": st.integers(1, 4),
            "scale": st.sampled_from((1.0, 10.0, 0.1)),
            "nudges": st.integers(0, 6),
        }),
    }


def search(observer, surface, strategy, *, examples, seed, threshold):
    """Look for a difference and shorten the first one. Return whether we found one."""
    import hypothesis
    from hypothesis import HealthCheck, Verbosity, given, settings

    @hypothesis.seed(seed)
    @settings(
        max_examples=examples, database=None, deadline=None, verbosity=Verbosity.quiet, print_blob=False,
        report_multiple_bugs=False, suppress_health_check=list(HealthCheck),
    )
    @given(recipe=strategy)
    def compare(recipe):
        if differs(observer.compare(surface, recipe, threshold), threshold):
            raise Difference

    try:
        compare()
    except Difference:
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-bin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="private file for the observations")
    parser.add_argument("--scorer-commit", default="local")
    parser.add_argument("--surfaces", nargs="+", choices=SURFACES, default=SURFACES)
    parser.add_argument("--examples", type=int, default=200, help="generated inputs for each surface")
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--threshold", type=float, default=driver.DEFAULT_ABS_TOL)
    args = parser.parse_args()
    torch.set_num_threads(1)

    backends = ["cpu/torch"]
    if torch.cuda.is_available():
        backends.append("cuda/cuda_fused")
    descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    command = driver.build_worker_command(args.worker_bin, rlimit_as_mb=driver.DEFAULT_RLIMIT_AS_MB)
    with (
        TemporaryDirectory() as tmp, os.fdopen(descriptor, "w", encoding="utf-8") as out,
        driver.PersistentPyohrliWorker(command) as worker,
    ):
        observer = Observer(worker, Path(tmp), backends, out)
        import hypothesis

        observer.write({
            "schema": SCHEMA, "scorer_commit": args.scorer_commit, "scorer_sha256": package_sha256(),
            "google_commit": driver.GOOGLE_ZIMTOHRLI_COMMIT, "highway_commit": driver.HIGHWAY_COMMIT,
            "google_compiler": worker.ready_info.compiler_version, "torch": torch.__version__,
            "numpy": np.__version__, "hypothesis": hypothesis.__version__, "backends": backends,
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "surfaces": list(args.surfaces), "examples": args.examples, "seed": args.seed,
        })
        every = strategies()
        for surface in args.surfaces:
            before, near = observer.cases, len(observer.near_ties)
            found = search(observer, surface, every[surface], examples=args.examples, seed=args.seed,
                           threshold=args.threshold)
            print(f"{args.output.stem}: observed {surface}, {observer.cases - before} inputs, "
                  f"{'found a difference' if found else 'no difference'}, "
                  f"{len(observer.near_ties) - near} proven near ties", flush=True)
        observer.finish()


if __name__ == "__main__":
    main()
