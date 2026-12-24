"""Rebuild saved Google comparisons and score them again with the installed scorer.

replay.py FILE reads a job log or a cases file. We compare with the saved Google
results. Pass --worker BINARY to run Google again too. We exit 0 if every case now
agrees, 1 if one still differs and 2 if we could not measure one.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
# Isolated mode leaves out the script directory.
sys.path[:0] = [str(ROOT / "tools/pyohrli_fuzz"), str(ROOT / "tools/weekly")]
import saved_cases

LABELS = {0: "PASS", 1: "FAIL", 2: "NOT MEASURED"}


def rebuild(record):
    """Return the exact [channels, samples] pair, or raise if any sample differs."""
    import branches
    import fuzz_driver

    generators = {
        "waveform": (fuzz_driver.WAVEFORM_GENERATOR, lambda recipe: fuzz_driver._make_waveform_pair(**recipe)),
        "branch": (branches.GENERATOR, lambda recipe: [x[None] for x in branches.make(recipe)]),
    }
    current, make = generators[record["generator"]["name"]]
    reference, estimate = make(record["recipe"])
    hashes = {"reference": saved_cases.samples_sha256(reference), "estimate": saved_cases.samples_sha256(estimate)}
    if hashes != record["samples_sha256"]:
        cause = ("this Python environment" if current == record["generator"]
                 else f"the generator, which changed since {record['versions']['scorer_commit']}")
        raise ValueError(f"The rebuilt samples differ from the saved ones because of {cause}.")
    return reference, estimate


def replay(record, worker=None):
    """Return an exit status and what we found, using the harness's own verdict."""
    import torch

    import fuzz_driver

    reference, estimate = rebuild(record)
    saved = {(row["backend"], row["channel"]): row for row in record["results"]}
    cuda = any(backend.startswith("cuda") for backend, _ in saved)
    if cuda and not torch.cuda.is_available():
        return 2, "This case needs a CUDA device."
    now = record["versions"] | {"scorer_commit": "replay"}
    cases = saved_cases.Cases("replay", *(now[k] for k in ("scorer_commit", "google_zimtohrli", "highway", "google_compiler")))
    stats = fuzz_driver._new_stats(cases)
    with TemporaryDirectory() as tmp:
        fuzz_driver._evaluate_pair(
            worker or saved_cases.SavedGoogle(record), Path(tmp), reference, estimate, case_label="replay",
            family="replay", has_cuda=cuda, run_eager=any(backend != "cuda/cuda_fused" for backend, _ in saved),
            abs_tol=fuzz_driver.DEFAULT_ABS_TOL, stats=stats, recipe=record["recipe"],
        )
    if cases.worst is None:
        return 1, "The replay reached a nonfinite score. Investigate it privately."
    rows = {(row["backend"], row["channel"]): row for row in cases.worst["results"]}
    if any(rows[key]["google"] != row["google"] for key, row in saved.items()):
        return 2, "Google's program no longer returns the saved result."

    def same(old, new):
        return all(old[key] in (None, new[key]) for key in old)

    changed = [key for key, value in cases.worst["versions"].items()
               if key != "scorer_commit" and value != record["versions"][key]]
    unchanged = all(same(row["torch"], rows[key]["torch"]) for key, row in saved.items())
    path = all(row["google"]["path_sha256"] == rows[key]["torch"]["path_sha256"] for key, row in saved.items())
    detail = (f"difference {cases.worst['difference']:.3g} (saved {record['difference']:.3g}), "
              f"alignment path {'matches Google' if path else 'differs from Google'}, "
              f"scorer result {'identical to' if unchanged else 'changed from'} the saved one, "
              f"changed versions: {', '.join(changed) or 'none'}")
    return int(bool(cases.failures)), detail


def replay_all(records, worker=None):
    statuses = []
    for record in records:
        try:
            status, detail = replay(record, worker)
        except ValueError as error:
            status, detail = 2, str(error)
        print(LABELS[status], record["stage"], json.dumps(record["recipe"]), detail, flush=True)
        statuses.append(status)
    if not statuses:
        print("NOT MEASURED no saved comparison found")
        return 2
    return 1 if 1 in statuses else max(statuses)


def planted_defect(package):
    """Leave a tie with the diagonal step by an axial step instead."""
    source = package / "_alignment.py"
    text = source.read_text()
    for right, wrong in (("down_only = (down < diagonal)", "down_only = (down <= diagonal)"),
                         ("right_only = (right < diagonal)", "right_only = (right <= diagonal)")):
        if text.count(right) != 1:
            raise AssertionError("The planted defect no longer applies to the scorer")
        text = text.replace(right, wrong)
    source.write_text(text)


def control(worker, plant=planted_defect):
    """Plant a defect, find it, replay it in a new process, then replay it on the real scorer."""
    import torchzimtohrli

    with TemporaryDirectory() as tmp:
        package, cases = Path(tmp) / "torchzimtohrli", Path(tmp) / "cases"
        shutil.copytree(Path(torchzimtohrli.__file__).parent, package)
        plant(package)
        # -P keeps the script directory off the path but still reads PYTHONPATH.
        clean = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", saved_cases.FILE)}
        planted = clean | {"PYTHONPATH": tmp}

        def run(env, script, *arguments):
            command = [sys.executable, "-P", str(ROOT / "tools" / script), *map(str, arguments)]
            return subprocess.run(command, env=env, capture_output=True, text=True)

        found = run(planted | {saved_cases.FILE: str(cases)}, "pyohrli_fuzz/fuzz_driver.py",
                    "--worker-bin", worker, "--mode", "tied", "--tied-examples", 0)
        records = saved_cases.read(cases.read_text()) if cases.is_file() else []
        if found.returncode != 1 or not records or not records[0]["failed"]:
            # These inputs are public, so the last error line gives nothing away.
            cause = (found.stderr.strip().splitlines() or ["no error"])[-1]
            raise AssertionError(f"The comparison missed the planted defect (exit {found.returncode}, {cause})")
        broken, restored = (run(env, "weekly/replay.py", cases) for env in (planted, clean))
        if broken.returncode != 1 or "identical to the saved one" not in broken.stdout:
            raise AssertionError("The saved comparison did not replay the planted defect")
        if restored.returncode != 0:
            raise AssertionError("The saved comparison did not pass on the real scorer")
    print("Planted defect found, replayed in a new process and gone from the real scorer", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, help="job log or cases file, - for standard input")
    parser.add_argument("--worker", type=Path, help="also run this Google worker")
    args = parser.parse_args()
    from fuzz_driver import PersistentPyohrliWorker, build_worker_command
    import torch

    torch.set_num_threads(1)
    if args.file is None:
        parser.error("name a job log or cases file")
    try:
        records = saved_cases.read(sys.stdin.read() if str(args.file) == "-" else args.file.read_text())
    except (OSError, ValueError) as error:
        print("NOT MEASURED cannot read the saved comparisons:", error)
        return 2
    if not args.worker:
        return replay_all(records)
    with PersistentPyohrliWorker(build_worker_command(args.worker)) as worker:
        return replay_all(records, worker)


if __name__ == "__main__":
    raise SystemExit(main())
