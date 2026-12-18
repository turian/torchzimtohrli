"""Read the four hosted package receipts for a release main commit."""

import argparse
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import check_dist as dist

REPO = "turian/torchzimtohrli"
PYTHONS = {
    "CPU compatibility": "3.13.18",
    "CPU on Python 3.12.16": "3.12.16",
    "CPU on Python 3.14.10": "3.14.10",
    "CPU on Python 3.15.2": "3.15.2",
}
BUILD = "Build source archive, then wheel from that archive"
TORCH_215 = "Exercise the installed wheel on Torch 2.15 CPU"
# The only main revision with the Torch 2.15 step before it logged INSTALLED_WHEEL.
TORCH_215_STEP_ONLY = "2e3c6877d30f416f13edb465ca9b5ca0592b4a1c"
TIE_INSTALL = "Check both clean installations and replay the alignment tie offline"
INSTALL = {
    "Check both clean installations without networking",
    TIE_INSTALL,
}
CPU_CONTROLS = {
    "Record the two public 31-sample CPU controls",
    "Record the two public 31-sample CPU controls and cosine sensitivity",
}
VERSION = dist.VERSION
WHEEL = dist.ARCHIVES[1]
FILES = set(dist.ARCHIVES)


def github(path):
    return subprocess.check_output(["gh", "api", f"repos/{REPO}/actions/{path}"])


def check_installed_ties(lines, manifest):
    """Bind the installed observations to the job's own archive pair."""
    build = manifest["build"]
    artifacts = {item["filename"]: item for item in manifest["artifacts"]}
    expected = {("original", name) for name in FILES}
    if build["python"] == PYTHONS["CPU compatibility"]:
        expected.update({("changed", WHEEL), ("restored", WHEEL)})
    seen = {}
    for line in lines:
        if not line.startswith("INSTALLED_TIE "):
            continue
        row = json.loads(line.removeprefix("INSTALLED_TIE "))
        key = row["run"], row["archive_name"]
        if key not in expected or key in seen:
            raise ValueError(f"unexpected or duplicate installed replay: {key}")
        item = artifacts[row["archive_name"]]
        obs = row["observation"]
        if (row["commit"], obs["schema"], obs["python"], obs["torch"], obs["module"],
            obs["version"], obs["device"]) != (
            manifest["commit"], "installed-tie-v1", build["python"], build["packages"]["torch"],
            "torchzimtohrli/_alignment.py", VERSION, "cpu",
        ):
            raise ValueError(f"installed replay identity differs: {key}")
        # Only the deliberately changed wheel should have two different digests.
        changed = row["run"] == "changed"
        for actual, original in (
            (row["archive_sha256"], item["sha256"]),
            (obs["module_sha256"], item["module_sha256"]["_alignment.py"]),
        ):
            if not re.fullmatch("[0-9a-f]{64}", actual) or (actual != original) != changed:
                raise ValueError(f"installed replay digest mismatch: {key}")
        seen[key] = obs
    if seen.keys() != expected:
        raise ValueError(f"missing installed replay: {sorted(expected - seen.keys())}")
    if ("restored", WHEEL) in seen and seen["restored", WHEEL] != seen["original", WHEEL]:
        raise ValueError("restored wheel observation differs")
    return seen


def source_blob(ref, path):
    return subprocess.check_output(
        ["git", "--no-lazy-fetch", "cat-file", "blob", f"{ref}:{path}"],
        cwd=Path(__file__).resolve().parents[1],
    )


def requires_installed_gradient(ref):
    # The install step kept its name when the wheel probe was added.
    return b"INSTALLED_GRADIENT" in source_blob(ref, "tools/check_dist.py")


def check_installed_gradient(lines, manifest, required):
    rows = [json.loads(line.removeprefix("INSTALLED_GRADIENT "))
            for line in lines if line.startswith("INSTALLED_GRADIENT ")]
    build = manifest["build"]
    if not required or build["python"] != PYTHONS["CPU compatibility"]:
        if rows:
            raise ValueError("unexpected INSTALLED_GRADIENT receipt")
        return None
    if len(rows) != 1:
        raise ValueError("expected exactly one INSTALLED_GRADIENT receipt")
    row = rows[0]
    wheel = next(item for item in manifest["artifacts"] if item["filename"] == WHEEL)
    expected = {
        "commit": manifest["commit"], "wheel_sha256": wheel["sha256"],
        "python": build["python"], "torch": build["packages"]["torch"],
        "protocol": "directional-f32-v3", "case": "signs-96", "device": "cpu",
        "direction_sha256": "af9e0bca34fb027d42931072f757d030c5adb4db8548e2c66cd2b946b95aa3ff",
        "verdict": "PASS", "directional_verdict": "AGREEMENT",
    }
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"INSTALLED_GRADIENT {key} differs")
    # Only the finest step and the decrease survive in the installed log.
    fine = row["finest"]
    h, eps = 2**-11, 2**-23
    slope, projection, budget = fine["slope"], fine["projection"], fine["budget"]
    if not (fine["h"] == h and all(type(x) is float and math.isfinite(x)
                                   for x in (slope, projection, budget))
            and budget == 2 * eps / h + 0.005 * abs(slope)
            and abs(slope) > 4 * budget and abs(projection - slope) <= budget):
        raise ValueError("INSTALLED_GRADIENT finest step contradicts AGREEMENT")
    decrease = row["decrease"]
    if type(decrease) is not float or not math.isfinite(decrease) or decrease <= 8 * eps:
        raise ValueError("INSTALLED_GRADIENT decrease contradicts PASS")
    return row


def check_manifest(log, ref, python, *, expected_lock_sha256, tie_replay=False, gradient_replay=False):
    # The distribution checker prints a detached digest followed by indented JSON.
    lines = [line.partition(" ")[2] for line in log.decode().splitlines()]
    markers = [i for i, line in enumerate(lines) if re.fullmatch(r"[0-9a-f]{64}  manifest\.json", line)]
    if len(markers) != 1:
        raise ValueError("expected one detached distribution manifest")
    index = markers[0]
    source = "\n".join(lines[index + 1:])
    manifest, end = json.JSONDecoder().raw_decode(source)
    digest = hashlib.sha256((source[:end] + "\n").encode()).hexdigest()
    if digest != lines[index][:64]:
        raise ValueError("distribution manifest digest differs")
    if (manifest["schema"], manifest["commit"], manifest["build"]["python"]) != (
        "torchzimtohrli-distributions-v1", ref, python
    ):
        raise ValueError("manifest schema, commit or interpreter differs")
    if manifest.get("uv_lock_sha256") != expected_lock_sha256:
        raise ValueError(f"Python {python}: manifest uv_lock_sha256 missing or differs from {ref}:uv.lock")
    artifacts = manifest["artifacts"]
    if len(artifacts) != 2 or {item["filename"] for item in artifacts} != FILES:
        raise ValueError("wheel and sdist required")
    for item in artifacts:
        counts = item["installed_tests"]
        if not all(type(counts.get(k)) is int and counts[k] > 0 for k in ("test_api", "test_metric", "test_wav")):
            raise ValueError(f"missing installed tests for {item['filename']}")
        if not re.fullmatch("[0-9a-f]{64}", item["sha256"]):
            raise ValueError(f"invalid SHA-256 for {item['filename']}")
    if tie_replay:
        check_installed_ties(lines, manifest)
    return {"manifest_sha256": digest, "archives": {i["filename"]: i["sha256"] for i in artifacts},
            "installed_tests": {i["filename"]: i["installed_tests"] for i in artifacts},
            "installed_tie_checked": tie_replay,
            "installed_gradient": check_installed_gradient(lines, manifest, gradient_replay)}


def check_compatibility(log, ref, receipt):
    lines = (line.partition(" ")[2] for line in log.decode().splitlines())
    rows = [json.loads(line.removeprefix("INSTALLED_WHEEL "))
            for line in lines if line.startswith("INSTALLED_WHEEL ")]
    if len(rows) != 1:
        raise ValueError("expected exactly one INSTALLED_WHEEL receipt")
    row = rows[0]
    expected = {
        "commit": ref, "python": PYTHONS["CPU compatibility"], "torch": "2.15.0+cpu",
        "manifest_sha256": receipt["manifest_sha256"], "wheel_sha256": receipt["archives"][WHEEL],
        "installed_tests": receipt["installed_tests"][WHEEL],
    }
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"INSTALLED_WHEEL {key} differs")
    return row


def installation_log(job, *, torch_215=False):
    """Require one successful step per check, including historical step names."""
    name = job["name"]
    if job["conclusion"] != "success":
        raise ValueError(f"{name}: completed installation job required")

    def passed(choices):
        matches = [step for step in job["steps"] if step["name"] in choices]
        if len(matches) != 1:
            raise ValueError(f"{name}: expected exactly one step from {sorted(choices)}")
        step = matches[0]
        if step["conclusion"] != "success":
            raise ValueError(f"{name}: {step['name']} did not pass")
        return step

    required = ["Stage pinned Python and dependencies", "Test the source tree", BUILD]
    if name == "CPU compatibility":
        required += ["Record the short and full directional checks",
                     "Check the software citation and update policy",
                     "Record CPU recurrence drift on the pinned diagnostic inputs"]
        if torch_215:
            required.append(TORCH_215)
    for label in required:
        passed({label})
    passed(CPU_CONTROLS)
    install = passed(INSTALL)
    return f"{name}/{install['number']}_{install['name']}.txt"


def step_log(logs, entry):
    if entry in logs.namelist():
        return logs.read(entry)
    # GitHub also serves archives with just a combined log per job.
    job = re.escape(entry.partition("/")[0])
    paths = [p for p in logs.namelist() if re.fullmatch(rf"\d+_{job}\.txt", p)]
    if len(paths) != 1:
        raise ValueError(f"expected one job log for {entry}")
    start = b'work="$RUNNER_TEMP/torch-compat"' if entry.endswith(f"_{TORCH_215}.txt") else b'python_path="'
    groups = logs.read(paths[0]).split(b" ##[group]Run ")[1:]
    matches = [group for group in groups if group.startswith(start)]
    if len(matches) != 1:
        raise ValueError(f"expected one command for {entry}")
    return matches[0]


def check_run(run, ref):
    if (run["head_sha"], run["head_branch"], run["event"], run["path"],
        run["repository"]["full_name"], run["head_repository"]["full_name"]) != (
        ref, "main", "push", ".github/workflows/ci.yml", REPO, REPO
    ):
        raise ValueError("expected the product CI push on main at the requested commit")
    if run["status"] != "completed":
        print("PENDING", run["html_url"])
        return 3
    if run["conclusion"] != "success":
        raise ValueError(f"{run['html_url']} concluded {run['conclusion']}")
    attempt = f"runs/{run['id']}/attempts/{run['run_attempt']}"
    jobs = json.loads(github(attempt + "/jobs"))
    if jobs["total_count"] != len(PYTHONS) or sorted(j["name"] for j in jobs["jobs"]) != sorted(PYTHONS):
        raise ValueError("incomplete or unexpected Python job matrix")
    receipts = {}
    lock_sha256 = hashlib.sha256(source_blob(ref, "uv.lock")).hexdigest()
    gradient_replay = requires_installed_gradient(ref)
    # Older workflows predate the 2.15 step. In the newer matrix GitHub lists
    # it on every interpreter, with a skip expected outside the primary job.
    torch_215 = any(step["name"] == TORCH_215 for job in jobs["jobs"] for step in job["steps"])
    with zipfile.ZipFile(io.BytesIO(github(attempt + "/logs"))) as logs:
        for job in jobs["jobs"]:
            name = job["name"]
            entry = installation_log(job, torch_215=torch_215)
            receipts[name] = check_manifest(
                step_log(logs, entry), ref, PYTHONS[name], tie_replay=entry.endswith(f"_{TIE_INSTALL}.txt"),
                expected_lock_sha256=lock_sha256, gradient_replay=gradient_replay,
            )
            if name == "CPU compatibility" and torch_215 and ref != TORCH_215_STEP_ONLY:
                step, = (s for s in job["steps"] if s["name"] == TORCH_215)
                log = step_log(logs, f"{name}/{step['number']}_{TORCH_215}.txt")
                receipts[name]["torch_215"] = check_compatibility(log, ref, receipts[name])
    print(json.dumps({"ref": ref, "run": run["html_url"], "attempt": run["run_attempt"],
                      "uv_lock_sha256": lock_sha256, "torch_215_step_checked": torch_215,
                      "package_checks": receipts}, indent=2))
    print("PASS hosted package rehearsal. Candidate retention, independent qualification and publication require separate evidence.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, help="full lowercase commit SHA")
    parser.add_argument("--run", type=int, help="specific CI run ID (default: latest main push at the SHA)")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.ref) or (args.run is not None and args.run < 1):
        parser.error("supply a full lowercase commit SHA and a positive run ID")
    try:
        run_id = args.run
        if run_id is None:
            runs = json.loads(github(f"workflows/ci.yml/runs?branch=main&event=push&head_sha={args.ref}&per_page=1"))
            if not runs["workflow_runs"]:
                print("BLOCKED no hosted main CI run at this SHA")
                return 2
            run_id = runs["workflow_runs"][0]["id"]
        return check_run(json.loads(github(f"runs/{run_id}")), args.ref)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"BLOCKED package rehearsal evidence unavailable: {exc}", file=sys.stderr)
        return 2
    except (KeyError, TypeError, ValueError, zipfile.BadZipFile) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
