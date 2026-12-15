"""Read the four hosted package receipts for a 0.9.0 main commit."""

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import zipfile

REPO = "turian/torchzimtohrli"
PYTHONS = {
    "CPU compatibility": "3.13.18",
    "CPU on Python 3.12.16": "3.12.16",
    "CPU on Python 3.14.10": "3.14.10",
    "CPU on Python 3.15.2": "3.15.2",
}
BUILD = "Build source archive, then wheel from that archive"
INSTALL = {
    "Check both clean installations without networking",
    "Check both clean installations and replay the alignment tie offline",
}
CPU_CONTROLS = {
    "Record the two public 31-sample CPU controls",
    "Record the two public 31-sample CPU controls and cosine sensitivity",
}
FILES = {"torchzimtohrli-0.9.0.tar.gz", "torchzimtohrli-0.9.0-py3-none-any.whl"}


def github(path):
    return subprocess.check_output(["gh", "api", f"repos/{REPO}/actions/{path}"])


def check_manifest(log, ref, python):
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
    artifacts = manifest["artifacts"]
    if len(artifacts) != 2 or {item["filename"] for item in artifacts} != FILES:
        raise ValueError("wheel and sdist required")
    for item in artifacts:
        counts = item["installed_tests"]
        if not all(type(counts.get(k)) is int and counts[k] > 0 for k in ("test_api", "test_metric", "test_wav")):
            raise ValueError(f"missing installed tests for {item['filename']}")
        if not re.fullmatch("[0-9a-f]{64}", item["sha256"]):
            raise ValueError(f"invalid SHA-256 for {item['filename']}")
    return {"manifest_sha256": digest, "archives": {i["filename"]: i["sha256"] for i in artifacts}}


def installation_log(job):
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
    for label in required:
        passed({label})
    passed(CPU_CONTROLS)
    install = passed(INSTALL)
    return f"{name}/{install['number']}_{install['name']}.txt"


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
    with zipfile.ZipFile(io.BytesIO(github(attempt + "/logs"))) as logs:
        for job in jobs["jobs"]:
            name = job["name"]
            entry = installation_log(job)
            receipts[name] = check_manifest(logs.read(entry), ref, PYTHONS[name])
    print(json.dumps({"ref": ref, "run": run["html_url"], "attempt": run["run_attempt"],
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
        print(f"BLOCKED GitHub run evidence unavailable: {exc}", file=sys.stderr)
        return 2
    except (KeyError, TypeError, ValueError, zipfile.BadZipFile) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
