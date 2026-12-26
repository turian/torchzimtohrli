"""Replay the Python 3.13 job's installed wheel observations with verifyzimtohrli."""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from .release import WHEEL, check_installed_ties

# The workflow checks out and builds the checker at this verifyzimtohrli commit.
VERIFIER_REVISION = "a72a6c6ee365ab431c2bb6b525c54851aca3db7b"


def check_verifier(checker):
    """Require the pinned checkout around ``target/debug/tie`` and record its compiler."""
    root = Path(checker).resolve().parents[2]
    # Without its own checkout, git finds an outer repository, whose revision cannot match.
    head = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if head != VERIFIER_REVISION:
        raise ValueError(f"checker is not built from the pinned verifier revision: {head}")
    print("Verifier revision", head)
    # Run inside the checkout, where rustup selects the toolchain that built the checker.
    rustc = subprocess.check_output(["rustc", "--version"], cwd=root, text=True).strip()
    print("Rust toolchain", rustc)


def check_manifest_digest(raw, lines):
    """Bind the manifest on disk to the one the installation job printed."""
    if f"{hashlib.sha256(raw).hexdigest()}  manifest.json" not in lines:
        raise ValueError("manifest differs from the one in the installation log")


def replay(checker, observations):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "observation.json"
        for run in ("original", "changed", "restored"):
            observation = observations[run, WHEEL]
            path.write_text(json.dumps(observation, allow_nan=False))
            result = subprocess.run(
                [checker, observation["module_sha256"], path], stdout=subprocess.PIPE,
            )
            report = json.loads(result.stdout)
            print(run, {key: value for key, value in report.items() if key != "features"})
            if (report.get("scope"), report.get("rows"), report.get("module_sha256")) != (
                "supplied-features", 2, observation["module_sha256"],
            ):
                raise ValueError(f"checker reported another scope or module on {run}")
            if run == "changed":
                if not (result.returncode == 1 and report["verdict"] == "FAIL"
                        and report["only_tie_change"] is True and report["field"] == "path"
                        and report["index"] == 2):
                    raise ValueError("expected the independent checker to identify the wrong move")
            elif result.returncode != 0 or report["verdict"] != "PASS":
                raise ValueError(f"independent comparison failed on {run}")


def compare(checker, log):
    check_verifier(checker)
    raw = Path("dist/manifest.json").read_bytes()
    lines = log.read_text().splitlines()
    check_manifest_digest(raw, lines)
    manifest = json.loads(raw)
    if manifest["commit"] != subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip():
        raise ValueError("manifest belongs to another commit")
    observations = check_installed_ties(lines, manifest)
    wheel = next(item for item in manifest["artifacts"] if item["filename"] == WHEEL)
    if hashlib.sha256((Path("dist") / WHEEL).read_bytes()).hexdigest() != wheel["sha256"]:
        raise ValueError("wheel changed after installation")
    print("Wheel SHA-256", wheel["sha256"])
    replay(checker, observations)


if __name__ == "__main__":
    compare(sys.argv[1], Path(sys.argv[2]))
