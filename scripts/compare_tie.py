"""Replay the Python 3.13 job's installed wheel observations with VerifyZimtohrli."""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from .release import WHEEL, check_installed_ties


def compare(checker, log):
    manifest = json.loads(Path("dist/manifest.json").read_bytes())
    if manifest["commit"] != subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip():
        raise ValueError("manifest belongs to another commit")
    observations = check_installed_ties(log.read_text().splitlines(), manifest)
    wheel = next(item for item in manifest["artifacts"] if item["filename"] == WHEEL)
    if hashlib.sha256((Path("dist") / WHEEL).read_bytes()).hexdigest() != wheel["sha256"]:
        raise ValueError("wheel changed after installation")
    print("Wheel SHA-256", wheel["sha256"])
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
            if run == "changed":
                if not (result.returncode == 1 and report["verdict"] == "FAIL"
                        and report["only_tie_change"] is True and report["field"] == "path"
                        and report["index"] == 2):
                    raise ValueError("expected the independent checker to identify the wrong move")
            elif result.returncode != 0 or report["verdict"] != "PASS":
                raise ValueError(f"independent comparison failed on {run}")


if __name__ == "__main__":
    compare(sys.argv[1], Path(sys.argv[2]))
