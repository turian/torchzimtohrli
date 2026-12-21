"""Build and run the pinned CPU worker without printing failure inputs."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HARNESS = Path(__file__).resolve().parents[1] / "pyohrli_fuzz"
sys.path.insert(0, str(HARNESS))
import modal_fuzz as build


def campaign(directory, binary, mode, seed, short, long):
    report = directory / f"{mode}.json"
    cmd = [
        sys.executable, "-I", str(HARNESS / "fuzz_driver.py"),
        "--worker-bin", str(binary), "--scorer-commit", os.environ["GITHUB_SHA"],
        "--mode", mode, "--seed", str(seed), "--short-examples", str(short),
        "--long-examples", str(long), "--path-check-stride", "1",
        "--output-json", str(report),
    ]
    print("Checking", mode, "on CPU", flush=True)
    # Even an unexpected worker error must not publish a reproducer.
    result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode:
        raise SystemExit(f"Reference campaign failed in {mode}. Reproduce privately.")
    data = json.loads(report.read_text())
    for kind, expected in (("short", short), ("long", long)):
        if mode in ("all", kind):
            stage = data[kind]
            if stage["cases"] != expected or stage["paths_checked"] < expected:
                raise SystemExit("Incomplete case or path coverage")
            print(kind, "examples", stage["cases"], "stereo", stage["stereo_cases"],
                  "paths", stage["paths_checked"], "matched", stage["paths_matched"],
                  "non-bit-exact", stage["non_bit_exact_count"])
    print("Total evaluated channels", data["total_channel_evals"], flush=True)


def main():
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for cmd in (build.build_cpp_stage_command(), build.build_worker_link_command(str(HARNESS / "worker.cc"))):
            subprocess.run(["bash", "-euo", "pipefail", "-c", cmd], check=True)
        binary = Path(build.WORKER_BIN)
        campaign(directory, binary, "all", 20261217, 32, 3)
        rotating = int(os.environ["GITHUB_RUN_ID"])
        campaign(directory, binary, "short", rotating, 32, 3)
        campaign(directory, binary, "long", rotating, 32, 3)


if __name__ == "__main__":
    main()
