"""Build and run the pinned CPU worker without printing failure inputs."""
from contextlib import suppress
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory

HARNESS = Path(__file__).resolve().parents[1] / "pyohrli_fuzz"
# Isolated mode leaves out the script directory.
sys.path[:0] = [str(HARNESS), str(Path(__file__).resolve().parent)]
import modal_fuzz as build
import branches
import replay
import saved_cases
from fuzz_driver import DEFAULT_RLIMIT_AS_MB, PersistentPyohrliWorker, build_worker_command

# The stages that must report comparisons, in the order main() runs them.
STAGES = ("adversarial", "tied", "short", "long", "tied", "short", "long", "branches", "branches")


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
    with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as child:
        try:
            child.wait()
        except BaseException:
            # The campaign writes its counts before it stops.
            child.terminate()
            with suppress(subprocess.TimeoutExpired):
                child.wait(20)
            child.kill()
            raise
    if child.returncode:
        phase = "reported disagreement" if report.is_file() else "worker or setup failure"
        raise SystemExit(f"Reference campaign failed in {mode} ({phase}). Investigate privately.")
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
        # Never derive the worker seed from a public run identifier. Only a
        # completed pair of successful campaigns may publish its replay seed.
        rotating = secrets.randbits(63)
        campaign(directory, binary, "short", rotating, 32, 3)
        campaign(directory, binary, "long", rotating, 32, 3)
        command = build_worker_command(binary, rlimit_as_mb=DEFAULT_RLIMIT_AS_MB)
        with PersistentPyohrliWorker(command) as worker:
            google = branches.native(worker, directory)
            for seed in (20261224, rotating):
                branches.campaign(google, seed, 200)
            if worker.unexpected_restart_count:
                raise SystemExit("The reference worker restarted unexpectedly")
        replay.control(binary)
        saved_cases.require_stages(STAGES)
        print("Completed CPU campaign replay seed", rotating)


if __name__ == "__main__":
    with saved_cases.published():
        main()
