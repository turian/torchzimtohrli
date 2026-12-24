"""Build and run the pinned CPU worker without printing failure inputs."""
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory

HARNESS = Path(__file__).resolve().parents[1] / "pyohrli_fuzz"
# Isolated mode leaves out the script directory.
sys.path[:0] = [str(HARNESS), str(Path(__file__).resolve().parent)]
import saved_cases

DRIVER = HARNESS / "fuzz_driver.py"
# These fit in the workflow step's limit, so a hang still publishes its saved comparisons.
# A failing campaign probes each difference, which takes far longer than a pass.
LIMITS = {"all": 1800, "short": 600, "long": 1500}

# The stages that must report comparisons, in the order main() runs them.
STAGES = ("adversarial", "tied", "short", "long", "tied", "short", "long", "branches", "branches")


def stop(kind, where):
    """Exit 1 for a numerical difference and 2 for a missing measurement."""
    difference = kind == "numerical difference"
    print("FAIL" if difference else "NOT MEASURED", f"{kind} in {where}", file=sys.stderr, flush=True)
    raise SystemExit(1 if difference else 2)


def explain(log, returncode, saved="", restarts=0):
    """Name a failure from fixed words only. The log itself stays private."""
    def raised(names):
        return re.search(rf"^[\s|+]*(?:[\w.]+\.)?(?:{names})\b", log, re.M)

    # A saved failure counts even if the driver then hangs or crashes.
    if (re.search(r"^STAGE_DONE .*\babove_thresh=[1-9]", log, re.M)
            or any(record and record["failed"] for record in saved_cases.read(saved))):
        return "numerical difference"
    if returncode is None or raised("WorkerTimeoutError"):
        return "timeout"
    if not re.search(r"^STAGE ", log, re.M) or "in parse_ready_line" in log:
        return "setup failure"
    if restarts or raised("ProtocolError|WorkerEvalError|WorkerStderrLimitError|BrokenPipeError"):
        return "worker crash"
    if returncode < 0:
        return "driver killed by a signal"
    if raised("AssertionError|StateLeakageError"):
        return "failed control or internal check"
    return "driver error"


def campaign(directory, binary, mode, seed, short, long):
    report, log = directory / f"{mode}.json", directory / f"{mode}.log"
    saved = Path(os.environ[saved_cases.FILE])
    before = len(saved.read_text())
    cmd = [
        sys.executable, "-I", str(DRIVER),
        "--worker-bin", str(binary), "--scorer-commit", os.environ["GITHUB_SHA"],
        "--mode", mode, "--seed", str(seed), "--short-examples", str(short),
        "--long-examples", str(long), "--path-check-stride", "1",
        "--output-json", str(report),
    ]
    print("Checking", mode, "on CPU", flush=True)
    # Even an unexpected worker error must not publish a reproducer.
    with log.open("w") as out:
        try:
            returncode = subprocess.run(cmd, stdout=out, stderr=out, timeout=LIMITS[mode]).returncode
        except subprocess.TimeoutExpired:
            returncode = None
    if returncode != 0:
        text, restarts = log.read_text(errors="replace"), 0
        if returncode is not None and report.is_file():
            restarts = json.loads(report.read_text())["worker_metrics"]["unexpected_restart_count"]
        stages = re.findall(r"^STAGE ([a-z]+):", text, re.M)
        stop(explain(text, returncode, saved.read_text()[before:], restarts),
             f"{mode}, stage {stages[-1] if stages else 'startup'}")
    data = json.loads(report.read_text())
    for kind, expected in (("short", short), ("long", long)):
        if mode in ("all", kind):
            stage = data[kind]
            if stage["cases"] != expected or stage["paths_checked"] < expected:
                stop("incomplete coverage", f"{mode}, stage {kind}")
            print(kind, "examples", stage["cases"], "stereo", stage["stereo_cases"],
                  "paths", stage["paths_checked"], "matched", stage["paths_matched"],
                  "non-bit-exact", stage["non_bit_exact_count"])
    print("Total evaluated channels", data["total_channel_evals"], flush=True)


def main():
    import branches
    from fuzz_driver import DEFAULT_RLIMIT_AS_MB, PersistentPyohrliWorker, build_worker_command
    import modal_fuzz as build
    import replay

    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for cmd in (build.build_cpp_stage_command(), build.build_worker_link_command(str(HARNESS / "worker.cc"))):
            if subprocess.run(["bash", "-euo", "pipefail", "-c", cmd]).returncode:
                stop("setup failure", "the Google worker build")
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
