"""Build and run the pinned CPU worker without printing failure inputs."""
from contextlib import suppress
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

HARNESS = Path(__file__).resolve().parents[1] / "pyohrli_fuzz"
# Isolated mode leaves out the script directory.
sys.path[:0] = [str(HARNESS), str(Path(__file__).resolve().parent)]
import saved_cases

DRIVER = HARNESS / "fuzz_driver.py"
# The weekly run uses all, short and long. Together they fit in the 43 minutes that the workflow
# gives this script, so we can name a hang.
# A failing campaign probes each difference and may reach its limit, but we announce the first one at once.
LIMITS = {"all": 1500, "tied": 300, "short": 300, "long": 600}

# The stages that must report comparisons, in the order main() runs them.
STAGES = ("adversarial", "tied", "short", "long", "tied", "short", "long", "branches", "branches")


def stop(kind, where):
    """Exit 1 for a numerical difference and 2 for a missing measurement."""
    difference = kind == "numerical difference"
    print("FAIL" if difference else "NOT MEASURED", f"{kind} in {where}", file=sys.stderr, flush=True)
    raise SystemExit(1 if difference else 2)


def explain(log, returncode, difference=False, restarts=0):
    """Name a failure from fixed words only. The log itself stays private."""
    def raised(names):
        return re.search(rf"^[\s|+]*(?:[\w.]+\.)?(?:{names})\b", log, re.M)

    # A difference counts even if the driver then hangs or crashes.
    if difference or re.search(r"^STAGE_DONE .*\babove_thresh=[1-9]", log, re.M):
        return "numerical difference"
    if returncode is None or raised("WorkerTimeoutError"):
        return "timeout"
    if not re.search(r"^STAGE ", log, re.M) or "in parse_ready_line" in log:
        return "setup failure"
    if restarts or raised("ProtocolError|WorkerEvalError|WorkerStderrLimitError|BrokenPipeError"):
        # The worker may also have rejected an input, so this need not be a crash.
        return "worker error"
    if returncode < 0:
        return "driver killed by a signal"
    if raised("AssertionError|StateLeakageError"):
        return "failed control or internal check"
    return "driver error"


def differed(saved, before):
    """Say whether a comparison failed since the campaign began, even if we later refused its input."""
    text = saved.read_text()[before:]
    text = text[:text.rfind("\n") + 1]  # The campaign may be writing the last line.
    return (any(record and record["failed"] for record in saved_cases.read(text))
            or any(stage["failed_inputs"] for stage in saved_cases.counts(text)))


def watch(child, saved, before, mode):
    """Wait for the exit status, or None at the time limit, and announce the first difference at once."""
    announced, deadline = False, time.monotonic() + LIMITS[mode]
    while child.poll() is None:
        if not announced and differed(saved, before):
            print("Difference found in", mode, "campaign, which continues", flush=True)
            announced = True
        if time.monotonic() > deadline:
            return None
        time.sleep(1)
    return child.returncode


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
    with log.open("w") as out, subprocess.Popen(cmd, stdout=out, stderr=out) as child:
        try:
            returncode = watch(child, saved, before, mode)
        except BaseException:
            print("NOT MEASURED run stopped in", mode, file=sys.stderr, flush=True)
            raise
        finally:
            if child.poll() is None:
                # The campaign writes its counts before it stops.
                child.terminate()
                with suppress(subprocess.TimeoutExpired):
                    child.wait(20)
                child.kill()
    if returncode != 0:
        text, restarts = log.read_text(errors="replace"), 0
        if returncode is not None and report.is_file():
            restarts = json.loads(report.read_text())["worker_metrics"]["unexpected_restart_count"]
        stages = re.findall(r"^STAGE ([a-z]+):", text, re.M)
        stop(explain(text, returncode, differed(saved, before), restarts),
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
