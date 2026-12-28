"""Build and run the pinned CPU worker without printing failure inputs."""
from contextlib import contextmanager, suppress
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback

HARNESS = Path(__file__).resolve().parents[1] / "pyohrli_fuzz"
# Isolated mode leaves out the script directory.
sys.path[:0] = [str(HARNESS), str(Path(__file__).resolve().parent)]
import saved_cases

DRIVER = HARNESS / "fuzz_driver.py"
# The weekly run uses all, short and long. Together they fit in the 43 minutes that the workflow
# gives this script, so we can name a hang.
# A failing campaign probes each difference and may reach its limit, but we announce the first one at once.
LIMITS = {"all": 1380, "tied": 300, "short": 300, "long": 720}

# The stages that must report comparisons, in the order main() runs them.
STAGES = ("adversarial", "tied", "short", "long", "tied", "short", "long", "near_tie", "branches", "branches")


def stop(kind, where):
    """Exit 1 for a numerical difference and 2 for a missing measurement."""
    difference = kind == "numerical difference"
    print("FAIL" if difference else "NOT MEASURED", f"{kind} in {where}", file=sys.stderr, flush=True)
    raise SystemExit(1 if difference else 2)


def explain(log, returncode, difference=False, restarts=0, withheld=False):
    """Name a failure from fixed words only. The log itself stays private."""
    def raised(names):
        return re.search(rf"^[\s|+]*(?:[\w.]+\.)?(?:{names})\b", log, re.M)

    # A difference counts even if the campaign then hangs or crashes.
    if difference:
        return "numerical difference"
    if returncode is None:
        return "timeout"
    # A worker failed to start, rather than to restart. The driver names its first stage before it starts one.
    if not re.search(r"^STAGE ", log, re.M) or re.search(r"in __enter__\n\s+self\.start\(\)", log):
        return "setup failure"
    if raised("WorkerTimeoutError"):
        return "timeout"
    if restarts or raised("ProtocolError|WorkerEvalError|WorkerStderrLimitError|BrokenPipeError"):
        # The worker may also have rejected an input, so this need not be a crash.
        return "worker error"
    if returncode < 0:
        return "driver killed by a signal"
    if raised("AssertionError|StateLeakageError"):
        return "failed control or internal check"
    if withheld and (raised("SystemExit") or "Traceback" not in log):
        return "withheld input"
    # Our own checks of what a campaign reached end this way.
    return "incomplete coverage" if raised("SystemExit") else "driver error"


def since(saved, before):
    """Return the complete lines saved since a campaign began. It may be writing the last one."""
    text = saved.read_text()[before:]
    return text[:text.rfind("\n") + 1]


def counted(text, key):
    return {stage["stage"] for stage in saved_cases.counts(text) if stage[key]}


def differing(text, log=""):
    """Return the stages where a comparison failed, in order, even if we later refused its input."""
    found = {record["stage"] for record in saved_cases.read(text) if record and record["failed"]}
    found |= counted(text, "failed_inputs")
    found |= set(re.findall(r"^STAGE_DONE (\w+) .*\babove_thresh=[1-9]", log, re.M))
    return sorted(found, key=STAGES.index)


@contextmanager
def named(where, worker=None, *, public=False):
    """Name any failure of a step that runs in this process. Show its traceback only if it is public."""
    saved = Path(os.environ[saved_cases.FILE])
    before = len(saved.read_text())
    try:
        yield
    except (Exception, KeyboardInterrupt, SystemExit) as error:
        if isinstance(error, SystemExit) and not isinstance(error.code, str):
            raise  # We named this failure already.
        text = since(saved, before)
        if isinstance(error, SystemExit):
            print(error.code, file=sys.stderr)  # Only counts and fixed words.
        elif public:
            traceback.print_exc()
        kind = explain("STAGE running\n" + traceback.format_exc(), 1, bool(differing(text)),
                       getattr(worker, "unexpected_restart_count", 0), bool(counted(text, "withheld")))
        if isinstance(error, KeyboardInterrupt) and kind != "numerical difference":
            kind = "run stopped"
        stop(kind, where)


def watch(child, saved, before, mode):
    """Wait for the exit status, or None at the time limit, and announce the first difference at once."""
    announced, deadline = False, time.monotonic() + LIMITS[mode]
    while child.poll() is None:
        if not announced and differing(since(saved, before)):
            print("Difference found in", mode, "campaign, which continues", flush=True)
            announced = True
        if time.monotonic() > deadline:
            return None
        time.sleep(1)
    return child.returncode


def campaign(directory, binary, mode, seed, short, long, *, fresh=False):
    report, log = directory / f"{mode}.json", directory / f"{mode}.log"
    saved = Path(os.environ[saved_cases.FILE])
    before = len(saved.read_text())
    cmd = [
        sys.executable, "-I", str(DRIVER),
        "--worker-bin", str(binary), "--scorer-commit", os.environ["GITHUB_SHA"],
        "--mode", mode, "--seed", str(seed), "--short-examples", str(short),
        "--long-examples", str(long), "--path-check-stride", "1",
        # A fixed seed gives known inputs, so we excuse none of those.
        *["--excuse-near-tie"] * fresh,
        "--output-json", str(report),
    ]
    print("Checking", mode, "on CPU", flush=True)
    # Even an unexpected worker error must not publish a reproducer.
    returncode, stopped = None, False
    with log.open("w") as out, subprocess.Popen(cmd, stdout=out, stderr=out) as child:
        try:
            returncode = watch(child, saved, before, mode)
        except KeyboardInterrupt:
            stopped = True
        finally:
            if child.poll() is None:
                # The campaign writes its counts before it stops.
                child.terminate()
                with suppress(subprocess.TimeoutExpired):
                    child.wait(20)
                child.kill()
    # A stopped driver may leave no report or part of one.
    data = None
    with suppress(FileNotFoundError, ValueError):
        data = json.loads(report.read_text())
    if returncode != 0 or data is None:
        text, records = log.read_text(errors="replace"), since(saved, before)
        # The driver writes its report after its last stage, so then the last stage need not be at fault.
        finished = returncode is not None and data is not None
        restarts = data["worker_metrics"]["unexpected_restart_count"] if finished else 0
        different, withheld = differing(records, text), sorted(counted(records, "withheld"), key=STAGES.index)
        kind = explain(text, returncode, bool(different), restarts, bool(withheld))
        if stopped and not different:
            kind = "run stopped"
        running = re.findall(r"^STAGE ([a-z]+):", text, re.M)[-1:] or ["startup"]
        stage = (different or (withheld if finished else running) or ["unknown"])[0]
        stop(kind, f"{mode}, stage {stage}")
    for kind, expected in (("short", short), ("long", long)):
        if mode in ("all", kind):
            stage = data[kind]
            if stage["cases"] != expected or stage["paths_checked"] < expected:
                stop("incomplete coverage", f"{mode}, stage {kind}")
            print(kind, "examples", stage["cases"], "stereo", stage["stereo_cases"],
                  "paths", stage["paths_checked"], "matched", stage["paths_matched"],
                  "excused near ties", sum(row["near_ties"] for row in stage["by_backend"].values()),
                  "non-bit-exact", stage["non_bit_exact_count"])
    print("Total evaluated channels", data["total_channel_evals"], flush=True)


def branch_campaigns(binary, directory, seeds, count=200):
    import branches
    from fuzz_driver import DEFAULT_RLIMIT_AS_MB, PersistentPyohrliWorker, build_worker_command

    command = build_worker_command(binary, rlimit_as_mb=DEFAULT_RLIMIT_AS_MB)
    with named("branches, worker startup or shutdown"), PersistentPyohrliWorker(command) as worker:
        google = branches.native(worker, directory)
        with named("the near-tie check", worker):
            branches.check_near_tie(google)
        for name, seed in seeds.items():
            with named(f"branches, {name} seed", worker):
                # The fixed campaign has no near tie, so we excuse none there.
                branches.campaign(google, seed, count, near_ties=0 if name == "fixed" else branches.NEAR_TIES_ALLOWED)
                if worker.unexpected_restart_count:
                    raise SystemExit("The reference worker restarted unexpectedly")


# Each step that reads private inputs names its own failure, so the rest may show a traceback.
@named("the weekly comparison", public=True)
def main():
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
        campaign(directory, binary, "short", rotating, 32, 3, fresh=True)
        campaign(directory, binary, "long", rotating, 32, 3, fresh=True)
        branch_campaigns(binary, directory, {"fixed": 20261224, "rotating": rotating})
        # The control uses only public inputs.
        with named("the replay control", public=True):
            replay.control(binary)
        saved_cases.require_stages(STAGES)
        print("Completed CPU campaign replay seed", rotating)


if __name__ == "__main__":
    with saved_cases.published():
        main()
