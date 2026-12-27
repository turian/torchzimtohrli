# /// script
# requires-python = "==3.12.*"
# dependencies = ["modal==1.7.0"]
# ///
"""Run the FSD50K gradient study on Modal for one commit.

    uv run --script fsd50k_modal.py --commit SHA --check             planted checks and a rehearsal on synthetic audio
    uv run --script fsd50k_modal.py --commit SHA --timing            seconds per run and the estimated cost of the study
    uv run --script fsd50k_modal.py --commit SHA --run --protocol URL [--max-cost USD]

--run needs a link to the published protocol and a commit on public GitHub. It is the only
mode that fetches FSD50K. Finished shards stay on a Modal volume, so a repeated command
resumes. We start no new group of shards that would take the estimated spend of this command
past --max-cost. Every worker also has a time limit.

After --run, `modal volume get real-audio-fsd50k study-SHA` fetches the rows and both credit files.
"""

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "tools"))
PACKAGES = ("torch2fmodel==0.9.8", "numpy==2.5.5", "scipy==1.18.1", "imageio-ffmpeg==0.8.2", "uv-build==0.13.13")
VOLUME = "real-audio-fsd50k"
WORKERS, CORES, GIB = 8, 2, 16
# Modal's list prices per second on 2026-12-27: an L4, a core and a GiB.
CPU_SECOND = (CORES * 0.0473 + GIB * 0.008) / 3600
L4_SECOND = 0.74 / 3600 + CPU_SECOND
# A shard holds one arm at one rate for this many (clip, damage) pairs.
SHARD = 120


def remote(task, *args):
    """Run one step inside a worker. Shards write their rows to the volume before they return."""
    import json
    import os
    import subprocess
    import sys
    import time
    from pathlib import Path

    begin = time.monotonic()
    os.environ["PYTHONPATH"] = "/repo/experiments/real-audio"
    sys.path.insert(0, os.environ["PYTHONPATH"])
    here, data = Path("/repo/experiments/real-audio"), Path("/data")

    def python(*command):
        subprocess.run([sys.executable, "-W", "ignore", *command], cwd=here, check=True)

    def rows(folder, kind):
        return [json.loads(line) for path in sorted((folder / kind).glob("*.jsonl")) for line in path.read_text().splitlines()]

    # A warm worker does not see what others have written since it started.
    volume.reload()
    if task == "command":
        python(*args)
        result = None
    elif task == "stage":
        import fsd50k
        import fsd50k_study

        folder, small = data / args[0], args[1]
        if not (folder / "clips" / "index.json").exists():
            if small:
                fsd50k.stage(folder / "clips", fsd50k.fake, tuning=4, held_out=10)
            else:
                fsd50k.stage(folder / "clips")
            volume.commit()
        index = json.loads((folder / "clips" / "index.json").read_text())
        pairs = {"tuning": fsd50k_study.items(index, True), "held out": fsd50k_study.items(index, False)}
        result = {"clips": len(index), "pairs": pairs, "arms": fsd50k_study.TUNED, "rates": fsd50k_study.RATES}
    elif task == "shard":
        import fsd50k_study

        name, kind, arm, rate, part, pairs, steps = args
        path = data / name / kind / f"{arm} {rate:g} {part}.jsonl"
        if not path.exists():
            done = fsd50k_study.shard(data / name / "clips", kind, arm, rate, pairs, steps)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".part").write_text("".join(json.dumps(r) + "\n" for r in done))
            path.with_suffix(".part").rename(path)
            volume.commit()
        result = None
    elif task == "rates":
        import fsd50k_study

        chosen, more, stuck = fsd50k_study.next_rates(rows(data / args[0], "tuning"))
        result = chosen, more, stuck, fsd50k_study.held_out_arms(chosen)
    elif task == "report":
        import fsd50k_study

        held_out = rows(data / args[0], "held out")
        fsd50k_study.require_apart(rows(data / args[0], "tuning"), held_out)
        result = fsd50k_study.report(held_out, *args[1:])
    elif task == "timing":
        import fsd50k_study
        import torch

        print(torch.cuda.get_device_name(0), torch.__version__, flush=True)
        result = fsd50k_study.timing(data / args[0] / "clips", args[1]["tuning"])
    return result, time.monotonic() - begin


class Budget:
    """Add up what finished work cost, and refuse to start more once it reaches the limit."""

    def __init__(self, limit):
        self.limit, self.spent = limit, 0.0

    def add(self, seconds, price):
        self.spent += seconds * price

    def check(self, upcoming=0.0):
        if self.spent + upcoming >= self.limit:
            raise SystemExit(f"stopped at an estimated ${self.spent:.2f}, because ${upcoming:.2f} more would reach ${self.limit:.2f}")


def study(name, plan, cpu, gpu, budget, steps):
    """Tune, extend the range where a choice is at its edge, run the held-out clips once and report."""

    def sweep(kind, runs):
        pairs = plan["pairs"][kind]
        work = [(name, kind, arm, rate, k // SHARD, pairs[k : k + SHARD], steps) for arm, rate in runs for k in range(0, len(pairs), SHARD)]
        begin, slowest = time.monotonic(), 0.0
        for wave in range(0, len(work), 4 * WORKERS):
            some = work[wave : wave + 4 * WORKERS]
            budget.check(len(some) * slowest * L4_SECOND)
            for _, seconds in gpu.starmap([("shard", *w) for w in some], order_outputs=False):
                budget.add(seconds, L4_SECOND)
                slowest = max(slowest, seconds)
            done = wave + len(some)
            minutes = (time.monotonic() - begin) / 60
            print(f"{kind}: {done}/{len(work)} shards, {minutes:.1f} min, about {minutes * (len(work) - done) / done:.1f} min left, "
                  f"${budget.spent:.2f} so far", flush=True)

    sweep("tuning", [(arm, rate) for arm in plan["arms"] for rate in plan["rates"]])
    while True:
        (chosen, more, stuck, held_out), seconds = cpu.remote("rates", name)
        budget.add(seconds, CPU_SECOND)
        print("rates", json.dumps({"chosen": chosen, "try next": more, "still at the edge": stuck}), flush=True)
        if not more:
            break
        sweep("tuning", more.items())
    sweep("held out", held_out)
    verdicts, seconds = cpu.remote("report", name, chosen, stuck)
    budget.add(seconds, CPU_SECOND)
    return verdicts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--commit", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("--check", "--timing", "--run"):
        mode.add_argument(flag, action="store_true")
    parser.add_argument("--protocol", help="link to the published protocol")
    parser.add_argument("--max-cost", type=float, default=15.0)
    args = parser.parse_args()
    if not 0 < args.max_cost <= 25:
        parser.error("--max-cost must be above 0 and at most 25 dollars")
    if args.run and not re.fullmatch(r"https://github\.com/turian/torchzimtohrli/issues/\d+#issuecomment-\d+", args.protocol or ""):
        parser.error("--run needs --protocol, a link to the issue comment that holds the protocol")

    import modal
    from modal_cuda import IMAGE, require_public_commit, stage

    if args.run:
        require_public_commit(args.commit)
    name = f"{'study' if args.run else 'timing' if args.timing else 'rehearsal'}-{args.commit[:12]}"
    budget = Budget(args.max_cost)
    with tempfile.TemporaryDirectory() as tmp:
        archive = stage(args.commit, Path(tmp))
        image = (modal.Image.from_registry(IMAGE).env({"PIP_BREAK_SYSTEM_PACKAGES": "1"})
                 .apt_install("zip")
                 .pip_install(*PACKAGES)
                 .add_local_file(archive, "/source.tar.gz", copy=True)
                 .run_commands("mkdir /repo && tar xzf /source.tar.gz -C /repo && cd /repo && "
                               "python -m pip install -q --no-deps --no-build-isolation --no-index -e ."))
        app = modal.App("torchzimtohrli-real-audio-fsd50k")
        volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
        remote.__globals__["volume"] = volume
        common = {"image": image, "volumes": {"/data": volume}, "cpu": (CORES, CORES), "memory": (GIB * 1024, GIB * 1024),
                  "serialized": True, "max_containers": WORKERS}
        cpu = app.function(**common, name="cpu", timeout=5400)(remote)
        gpu = app.function(**common, name="l4", timeout=1800, gpu="L4", retries=1)(remote)
        with modal.enable_output(), app.run():
            print(f"commit={args.commit} modal={modal.__version__} image={IMAGE} app={app.app_id} protocol={args.protocol}", flush=True)
            checks = [cpu.spawn("command", "fsd50k.py", "check"), cpu.spawn("command", "fsd50k_study.py", "check"),
                      cpu.spawn("command", "fsd50k_study.py", "controls", "cpu"), gpu.spawn("command", "fsd50k_study.py", "controls", "cuda")]
            for call, price in zip(checks, (*[CPU_SECOND] * 3, L4_SECOND), strict=True):
                budget.add(call.get()[1], price)
            plan, seconds = cpu.remote("stage", name, not args.run)
            budget.add(seconds, CPU_SECOND)
            print(f"staged {plan['clips']} clips in {seconds / 60:.1f} min", flush=True)
            if args.timing:
                seconds, spent = gpu.remote("timing", name, plan["pairs"])
                budget.add(spent, L4_SECOND)
                print("seconds per run", json.dumps(seconds), flush=True)
            else:
                if args.check:
                    plan["rates"] = plan["rates"][3:6]
                study(name, plan, cpu, gpu, budget, 50 if args.run else 3)
            print(f"estimated spend ${budget.spent:.2f}, excluding idle and start-up time", flush=True)


if __name__ == "__main__":
    main()
