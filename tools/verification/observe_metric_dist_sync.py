"""Observe two ranks whose Zimtohrli calls differ, without verdicts.

Each rank is its own process in a gloo group. Rank 1 first offers a batch holding
a NaN, and carries on after the error.
"""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torchmetrics

from torchzimtohrli import Zimtohrli


def _pair(recipe, level):
    time = torch.arange(recipe["samples"], dtype=torch.float64) / 48000
    reference = 0.5 * torch.sin(2 * torch.pi * 1000 * time)
    degraded = reference + level * torch.sin(2 * torch.pi * 3100 * time)
    return degraded[None].float(), reference[None].float()


def _outcome(call):
    try:
        return {"value": call().item(), "error": None, "message": None}
    except Exception as exc:
        return {"value": None, "error": type(exc).__name__, "message": str(exc)}


def observe_rank(recipe, rank, store):
    first, second = (_pair(recipe, level) for level in recipe["levels"][rank])
    # Both ranks are on this host, and its name need not resolve to an address they can reach.
    if sys.platform.startswith("linux"):
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        "gloo", init_method=Path(store).as_uri(), rank=rank, world_size=2,
        timeout=datetime.timedelta(seconds=60),
    )
    # Both ranks make the same calls.
    metric = Zimtohrli(dist_sync_on_step=True)
    matched = [_outcome(lambda: metric(*first)), _outcome(metric.compute)]

    metric = Zimtohrli(dist_sync_on_step=True)
    rejected = None
    if rank == 1:
        degraded, reference = first
        bad = degraded.clone()
        bad[..., 0] = float("nan")
        rejected = _outcome(lambda: metric(bad, reference))["error"]
    steps = [_outcome(lambda: metric(*first)), _outcome(lambda: metric(*second))]
    seen = {"matched": matched, "rejected": rejected, "steps": steps, "compute": _outcome(metric.compute)}

    # Rank 1 rejects its second batch and goes straight to compute(), while rank 0
    # offers its second batch to forward(). Each then stops.
    metric = Zimtohrli(dist_sync_on_step=True)
    before = _outcome(lambda: metric(*first))
    if rank == 0:
        after = _outcome(lambda: metric(*second))
    else:
        degraded, reference = first
        bad = degraded.clone()
        bad[..., 0] = float("nan")
        _outcome(lambda: metric(bad, reference))
        after = _outcome(metric.compute)
    seen["last"] = [before, after]
    dist.destroy_process_group()
    return seen


def observe(raw):
    recipe = json.loads(raw)
    if recipe["schema"] != "metric-dist-sync-recipe-v1":
        raise ValueError("unsupported metric-dist-sync schema")

    scorer = Zimtohrli()
    # Each pair scored by itself, in the order of recipe["levels"].
    scores = [[scorer(*_pair(recipe, level)).item() for level in levels] for levels in recipe["levels"]]

    with tempfile.TemporaryDirectory() as directory:
        store = str(Path(directory) / "store")
        command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--store", store, "--rank"]
        workers = [
            subprocess.Popen(command + [str(rank)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            for rank in range(2)
        ]
        try:
            for worker in workers:
                worker.stdin.write(raw)
                worker.stdin.close()
            ranks = [json.loads(worker.stdout.read()) for worker in workers]
            if any(worker.wait(timeout=60) for worker in workers):
                raise RuntimeError("a rank failed")
        finally:
            for worker in workers:
                worker.kill()
    return {"scores": scores, "ranks": ranks}


def observe_recipe(raw):
    return {
        "schema": "metric-dist-sync-observation-v1",
        "recipe_sha256": hashlib.sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchmetrics": torchmetrics.__version__,
        "torchzimtohrli_version": importlib.metadata.version("torchzimtohrli"),
        "observed": observe(raw),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--store", default=None)
    args = parser.parse_args()

    torch.set_num_threads(1)
    raw = sys.stdin.buffer.read()
    # A rank is our own child, started by the checked process in the same environment.
    if args.rank is not None:
        print(json.dumps(observe_rank(json.loads(raw), args.rank, args.store), allow_nan=False))
        return

    # verify_wheel.py checks the installation around this process.
    print(json.dumps(observe_recipe(raw), allow_nan=False))


if __name__ == "__main__":
    main()
