"""Distributed evaluation recipe using Zimtohrli across uneven rank workloads.

Run under ``torchrun`` (e.g. ``torchrun --standalone --nproc_per_node=2
examples/distributed_eval.py``) or directly as a standalone two-rank local CPU
demo (``python examples/distributed_eval.py``). Requires the optional
``metrics`` extra: ``python -m pip install 'torchzimtohrli[metrics]'``.
"""

from __future__ import annotations

import datetime
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch
import torch.distributed as dist
import torchzimtohrli as tz

FS = 48_000


def make_dataset(samples: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Return 5 aligned float32 stereo pairs [5, 2, T] with varying degradations."""
    t = torch.arange(samples, dtype=torch.float32) / FS
    left = 0.35 * torch.sin(2.0 * torch.pi * 440.0 * t)
    right = 0.30 * torch.sin(2.0 * torch.pi * 660.0 * t)
    clean = torch.stack((left, right))

    scales = (1.0, 0.85, 0.65, 0.45, 0.25)
    preds = torch.stack([clean * s for s in scales])
    target = clean.unsqueeze(0).expand_as(preds).clone()
    return preds, target


def run_rank(rank: int, world_size: int, *, store_path: str | None = None) -> float:
    """Evaluate an uneven local shard and synchronize float64 totals across ranks."""
    if importlib.util.find_spec("torchmetrics") is None:
        raise ModuleNotFoundError(
            "examples/distributed_eval.py requires torchzimtohrli[metrics]: "
            "python -m pip install 'torchzimtohrli[metrics]'"
        )
    torch.set_num_threads(1)
    if store_path is not None:
        device = torch.device("cpu")
        store = dist.FileStore(store_path, world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=30),
        )
    else:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if backend == "nccl":
            device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")
        dist.init_process_group(backend=backend)

    try:
        preds, target = make_dataset()
        # Deliberately uneven split across ranks (rank 0 gets 2 pairs, rank 1 gets 3).
        if world_size == 2:
            shards = (slice(0, 2), slice(2, 5))
            local_preds = preds[shards[rank]].to(device)
            local_target = target[shards[rank]].to(device)
        else:
            local_preds = preds[rank::world_size].to(device)
            local_target = target[rank::world_size].to(device)

        metric = tz.Zimtohrli(fs=FS, channel_dim=-2).to(device)
        if local_preds.numel():
            metric.update(local_preds, local_target)

        # Synchronizes float64 sum_distance and int64 total across all ranks.
        global_mean = metric.compute().item()
        metric.reset()
        if rank == 0:
            print(
                f"Distributed stereo Zimtohrli mean ({world_size} ranks): {global_mean:.6f}"
            )
        return global_mean
    finally:
        if torch.__version__ < "2.8":
            time.sleep(1)  # Older PyTorch can hang when it closes a gloo group right after use.
        dist.destroy_process_group()


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        run_rank(int(sys.argv[2]), 2, store_path=sys.argv[3])
        return
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        run_rank(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]))
        return
    if importlib.util.find_spec("torchmetrics") is None:
        raise SystemExit(
            "Install the optional metrics extra first: python -m pip install 'torchzimtohrli[metrics]'"
        )
    if sys.platform == "win32" or not (dist.is_available() and dist.is_gloo_available()):
        raise SystemExit("Local standalone demo requires POSIX torch.distributed gloo support")

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    if "GLOO_SOCKET_IFNAME" not in env:
        env["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"

    script = str(Path(__file__).resolve())
    cmd = [sys.executable, *(["-I"] if sys.flags.isolated else [])]
    with tempfile.TemporaryDirectory() as work:
        store_path = os.path.join(work, "dist_eval_store")
        procs: list[subprocess.Popen[bytes]] = []
        try:
            for rank in range(2):
                procs.append(
                    subprocess.Popen([*cmd, script, "--worker", str(rank), store_path], env=env)
                )
            codes = [proc.wait(timeout=60) for proc in procs]
            if any(code != 0 for code in codes):
                raise SystemExit(f"Distributed worker exited non-zero: {codes}")
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.terminate()
            for proc in procs:
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
