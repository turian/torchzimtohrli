"""Run the loader probe and score verifier-supplied mono pairs on its device."""

from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import torch


@torch.no_grad()
def measure(waves, backend):
    from torchzimtohrli import zimtohrli_details

    # Each row supplies a pair of signals. Record both orders and both identities.
    reference = waves[:, [0, 0, 1, 1]].flatten(0, 1)
    degraded = waves[:, [0, 1, 0, 1]].flatten(0, 1)
    singles = [
        zimtohrli_details(reference=r, degraded=d, backend=backend).distance.item()
        for r, d in zip(reference, degraded, strict=True)
    ]
    batch = zimtohrli_details(
        reference=reference.flip(0), degraded=degraded.flip(0), backend=backend
    )
    return {
        "single": singles,
        "reversed_batch": batch.distance.tolist(),
        "channels": batch.channel_distances.tolist(),
    }


def observe(wheel, raw):
    loader = runpy.run_path(str(Path(__file__).with_name("gpu_loader.py")))
    record = loader["observe"](wheel)
    waves = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(-1, 2, 48_000)
    gpu = waves.cuda(record["device"])
    record["quiet_bands"] = {
        "observer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": sha256(raw).hexdigest(),
        "cpu": measure(waves, "torch"),
        "cuda": measure(gpu, "torch"),
        "auto": measure(gpu, "auto"),
        "fused": measure(gpu, "cuda_fused"),
    }
    return record


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.flags.isolated or sys.byteorder != "little":
        raise SystemExit("usage on little-endian hosts: python -I observe_gpu_sweep.py WHEEL < waves")
    torch.set_num_threads(1)
    print(json.dumps(observe(Path(sys.argv[1]), sys.stdin.buffer.read()), allow_nan=False, sort_keys=True))
