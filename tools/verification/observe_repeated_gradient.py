"""Record whether identical default CUDA gradient calls of one installed wheel return identical bits.

The verifier supplies one pair as consecutive little-endian float32 signals, reference first.
We differentiate its public score 16 times in a fresh process. For each call we return a
digest of both gradients, the kernels that finished, and how often the call's own alignment
path visits its most visited frame on each side. The verifier judges the record.
"""

from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
import runpy
import sys
from unittest.mock import patch

import torch

CALLS = 16


def observe(wheel, raw):
    from cuda.bindings import driver, nvrtc

    here = Path(__file__).parent
    loader = runpy.run_path(str(here / "gpu_loader.py"))
    wheel_hash = loader["installed_wheel"](wheel)
    from torchzimtohrli import _api, zimtohrli

    status, version = driver.cuDriverGetVersion()
    nv_status, major, minor = nvrtc.nvrtcVersion()
    if status != 0 or nv_status != 0:
        raise RuntimeError(f"version queries failed: {status}, {nv_status}")
    device = "cuda:0"
    pair = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(2, -1)
    align, paths, calls = _api.align, [], []

    def recorded(*args, **kwargs):
        paths.append(align(*args, **kwargs))
        return paths[-1]

    with loader["watched"]() as (_, counts), patch.object(_api, "align", recorded):
        for _ in range(CALLS):
            counts.clear()
            paths.clear()
            target, preds = [x.to(device).requires_grad_() for x in pair]
            gradients = torch.autograd.grad(zimtohrli(preds, target), (target, preds))
            # Publish counts only after the device finishes all submitted work.
            torch.cuda.synchronize(device)
            ((steps, lengths),) = paths
            path = steps[0, : lengths[0]]
            calls.append({
                "gradients_sha256": [sha256(g.cpu().numpy().tobytes()).hexdigest() for g in gradients],
                "most_visits": [int(side.bincount().max()) for side in path.T],
                "completed": dict(counts),
            })
    return {
        "schema": "torchzimtohrli-repeated-gradient-v1",
        "wheel_sha256": wheel_hash,
        "observers_sha256": {
            name: sha256((here / name).read_bytes()).hexdigest()
            for name in ("gpu_loader.py", "observe_repeated_gradient.py")
        },
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "cuda_bindings": importlib.metadata.version("cuda-bindings"),
        "gpu_name": torch.cuda.get_device_name(device),
        "compute_capability": torch.cuda.get_device_capability(device),
        "driver_version": [version // 1000, (version % 1000) // 10],
        "nvrtc_version": [major, minor],
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "input_sha256": sha256(raw).hexdigest(),
        "calls": calls,
    }


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.flags.isolated or sys.byteorder != "little":
        raise SystemExit("usage on little-endian hosts: python -I observe_repeated_gradient.py WHEEL < pair")
    torch.set_num_threads(1)
    print(json.dumps(observe(Path(sys.argv[1]), sys.stdin.buffer.read()), allow_nan=False, sort_keys=True))
