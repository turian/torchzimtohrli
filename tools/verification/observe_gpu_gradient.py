"""Record which CUDA gradient kernels one installed wheel runs, and the gradients they return.

We run observe_front_end_gradient.py's cases in a fresh process and count the kernels
that finish in each case. The CUDA front end takes lanes in pairs, so that observer sends
each case with its reversal in time as the second lane. We return the gradients of both.
The verifier supplies the cases and judges the record.
"""

from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
import runpy
import sys

import torch

KERNELS = ("fir", "resonate", "bank", "resonate_adjoint", "bank_adjoint")


def launches(cases, run, synchronize, counts):
    """Run each case and return its result beside the launches that it completed."""
    results, completed = [], []
    for case in cases:
        counts.clear()
        results.append(run(case))
        # Publish counts only after the device finishes all submitted work.
        synchronize()
        completed.append({name: counts[name] for name in KERNELS})
    return results, completed


def observe(wheel, raw):
    from cuda.bindings import driver, nvrtc

    here = Path(__file__).parent
    loader = runpy.run_path(str(here / "gpu_loader.py"))
    wheel_hash = loader["installed_wheel"](wheel)
    front_end = runpy.run_path(str(here / "observe_front_end_gradient.py"))
    status, version = driver.cuDriverGetVersion()
    nv_status, major, minor = nvrtc.nvrtcVersion()
    if status != 0 or nv_status != 0:
        raise RuntimeError(f"version queries failed: {status}, {nv_status}")
    device = "cuda:0"
    with loader["watched"]() as (modules, counts):
        cases, completed = launches(
            json.loads(raw)["cases"],
            lambda case: front_end["lane_gradients"](case, device),
            lambda: torch.cuda.synchronize(device),
            counts,
        )
    first, second = zip(*cases, strict=True)
    name = torch.cuda.get_device_name(device)
    return {
        "schema": "torchzimtohrli-gpu-gradient-v1",
        "wheel_sha256": wheel_hash,
        "observers_sha256": {
            path: sha256((here / path).read_bytes()).hexdigest()
            for path in ("observe_gpu_gradient.py", "observe_front_end_gradient.py", "gpu_loader.py")
        },
        "python": platform.python_version(), "cuda": torch.version.cuda,
        "cuda_bindings": importlib.metadata.version("cuda-bindings"),
        "compute_capability": torch.cuda.get_device_capability(device),
        "driver_version": [version // 1000, (version % 1000) // 10],
        "nvrtc_version": [major, minor],
        "modules": modules, "launches": completed,
        "report": {
            "input_sha256": sha256(raw).hexdigest(), "torch": torch.__version__,
            "device": name, "cases": first,
        },
        "second_lane": second,
    }


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.flags.isolated or sys.byteorder != "little":
        raise SystemExit("usage on little-endian hosts: python -I observe_gpu_gradient.py WHEEL < recipe")
    torch.set_num_threads(1)
    print(json.dumps(observe(Path(sys.argv[1]), sys.stdin.buffer.read()), allow_nan=False, sort_keys=True))
