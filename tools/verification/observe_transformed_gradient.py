"""Record what scores of plain CUDA tensors give inside torch.func transforms of one installed wheel.

The verifier supplies one pair as consecutive little-endian float32 signals, reference first.
We score its first SAMPLES samples, the shortest clip whose default call without gradients
uses the forward kernels. Each transform differentiates y times that score, or half of y
squared times it, so the answer is the score itself. Two more cases differentiate the score
with respect to the estimate outside an inner transform. Last, we take y times the score inside
torch.func.functionalize, because up to 0.9.7 a kernel then read a null pointer, which ends all
CUDA work in the process. We return values, errors, the kernels that the ordinary call
finished and gradient norms. The verifier judges the record.
"""

from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
import runpy
import sys

import torch

SAMPLES = 4096


def observe(wheel, raw):
    from cuda.bindings import driver, nvrtc

    here = Path(__file__).parent
    loader = runpy.run_path(str(here / "gpu_loader.py"))
    wheel_hash = loader["installed_wheel"](wheel)
    from torchzimtohrli import zimtohrli

    status, version = driver.cuDriverGetVersion()
    nv_status, major, minor = nvrtc.nvrtcVersion()
    if status != 0 or nv_status != 0:
        raise RuntimeError(f"version queries failed: {status}, {nv_status}")
    device = "cuda:0"
    pair = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(2, -1)
    target, preds = [x[:SAMPLES].to(device) for x in pair]
    one, func = torch.ones((), device=device), torch.func
    transforms = {
        "grad": lambda f: func.grad(f)(one),
        "vjp": lambda f: func.vjp(f, one)[1](one)[0],
        "jvp": lambda f: func.jvp(f, (one,), (one,))[1],
        "jacrev": lambda f: func.jacrev(f)(one),
        "jacfwd": lambda f: func.jacfwd(f)(one),
        "hessian": lambda f: func.hessian(lambda y: f(y) * y / 2)(one),
    }

    def attempt(call):
        try:
            return {"value": call(), "error": None}
        except Exception as error:
            return {"value": None, "error": f"{type(error).__name__}: {error}"}

    def inside(transform, backend):
        return attempt(lambda: transform(lambda y: y * zimtohrli(preds, target, backend=backend)).item())

    def inner(x):
        return func.grad(lambda y: y * zimtohrli(x, target))(one)

    def recorded(score):
        leaf = preds.clone().requires_grad_()
        return torch.autograd.grad(score(leaf), leaf)[0]

    with loader["watched"]() as (_, counts):
        score = zimtohrli(preds, target).item()
        torch.cuda.synchronize(device)
        completed = dict(counts)
    expected = recorded(lambda x: zimtohrli(x, target, backend="torch"))

    def outside(gradient):
        return attempt(lambda: (gradient() - expected).norm().item())

    record = {
        "schema": "torchzimtohrli-transformed-gradient-v2",
        "wheel_sha256": wheel_hash,
        "observers_sha256": {
            name: sha256((here / name).read_bytes()).hexdigest()
            for name in ("gpu_loader.py", Path(__file__).name)
        },
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "cuda_bindings": importlib.metadata.version("cuda-bindings"),
        "gpu_name": torch.cuda.get_device_name(device),
        "compute_capability": torch.cuda.get_device_capability(device),
        "driver_version": [version // 1000, (version % 1000) // 10],
        "nvrtc_version": [major, minor],
        "input_sha256": sha256(raw).hexdigest(),
        "score": score,
        "completed": completed,
        "transforms": {name: inside(f, "auto") for name, f in transforms.items()},
        "explicit_kernels": inside(transforms["grad"], "cuda_fused"),
        "recorded_gradient_norm": expected.norm().item(),
        # The distance of each gradient through an inner transform from the recorded one.
        "outer_gradient_errors": {
            "grad": outside(lambda: func.grad(inner)(preds)),
            "backward": outside(lambda: recorded(inner)),
        },
    }
    record["functionalize"] = inside(lambda f: func.functionalize(f)(one), "auto")
    return record


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.flags.isolated or sys.byteorder != "little":
        raise SystemExit("usage on little-endian hosts: python -I observe_transformed_gradient.py WHEEL < pair")
    torch.set_num_threads(1)
    print(json.dumps(observe(Path(sys.argv[1]), sys.stdin.buffer.read()), allow_nan=False, sort_keys=True))
