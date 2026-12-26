"""Observe one installed wheel in a fresh CUDA process. The verifier judges the record."""

import collections
import contextlib
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import sysconfig
from unittest.mock import patch
from zipfile import ZipFile

import torch


def installed_wheel(wheel):
    """Bind the package used by this process to the supplied archive."""
    import torchzimtohrli

    root = Path(sysconfig.get_path("purelib")).resolve()
    package = root / "torchzimtohrli"
    if Path(torchzimtohrli.__file__).resolve() != package / "__init__.py":
        raise RuntimeError("torchzimtohrli must be imported from the installation")
    with ZipFile(wheel) as archive:
        names = [n for n in archive.namelist() if n.startswith("torchzimtohrli/") and n.endswith(".py")]
        actual = {p.relative_to(root).as_posix() for p in package.rglob("*.py")}
        if len(names) != len(actual) or set(names) != actual:
            raise RuntimeError("wheel and installed package inventories differ")
        for name in names:
            if archive.read(name) != (root / name).read_bytes():
                raise RuntimeError(f"wheel and installed module differ at {name}")
    return sha256(wheel.read_bytes()).hexdigest()


def binary_format(data):
    if data.startswith(b"\x7fELF"):
        return "cubin"
    if b".version" in data and b".target" in data and b".entry" in data:
        return "ptx"
    return "unknown"


def counted(counts, name, function):
    """Count under ``name`` each call of ``function`` that returns."""
    def invoke(*args, **kwargs):
        value = function(*args, **kwargs)
        counts[name] += 1
        return value

    return invoke


@contextlib.contextmanager
def watched(extra=dict):
    """Record every module that PyTorch loads, with ``extra()``, and count its kernels' launches."""
    import torch.cuda._utils as cuda_utils

    modules, counts, load = [], collections.Counter(), cuda_utils._cuda_load_module

    def record_load(binary, names):
        functions = load(binary, names)
        modules.append({
            "names": list(names), **extra(), "sha256": sha256(binary).hexdigest(),
            "artifact_format": binary_format(binary),
        })
        return {name: counted(counts, name, functions[name]) for name in names}

    with patch.object(cuda_utils, "_cuda_load_module", record_load):
        yield modules, counts


def operands():
    # Exact binary32 samples. Lane one is identical, the others differ.
    t = torch.arange(3 * 5640, dtype=torch.int64).reshape(3, 5640)
    target = ((t * 37 % 1024) - 512).to(torch.float32) / 1024
    preds = target.clone()
    preds[0] *= 0.5
    preds[2] = preds[2].roll(17)
    return preds, target


def observe(wheel):
    from cuda.bindings import driver, nvrtc

    wheel_hash = installed_wheel(wheel)
    from torchzimtohrli import Zimtohrli, _api, zimtohrli

    torch.cuda.set_device(0)
    device = 1 if torch.cuda.device_count() > 1 else 0
    status, version = driver.cuDriverGetVersion()
    nv_status, major, minor = nvrtc.nvrtcVersion()
    if status != 0 or nv_status != 0:
        raise RuntimeError(f"version queries failed: {status}, {nv_status}")
    calls = {}
    drive = _api.drive

    def call(name, function, *args, **kwargs):
        counts.clear()
        before = torch.cuda.current_device()
        value = function(*args, **kwargs)
        after = torch.cuda.current_device()
        # Publish counts only after the scored device finishes all submitted work.
        torch.cuda.synchronize(device)
        calls[name] = {
            "ambient_before": before, "ambient_after": after,
            "completed": {k: counts[k] for k in ("fir", "resonate", "bank", "walk", "drive")},
        }
        return value

    def state(metric):
        return {"total": metric.total.item(), "sum_distance": metric.sum_distance.item()}

    pair = operands()
    preds, target = [x.cuda(device) for x in pair]
    with watched(lambda: {"device": torch.cuda.current_device()}) as (modules, counts), patch.object(
        _api, "drive", counted(counts, "drive", drive)
    ):
        fused = call("explicit", zimtohrli, preds, target, backend="cuda_fused")
        auto = call("auto", zimtohrli, preds, target, backend="auto")
        left, right = [Zimtohrli(backend="cuda_fused").cuda(device) for _ in range(2)]
        call("left", left.update, preds[:1], target[:1])
        call("right", right.update, preds[1:], target[1:])
        replicas = [state(left), state(right)]
        call("merge", left.merge_state, right)
        mean = call("compute", left.compute)

    launches = calls["explicit"]["completed"]
    return {
        "schema": "torchzimtohrli-gpu-loader-v1",
        "wheel_sha256": wheel_hash,
        "observer_path": "tools/verification/gpu_loader.py",
        "observer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "torchmetrics": importlib.metadata.version("torchmetrics"),
        "cuda_bindings": importlib.metadata.version("cuda-bindings"),
        "gpu_name": torch.cuda.get_device_name(device),
        "device": device, "compute_capability": torch.cuda.get_device_capability(device),
        "driver_version": [version // 1000, (version % 1000) // 10],
        "nvrtc_version": [major, minor], "modules": modules, "calls": calls,
        "fused_executed": {"frontend": launches["bank"], "walk": launches["walk"]},
        "inputs_sha256": [sha256(x.numpy().tobytes()).hexdigest() for x in pair],
        "scores": fused.tolist(), "auto_scores": auto.tolist(),
        "replicas": replicas, "merged": state(left), "mean": mean.item(),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.flags.isolated or sys.byteorder != "little":
        raise SystemExit("usage on little-endian hosts: python -I gpu_loader.py WHEEL")
    print(json.dumps(observe(Path(sys.argv[1])), allow_nan=False, sort_keys=True))
