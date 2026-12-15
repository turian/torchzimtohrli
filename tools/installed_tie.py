"""Observe the installed CPU alignment and a separate public waveform call."""

import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import struct
import sys
import sysconfig
from pathlib import Path


def installed_package():
    """Reject source-tree imports before loading the scorer."""
    if not sys.flags.isolated:
        raise RuntimeError("run this probe with python -I")
    root = Path(sysconfig.get_path("purelib")).resolve() / "torchzimtohrli"
    spec = importlib.util.find_spec("torchzimtohrli")
    if not spec or not spec.origin or Path(spec.origin).resolve() != root / "__init__.py":
        raise RuntimeError("expected an installed torchzimtohrli package")
    dist = importlib.metadata.distribution("torchzimtohrli")
    owned = {p.locate().resolve() for p in dist.files or ()}
    for name in ("__init__", "_alignment", "_api", "_nsim", "functional"):
        path = root / f"{name}.py"
        if path not in owned or path.resolve() != path:
            raise RuntimeError(f"distribution does not own {name}.py")
    return root, dist.version


def digest(tensor):
    data = struct.pack(f"<{tensor.numel()}f", *tensor.flatten().tolist())
    return hashlib.sha256(data).hexdigest()


def supplied_features(case, reference, estimate):
    from torchzimtohrli import _alignment, _nsim

    paths, lengths = _alignment.align(reference, estimate)
    trace = _alignment.alignment_trace(reference, estimate)
    length = lengths.item()
    path = paths[0, :length].tolist()
    diagnostic_path = trace.paths[0, :trace.lengths.item()].tolist()
    step = diagnostic_path.index([1, 1])
    similarity = _nsim.nsim(reference, estimate, paths, lengths)
    return {
        "case": case,
        "shape": list(reference.shape[1:]),
        "reference_sha256": digest(reference),
        "estimate_sha256": digest(estimate),
        "path": path,
        "diagnostic_path": diagnostic_path,
        "length": length,
        "terminal": path[-1],
        "successors": trace.successors[0, step].tolist(),
        "similarity": similarity.item(),
        "distance": (1 - similarity).item(),
    }


def waveform():
    import torch
    from torchzimtohrli import _api, functional

    target = torch.zeros((1, 31), dtype=torch.float32, device="cpu")
    preds = torch.zeros_like(target)
    target[0, 0] = 0.75
    with torch.inference_mode():
        public = functional.zimtohrli(preds, target, fs=48_000)
        diagnostic = _api._diagnose(target[None], preds[None])

    # Exercise the connected public call without changing the v1 observation.
    operands = preds.requires_grad_(), target.requires_grad_()
    tracked = functional.zimtohrli(*operands, fs=48_000)
    if not torch.equal(tracked, public):
        raise RuntimeError("first-31 score changed with gradients enabled")
    for gradient in torch.autograd.grad(tracked.sum(), operands):
        if not torch.isfinite(gradient).all():
            raise FloatingPointError("nonfinite first-31 waveform gradient")
    return {
        "case": "first-31",
        "sample_rate": 48_000,
        "reference_sha256": digest(target),
        "estimate_sha256": digest(preds),
        "public_distance": public.item(),
        "diagnostic_distance": diagnostic.distances.item(),
    }


def main():
    root, version = installed_package()
    import torch
    from torchzimtohrli import _alignment, _api, _nsim, functional

    for module in (_alignment, _api, _nsim, functional):
        if Path(module.__file__).resolve() != root / (module.__name__.split(".")[-1] + ".py"):
            raise RuntimeError("unexpected scorer import location")

    with torch.inference_mode():
        zero = torch.zeros((1, 3, 128), dtype=torch.float32, device="cpu")
        unique = zero.clone()
        unique[0, 2, 0] = 1
        observation = {
            "schema": "installed-tie-v1",
            "version": version,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "device": zero.device.type,
            "module": Path(_alignment.__file__).resolve().relative_to(root.parent).as_posix(),
            "module_sha256": hashlib.sha256(Path(_alignment.__file__).read_bytes()).hexdigest(),
            "rows": [
                supplied_features("zero-features-3x128", zero, zero.clone()),
                supplied_features("unique-features-3x128", unique, unique.clone()),
            ],
        }
    observation["waveform"] = waveform()
    print(json.dumps(observation, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
