"""Observe public gradients and decisions on waveforms supplied by the verifier."""

import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import struct
import sys

import torch

# Isolated mode omits the script directory, so load the pinned probe by path.
_SPEC = importlib.util.spec_from_file_location(
    "probe_gradients", Path(__file__).resolve().parents[1] / "probe_gradients.py"
)
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)

SCALES = {0: "unscaled", 1: "reference_larger", -1: "estimate_larger"}


def _wave(words):
    """Read exact binary32 words. A decimal round trip could move an input."""
    raw = struct.pack(f"<{len(words)}I", *words)
    return torch.tensor(struct.unpack(f"<{len(words)}f", raw), dtype=torch.float32)


def _words(values):
    raw = struct.pack(f"<{values.numel()}f", *values.tolist())
    return list(struct.unpack(f"<{values.numel()}I", raw))


def flags(branch):
    """List the variance and structure decisions per aligned step and band, then the clamp.

    The order is zero reference variance, zero estimate variance, structure
    below its floor, and one byte for the final clamp (0 below, 1 inside, 2 above).
    """
    steps, bands = len(branch["path"]), branch["bands"]
    size = steps * bands
    out = bytearray(3 * size + 1)
    for side, step, band in branch["zero_variances"]:
        out[side * size + step * bands + band] = 1
    for step, band in branch["structure_floor"]:
        out[2 * size + step * bands + band] = 1
    out[-1] = branch["clamp"] + 1
    return list(out)


def record(observed):
    branch = observed["branch"]
    return {
        "distance_bits": struct.unpack("<I", struct.pack("<f", observed["distance"]))[0],
        "margin": min(observed["normalized_margins"].values()),
        "branch": {
            "frames": branch["frames"],
            "bands": branch["bands"],
            "maxima": branch["winners"],
            "scale": SCALES[branch["scale"]],
            "path": branch["path"],
            "nonlinear": flags(branch),
        },
    }


def observe_case(case):
    """Differentiate at the first estimate, then score every estimate afresh."""
    reference = _wave(case["reference_bits"])
    estimates = [_wave(words) for words in case["estimate_bits"]]
    differentiated, gradient = probe.gradient_at(reference, estimates[0])
    rows = []
    for estimate in estimates:
        observed = probe.observe(reference, estimate)
        rows.append({"estimate_sha256": probe._digest(estimate), "observation": record(observed)})
    return {
        "reference_sha256": probe._digest(reference),
        "gradient_sha256": probe._digest(gradient),
        "gradient_bits": _words(gradient),
        # The gradient must belong to the same score as the first forward row.
        "gradient_call": record(differentiated),
        "rows": rows,
    }


def observe_batch(batch):
    """Differentiate each lane of one public [B, C, T] call, and each lane alone."""
    reference, estimate = (
        torch.stack([torch.stack([_wave(words) for words in example]) for example in batch[key]])
        for key in ("reference_bits", "estimate_bits")
    )
    alone = []
    for x, target in zip(estimate.flatten(0, 1), reference.flatten(0, 1)):
        leaf = x.clone().requires_grad_()
        score = probe.zimtohrli(leaf, target)
        (gradient,) = torch.autograd.grad(score, leaf)
        alone.append({"distance_bits": _words(score.detach().reshape(1))[0],
                      "gradient_bits": _words(gradient)})
    leaf = estimate.clone().requires_grad_()
    scores = probe.zimtohrli(leaf, reference)
    gradients = [
        torch.autograd.grad(score, leaf, retain_graph=True)[0] for score in scores.flatten()
    ]
    return {
        "reference_sha256": probe._digest(reference.flatten()),
        "estimate_sha256": probe._digest(estimate.flatten()),
        "shape": list(estimate.shape),
        "score_shape": list(scores.shape),
        "distance_bits": _words(scores.detach().flatten()),
        # One row per score, over the whole flattened estimate.
        "gradient_bits": [_words(g.flatten()) for g in gradients],
        "alone": alone,
    }


def observe(raw):
    recipe = json.loads(raw)
    return {
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_dispatch": torch.backends.cpu.get_cpu_capability(),
        "settings": probe.replay_settings("cpu"),
        # The public call supplies these. We recompute the other decisions from its operands.
        "observed": ["distance", "gradient", "path", "scaled_inputs"],
        "recomputed": ["maxima", "scale", "nonlinear", "margin"],
        "cases": {name: observe_case(case) for name, case in recipe["cases"].items()},
        "batches": {
            name: observe_batch(batch) for name, batch in recipe.get("batches", {}).items()
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    json.dump(observe(sys.stdin.buffer.read()), sys.stdout, allow_nan=False)
