"""Observe Zimtohrli inside a selective checkpoint beside the same work without one, without verdicts."""
from functools import partial
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import struct
import sys

import torch
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
from torchzimtohrli.metric import Zimtohrli


def _bits(value):
    return struct.pack(">d", float(value)).hex()


def _noise(shape, generator):
    return torch.rand(shape, generator=generator) - 0.5


def _later(x):
    """The caller's own operations after the metric call, inside the same checkpoint."""
    y = x * x
    y = (y.clone() * x + x).detach() * x + y
    count = (x.double().sum() + 1).item()
    return (y / (x.abs().sum() + 1)).sum() + count * x.square().mean()


def _region(name, metric, x, target):
    if name == "update":
        metric.update(x, target)
        return _later(x)
    if name == "forward":
        return metric(x, target) * _later(x)
    if name == "compute_then_divide":
        mean = metric.compute()
        quotient = x.double().square().sum() / x.numel()
        return quotient.square() * mean
    raise ValueError(f"Unsupported region {name!r}")


def _run(case, preds, target, checkpointed):
    """One output and gradient, after one earlier batch of a single pair."""
    # dist_sync_on_step makes forward() call update twice. These stand in for one rank.
    settings = {} if not case["synced"] else {
        "dist_sync_on_step": True, "distributed_available_fn": lambda: True,
        "dist_sync_fn": lambda value, group=None: [value]}
    saved = []

    def policy(context, op, *args, **kwargs):
        if case["save"] != "all" and str(op) != case["save"]:
            return CheckpointPolicy.PREFER_RECOMPUTE
        saved.append(op)
        return CheckpointPolicy.MUST_SAVE

    metric = Zimtohrli(**settings)
    metric.update(preds[:1], target[:1])
    x = preds.clone().requires_grad_()
    try:
        if checkpointed:
            out = checkpoint(
                lambda a: _region(case["region"], metric, a, target), x, use_reentrant=False,
                context_fn=partial(create_selective_checkpoint_contexts, policy))
        else:
            out = _region(case["region"], metric, x, target)
        out.backward()
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}".splitlines()[0][:200],
                "saved": len(saved), "state": None}
    gradient = x.grad.flatten()
    return {"error": None, "saved": len(saved), "state": {
        "output": _bits(out.detach()),
        "nonzero": int(gradient.count_nonzero()),
        "l1": _bits(gradient.double().abs().sum()),
        "sha256": sha256(struct.pack(f"<{gradient.numel()}f", *gradient.tolist())).hexdigest(),
        "sum": _bits(metric.sum_distance),
        "total": int(metric.total),
        "update_count": metric.update_count,
        "compute": _bits(metric.compute()),
    }}


def observe_recipe(raw):
    recipe = json.loads(raw)
    if recipe["schema"] != "selective-checkpoint-metric-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    generator = torch.Generator().manual_seed(recipe["seed"])
    # A tone in noise: white noise in white noise scores a distance near zero.
    time = torch.arange(recipe["samples"]) / 48_000
    target = (0.5 * torch.sin(2 * torch.pi * 1000 * time)).repeat(2, 1)
    preds = target + 0.4 * _noise((2, recipe["samples"]), generator)
    # The run without a checkpoint goes first, so it also builds any cached tables.
    results = [{"name": case["name"],
                "plain": _run(case, preds, target, False),
                "checkpointed": _run(case, preds, target, True)}
               for case in recipe["cases"]]
    return {
        "schema": "selective-checkpoint-metric-observation-v1",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchmetrics": metadata.version("torchmetrics"),
        "torchzimtohrli_version": metadata.version("torchzimtohrli"),
        "results": results,
    }


def main():
    # verify_wheel.py checks the installed wheel before and after this script.
    torch.set_num_threads(1)
    print(json.dumps(observe_recipe(sys.stdin.buffer.read()), allow_nan=False))


if __name__ == "__main__":
    main()
