"""Observe torchzimtohrli where its sibling torch2fmodel was once wrong, without verdicts.

We draft-export or checkpoint the first score of a fresh process, take third derivatives in several
modes, take Hessians at edge values, load or merge running sums that no scores can produce, and
use the metric inside `torch.func.functionalize`.
"""
from copy import deepcopy
from functools import partial
from hashlib import sha256
from importlib import metadata
import json
import logging
from pathlib import Path
import platform
import struct
import subprocess
import sys
import warnings

import torch
from torch.func import functionalize, grad, jacfwd, jvp
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
from torchzimtohrli import zimtohrli


def _bits(value):
    return struct.pack(">d", float(value.detach())).hex()


def _digest(tensor):
    return sha256(struct.pack(f"<{tensor.numel()}f", *tensor.tolist())).hexdigest()


def _noise(samples, seed):
    return torch.rand(samples, generator=torch.Generator().manual_seed(seed)) - 0.5


def _pair(samples, seed):
    """A tone in noise: white noise in white noise scores a distance near zero."""
    time = torch.arange(samples) / 48_000
    target = 0.5 * torch.sin(2 * torch.pi * 1000 * time)
    return target + 0.4 * _noise(samples, seed), target


def _gradient(score, preds, target):
    preds = preds.clone().requires_grad_()
    value = score(preds, target)
    return value.detach(), torch.autograd.grad(value, preds)[0]


class _Score(torch.nn.Module):
    def forward(self, preds, target):
        return zimtohrli(preds, target)


def _first_export(recipe):
    """Export first, then score. Then run the program on a pair that it was not exported with."""
    preds, target = _pair(recipe["export_samples"], recipe["noise_seed"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            exported = torch.export.draft_export(_Score(), (preds, target)).module()
        finally:
            logging.disable(logging.NOTSET)
    score = zimtohrli(preds, target)
    # A real total that takes the score in place, as an evaluation loop would.
    total = torch.zeros((), dtype=torch.float64)
    total += score
    other = _pair(recipe["export_samples"], recipe["other_seed"])[0] * recipe["other_gain"]
    exported_score, exported_gradient = _gradient(exported, other, target)
    other_score, other_gradient = _gradient(zimtohrli, other, target)
    return {
        "score_type": type(score).__name__, "score": _bits(score), "total": _bits(total),
        "other_score": _bits(other_score), "other_exported_score": _bits(exported_score),
        "other_gradient": _bits(other_gradient.double().norm()),
        "other_gradient_difference": _bits((exported_gradient.double() - other_gradient.double()).norm()),
    }


def _checkpointed_gradient(preds, target, saved_op):
    """The score and its gradient. With saved_op, checkpoint the call and save only that operation."""
    saved = []

    def policy(context, op, *args, **kwargs):
        if str(op) != saved_op:
            return CheckpointPolicy.PREFER_RECOMPUTE
        saved.append(op)
        return CheckpointPolicy.MUST_SAVE

    score = zimtohrli if saved_op is None else partial(
        checkpoint, zimtohrli, use_reentrant=False,
        context_fn=partial(create_selective_checkpoint_contexts, policy))
    value, gradient = _gradient(score, preds, target)
    return {"score": _bits(value), "saved": len(saved), "l1": _bits(gradient.double().abs().sum()),
            "sha256": _digest(gradient)}


def _first_checkpoint(recipe):
    saved_op = recipe["saved_op"]
    preds, target = _pair(recipe["samples"], recipe["noise_seed"])
    # The order matters: the first call is the one that would build any cached tables.
    return {"first": _checkpointed_gradient(preds, target, saved_op),
            "second": _checkpointed_gradient(preds, target, saved_op),
            "plain": _checkpointed_gradient(preds, target, None)}


def _derivatives(recipe):
    """Derivatives of the score along one waveform direction."""
    preds, target = _pair(recipe["samples"], recipe["noise_seed"])
    direction = recipe["direction_gain"] * _noise(recipe["samples"], recipe["direction_seed"])
    here, step = torch.tensor(recipe["position"]), recipe["step"]
    one = torch.ones(())
    cotangents = torch.tensor(recipe["cotangents"])

    def score(position):
        return zimtohrli(0.8 * preds + position * direction, target)

    def forward(function):
        return lambda position: jvp(function, (position,), (one,))[1]

    def backward(function):
        def derivative(position):
            if not position.requires_grad:
                position = position.clone().requires_grad_()
            return torch.autograd.grad(function(position), position, create_graph=True)[0]
        return derivative

    def leaf(position):
        return position.clone().requires_grad_()

    def batched_first():
        x = leaf(here)
        rows, = torch.autograd.grad(score(x), x, cotangents, is_grads_batched=True, create_graph=True)
        return torch.autograd.grad(rows.sum(), x)[0] / cotangents.sum()

    def batched_second():
        x = leaf(here)
        first, = torch.autograd.grad(score(x), x, create_graph=True)
        rows, = torch.autograd.grad(first, x, cotangents, is_grads_batched=True, create_graph=True)
        return torch.autograd.grad(rows.sum(), x)[0] / cotangents.sum()

    def forward_then_backward():
        x = leaf(here)
        return torch.autograd.grad(torch.autograd.functional.jvp(score, x, one, create_graph=True)[1], x)[0]

    def batched_forward_then_backward():
        x = leaf(here)
        return torch.autograd.grad(jacfwd(score)(x), x)[0]

    first, second = backward(score), backward(backward(score))
    near = [here - step, here + step]
    return {
        "first_nearby": [_bits(first(x)) for x in near],
        "second_nearby": [_bits(second(x)) for x in near],
        "second": {
            "reverse, reverse": _bits(second(here)),
            "forward, forward": _bits(forward(forward(score))(here)),
            "batched reverse, then reverse": _bits(batched_first()),
            "functional.jvp, then reverse": _bits(forward_then_backward()),
            "batched forward, then reverse": _bits(batched_forward_then_backward()),
        },
        "third": {
            "reverse, reverse, reverse": _bits(backward(second)(here)),
            "forward, forward, forward": _bits(forward(forward(forward(score)))(here)),
            "reverse, forward, forward": _bits(forward(forward(grad(score)))(here)),
            "forward, forward, reverse": _bits(grad(forward(forward(score)))(here)),
            "reverse, batched reverse, reverse": _bits(batched_second()),
        },
    }


def _edges(recipe):
    """Project the Hessian on one direction in three modes, where a derivative rule could meet 0 / 0."""
    preds, target = _pair(recipe["samples"], recipe["noise_seed"])
    silence = torch.zeros_like(target)
    square = torch.where(torch.arange(len(target)) % 40 < 20, 1.0, -1.0)
    pairs = {
        "silence": (silence, silence), "silent prediction": (silence, target),
        "silent reference": (preds, silence), "identical": (target, target),
        "subnormal": (preds * 1e-40, target * 1e-40), "identical full scale": (square, square),
    }
    direction = _noise(recipe["samples"], recipe["direction_seed"])
    rows = []
    for name in recipe["edges"]:
        x, y = pairs[name]

        def score(z):
            return zimtohrli(z, y)

        z = x.clone().requires_grad_()
        first, = torch.autograd.grad(score(z), z, create_graph=True)
        reverse, = torch.autograd.grad(first, z, direction)
        products = {
            "reverse, reverse": reverse,
            "reverse, forward": jvp(grad(score), (x,), (direction,))[1],
            "functional.hvp": torch.autograd.functional.hvp(score, x, direction)[1],
        }
        rows.append({"name": name, "score": _bits(score(x)),
                     "gradient": _bits(first.detach().double().norm()),
                     "norms": {k: _bits(v.double().norm()) for k, v in products.items()},
                     "differences": {k: _bits((v.double() - reverse.double()).norm())
                                     for k, v in products.items()}})
    return rows


def _running_sums(recipe):
    from torchzimtohrli.metric import Zimtohrli

    rows = []
    for total_distance, count in recipe["states"]:
        for operation in ("load_state_dict", "merge_state"):
            metric = Zimtohrli()
            metric.persistent(True)
            metric.merge_state({"sum_distance": torch.tensor(1.0, dtype=torch.float64), "total": torch.tensor(2)})
            state = {"sum_distance": torch.tensor(total_distance, dtype=torch.float64), "total": torch.tensor(count)}
            error = None
            try:
                getattr(metric, operation)(state)
            except (OverflowError, RuntimeError, ValueError) as exception:
                error = type(exception).__name__
            rows.append({"operation": operation, "error": error, "sum": _bits(metric.sum_distance),
                         "total": int(metric.total), "mean": _bits(metric.compute())})
    return rows


def _functionalized(recipe):
    """Use a metric that holds one pair inside functionalize, then read it outside."""
    from torchzimtohrli.metric import Zimtohrli

    preds, target = _pair(recipe["samples"], recipe["noise_seed"])

    def filled(pairs):
        metric = Zimtohrli()
        metric.persistent(True)
        for _ in range(pairs):
            metric.update(preds, target)
        return metric

    def restored(state):
        metric = Zimtohrli()
        metric.persistent(True)
        metric.load_state_dict(state)
        return metric

    def observe(operation):
        metric, other, checkpoint = filled(1), filled(1), filled(2).state_dict()
        operations = {
            "construct": Zimtohrli,
            "update": lambda: metric.update(preds, target),
            "forward": lambda: metric(preds, target),
            "compute": metric.compute,
            "reset": metric.reset,
            "merge_state": lambda: metric.merge_state(other),
            "load_state_dict": lambda: metric.load_state_dict(checkpoint),
            "deepcopy": lambda: deepcopy(metric),
            "state_dict": metric.state_dict,
        }
        made = []

        def body(value):
            made.append(operations[operation]())
            return value * 2

        error = None
        try:
            functionalize(body)(torch.ones(()))
            if operation in ("construct", "deepcopy"):
                metric = made[0]
            elif operation == "state_dict":
                metric = restored(made[0])
        except (OverflowError, RuntimeError, ValueError) as exception:
            error = type(exception).__name__  # We still read the metric that the call left behind.
        if operation in ("construct", "reset"):
            metric.update(preds, target)
        states = [metric.sum_distance, metric.total, *metric._defaults.values(), metric._computed]
        wrapped = any(torch._C._functorch.is_functorch_wrapped_tensor(state)
                      for state in states if isinstance(state, torch.Tensor))
        try:
            mean = _bits(metric.compute())
        except (OverflowError, RuntimeError, ValueError):
            mean = None  # A copy with arbitrary totals need not have one.
        return {"operation": operation, "error": error, "wrapped": wrapped,
                "total": int(metric.total), "mean": mean}

    return {"score": _bits(zimtohrli(preds, target)),
            "rows": [observe(operation) for operation in recipe["functionalized"]]}


def _fresh(*arguments):
    """Run one case in a process that has not scored anything yet."""
    return subprocess.Popen([sys.executable, "-IB", __file__, *arguments],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def observe_recipe(raw):
    recipe = json.loads(raw)
    if recipe["schema"] != "shared-bugs-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    # We start every fresh process first, so they run beside the work in this one.
    children = [_fresh("first-checkpoint")]
    if recipe["export_samples"] is not None:
        children.append(_fresh("first-export"))
    for child in children:
        child.stdin.write(raw)
        child.stdin.close()
    results = {"derivatives": _derivatives(recipe), "edges": _edges(recipe), "running_sums": _running_sums(recipe),
               "functionalized": _functionalized(recipe)}
    outputs = [child.stdout.read() for child in children]
    if any(child.wait() for child in children):
        raise RuntimeError("a fresh process failed")
    first_checkpoint, *first_export = map(json.loads, outputs)
    return {
        "schema": "shared-bugs-observation-v1",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchmetrics": metadata.version("torchmetrics"),
        "torchzimtohrli_version": metadata.version("torchzimtohrli"),
        "results": {"first_checkpoint": first_checkpoint, "first_export": first_export, **results},
    }


def main():
    # verify_wheel.py checks the installed wheel before and after this script.
    torch.set_num_threads(1)
    raw = sys.stdin.buffer.read()
    if sys.argv[1:2] == ["first-export"]:
        observed = _first_export(json.loads(raw))
    elif sys.argv[1:2] == ["first-checkpoint"]:
        observed = _first_checkpoint(json.loads(raw))
    else:
        observed = observe_recipe(raw)
    print(json.dumps(observed, allow_nan=False))


if __name__ == "__main__":
    main()
