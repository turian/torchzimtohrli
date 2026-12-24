"""Observe Zimtohrli state written inside torch.func transforms, without verdicts."""

import copy
import hashlib
import importlib.metadata
import json
import pickle
import platform
import sys

import torch
import torchmetrics

from torchzimtohrli import Zimtohrli, zimtohrli


def observe(recipe):
    if recipe["schema"] != "metric-transforms-recipe-v1":
        raise ValueError("unsupported metric-transforms schema")
    reference = torch.linspace(-0.75, 0.75, recipe["samples"])
    estimate = (reference.roll(recipe["shift"]) * recipe["gain"]).contiguous()

    def used():
        metric = Zimtohrli()
        metric.update(estimate, reference)
        return metric

    # Built outside the transform: TorchMetrics 0.9.5 cannot construct a metric inside one.
    source = used()
    operations = {
        "construct": lambda metric: Zimtohrli(),
        "update": lambda metric: metric.update(estimate, reference),
        "forward": lambda metric: metric(estimate, reference),
        "compute": lambda metric: metric.compute(),
        "reset": lambda metric: metric.reset(),
        "merge_state": lambda metric: metric.merge_state(source),
        "cast": lambda metric: metric.to(torch.float32),
        "refused_unsync": lambda metric: metric.unsync(),
    }
    transforms = {
        "grad": lambda body: torch.func.grad(body)(torch.tensor(0.0)),
        "jvp": lambda body: torch.func.jvp(body, (torch.tensor(0.0),), (torch.tensor(1.0),)),
    }

    def error_of(action):
        try:
            action()
        except Exception as exc:
            return type(exc).__name__
        return None

    def case(transform, operation):
        metric = used()
        seen = {}

        def body(value):
            def run():
                seen["result"] = operations[operation](metric)

            seen["error"] = error_of(run)
            return value * 2

        transforms[transform](body)
        if operation == "construct" and seen["error"] is None:
            metric = seen["result"]
            metric.update(estimate, reference)
        wrapped = [
            name
            for name in ("sum_distance", "total")
            if torch._C._functorch.is_functorch_wrapped_tensor(getattr(metric, name))
        ]
        return {
            "transform": transform,
            "operation": operation,
            "error": seen["error"],
            "wrapped": wrapped,
            "deepcopy_error": error_of(lambda: copy.deepcopy(metric)),
            "pickle_error": error_of(lambda: pickle.dumps(metric)),
        }

    leaf = estimate.clone().requires_grad_()
    (expected,) = torch.autograd.grad(zimtohrli(leaf, reference), leaf)
    metric = Zimtohrli()
    actual = torch.func.grad(lambda x: metric(x, reference))(estimate)
    return {
        "cases": [case(transform, operation) for transform in transforms for operation in operations],
        "forward_gradient": {
            "nonzero": bool(expected.any()),
            "matches_backward": torch.equal(actual, expected),
        },
    }


def observe_recipe(raw):
    return {
        "schema": "metric-transforms-observation-v1",
        "recipe_sha256": hashlib.sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchmetrics": torchmetrics.__version__,
        "torchzimtohrli_version": importlib.metadata.version("torchzimtohrli"),
        "observed": observe(json.loads(raw)),
    }


def main():
    torch.set_num_threads(1)
    print(json.dumps(observe_recipe(sys.stdin.buffer.read()), allow_nan=False))


if __name__ == "__main__":
    main()
