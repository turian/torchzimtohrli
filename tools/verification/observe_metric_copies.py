"""Copy Zimtohrli subclasses that change their copied state, inside torch.func, without verdicts."""

import copy
import hashlib
import importlib.metadata
import json
import platform
import struct
import sys

import torch
import torchmetrics

from torchzimtohrli import Zimtohrli


class _Slots(Zimtohrli):
    """Return a pair of dicts as state, as Python does for a class with __slots__."""

    __slots__ = ("extra",)

    def __getstate__(self):
        return super().__getstate__(), {"extra": self.extra}

    def __setstate__(self, state):
        super().__setstate__(state[0])
        self.extra = state[1]["extra"]


class _NewDict(Zimtohrli):
    def __reduce_ex__(self, protocol):
        make, arguments, state, *rest = super().__reduce_ex__(protocol)
        return make, arguments, dict(state), *rest


def observe_copy(recipe, kind, transform):
    metric = {"slots": _Slots, "new_dict": _NewDict}[kind]()
    if kind == "slots":
        metric.extra = 7
    metric.sum_distance.fill_(recipe["sum"])
    metric.total.fill_(recipe["total"])
    copies = []

    def body(value):
        copies.append(copy.deepcopy(metric))
        return value * 2

    row = {"kind": kind, "transform": transform, "error": None, "state": None}
    try:
        (body if transform == "none" else getattr(torch.func, transform)(body))(torch.ones(()))
    except Exception as exc:
        return {**row, "error": f"{type(exc).__name__}: {exc}"}
    states = copies[0].sum_distance, copies[0].total
    wrapped = any(map(torch._C._functorch.is_functorch_wrapped_tensor, states))
    return {**row, "state": {"sum": struct.pack(">d", states[0].item()).hex(), "total": states[1].item(),
                             "wrapped": wrapped}}


def observe_recipe(raw):
    recipe = json.loads(raw)
    if recipe["schema"] != "metric-copies-recipe-v1":
        raise ValueError("unsupported metric-copies schema")
    return {
        "schema": "metric-copies-observation-v1",
        "recipe_sha256": hashlib.sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchmetrics": torchmetrics.__version__,
        "torchzimtohrli_version": importlib.metadata.version("torchzimtohrli"),
        "copies": [observe_copy(recipe, *row) for row in recipe["copies"]],
    }


def main():
    torch.set_num_threads(1)
    print(json.dumps(observe_recipe(sys.stdin.buffer.read()), allow_nan=False))


if __name__ == "__main__":
    main()
