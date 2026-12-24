"""Observe Zimtohrli merging a subclass with its own state, without verdicts.

Run through verification/verify_wheel.py, which checks the installed wheel.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys

import torch
import torchmetrics

from torchzimtohrli import Zimtohrli

RECIPE_SCHEMA = "metric-subclass-recipe-v1"
OBSERVATION_SCHEMA = "metric-subclass-observation-v1"


class _WithWorst(Zimtohrli):
    def __init__(self) -> None:
        super().__init__()
        self.add_state(
            "worst", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="max"
        )


def observe_merge(recipe: dict, incoming_total_dtype: str) -> dict:
    receiver, source = _WithWorst(), _WithWorst()
    for metric, key in ((receiver, "receiver"), (source, "source")):
        metric.sum_distance.fill_(recipe[key]["sum"])
        metric.total.fill_(recipe[key]["total"])
        metric.worst.fill_(recipe[key]["worst"])
    source.total = source.total.to(getattr(torch, incoming_total_dtype))
    try:
        receiver.merge_state(source)
        error = None
    except Exception as exc:
        error = type(exc).__name__
    return {
        "error": error,
        "sum": receiver.sum_distance.item(),
        "total": receiver.total.item(),
        "worst": receiver.worst.item(),
        "worst_dtype": str(receiver.worst.dtype),
    }


def observe(recipe: dict) -> dict:
    if recipe["schema"] != RECIPE_SCHEMA:
        raise ValueError("unsupported metric-subclass schema")
    return {
        "subclass_merge": observe_merge(recipe, "int64"),
        "subclass_merge_float_total": observe_merge(recipe, "float64"),
    }


def main() -> None:
    torch.set_num_threads(1)
    raw = sys.stdin.buffer.read()
    print(
        json.dumps(
            {
                "schema": OBSERVATION_SCHEMA,
                "recipe_sha256": hashlib.sha256(raw).hexdigest(),
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "torchmetrics": torchmetrics.__version__,
                "torchzimtohrli_version": importlib.metadata.version("torchzimtohrli"),
                "observed": observe(json.loads(raw)),
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
