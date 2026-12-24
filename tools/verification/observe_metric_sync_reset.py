"""Observe Zimtohrli around manual syncs and interrupted resets, without verdicts.

One process stands in for two ranks: the recipe supplies the other rank's totals.
"""
import hashlib
import importlib.metadata
import json
import platform
import sys

import torch
import torchmetrics

from torchzimtohrli import Zimtohrli


class _Interrupting(torch.Tensor):
    def detach(self):
        raise KeyboardInterrupt


class _InterruptingItems(dict):
    def items(self):
        yield next(iter(super().items()))
        raise KeyboardInterrupt


def observe(recipe):
    if recipe["schema"] != "metric-sync-reset-recipe-v1":
        raise ValueError("unsupported metric-sync-reset schema")

    def gather(value, group=None):
        other = recipe["other"]["sum" if value.is_floating_point() else "total"]
        return [value, torch.tensor(other, dtype=value.dtype)]

    def state(spec):
        return {
            "sum_distance": torch.tensor(spec["sum"], dtype=torch.float64),
            "total": torch.tensor(spec["total"], dtype=torch.int64),
        }

    def fresh(**options):
        metric = Zimtohrli(distributed_available_fn=lambda: True, dist_sync_fn=gather, **options)
        metric.persistent(True)
        metric.load_state_dict(state(recipe["local"]))
        return metric

    def totals(metric):
        return {"sum": metric.sum_distance.item(), "total": metric.total.item()}

    metric = fresh()
    automatic = [metric.compute().item(), metric.compute().item()]

    metric = fresh(sync_on_compute=False)
    local_first = {"local": metric.compute().item()}
    metric.sync(dist_sync_fn=gather)
    local_first["synced"] = metric.compute().item()

    metric = fresh(sync_on_compute=False)
    metric.sync(dist_sync_fn=gather)
    synced_first = {"synced": [metric.compute().item(), metric.compute().item()], "unsync_error": None}
    try:
        metric.unsync()
    except Exception as exc:
        synced_first["unsync_error"] = type(exc).__name__
    synced_first["local"] = metric.compute().item()

    metric = fresh()
    # TorchMetrics clears the sum, then asks for the default count.
    metric._defaults["total"] = torch.tensor(0).as_subclass(_Interrupting)
    try:
        metric.reset()
        interrupted = False
    except KeyboardInterrupt:
        interrupted = True
    reset = {"interrupted": interrupted, **totals(metric)}

    metric = fresh()
    metric.sync(dist_sync_fn=gather)
    # TorchMetrics restores the sum, then the count.
    metric._cache = _InterruptingItems(metric._cache)
    try:
        metric.unsync()
        interrupted = False
    except KeyboardInterrupt:
        interrupted = True
    unsync = {"interrupted": interrupted, **totals(metric)}

    clip = torch.linspace(-0.5, 0.5, recipe["samples"])
    donor = fresh()
    donor.load_state_dict(state(recipe["other"]))
    changes = {
        "update": lambda metric: metric.update(clip, clip),
        "merge_state": lambda metric: metric.merge_state(donor),
        "load_state_dict": lambda metric: metric.load_state_dict(state(recipe["other"])),
    }
    while_synced = {}
    for name, change in changes.items():
        metric = fresh()
        metric.sync(dist_sync_fn=gather)
        try:
            change(metric)
            error = None
        except Exception as exc:
            error = type(exc).__name__
        metric.unsync()
        while_synced[name] = {"error": error, **totals(metric)}

    return {
        "automatic": automatic,
        "local_first": local_first,
        "synced_first": synced_first,
        "interrupted_reset": reset,
        "interrupted_unsync": unsync,
        "while_synced": while_synced,
    }


def observe_recipe(raw):
    return {
        "schema": "metric-sync-reset-observation-v1",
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
