"""Observe installed Zimtohrli state transitions from metric-state-recipe-v2 inputs."""

import hashlib
import importlib.metadata
import json
import math
import platform
import struct
import sys
from pathlib import Path

import torch
from torchmetrics import MetricCollection

from torchzimtohrli import Zimtohrli
import torchzimtohrli.metric as metric_module

_DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int32": torch.int32,
    "int64": torch.int64,
}


def tensor(spec):
    dtype = _DTYPES[spec["dtype"]]
    value = spec["value"]
    if isinstance(value, str):
        value = float(value)
    result = torch.tensor(value, dtype=dtype)
    if "shape" in spec:
        result = result.reshape(spec["shape"])
    return result


def state(spec):
    return {name: tensor(value) for name, value in spec.items()}


def seeded(spec):
    metric = Zimtohrli()
    metric.sum_distance = tensor(spec["sum_distance"])
    metric.total = tensor(spec["total"])
    metric._update_count = spec["update_count"]
    if spec.get("populate_compute_cache"):
        metric.compute()
    return metric


def scalar(t):
    x = t.item()
    floating = t.is_floating_point()
    return {
        "dtype": str(t.dtype),
        "shape": list(t.shape),
        "is_integer": not floating,
        "is_finite": math.isfinite(x),
        "value": x if math.isfinite(x) else None,
        "decimal": repr(x),
        "hex": x.hex() if floating else None,
        "f64_bits_hex": struct.pack(">d", x).hex() if floating else None,
    }


def compute(t):
    x = t.item() if t is not None else None
    finite = x is not None and math.isfinite(x)
    return {
        "present": t is not None,
        "is_nan": x is not None and math.isnan(x),
        "is_finite": finite,
        "is_pos_inf": x == math.inf,
        "is_neg_inf": x == -math.inf,
        "value": x if finite else None,
        "f64_bits_hex": struct.pack(">d", x).hex() if finite else None,
    }


def totals(metric):
    return dict(metric_dtype=str(metric.dtype), sum_distance=scalar(metric.sum_distance),
                total=scalar(metric.total))


def snapshot(metric):
    return dict(**totals(metric), update_count=metric._update_count,
                cached_compute=compute(metric._computed))


def attempt(call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except Exception as exc:
        return dict(rejected=True, error_type=type(exc).__name__, error_message=str(exc))
    return dict(rejected=False, error_type=None, error_message=None)


def merge(metric, incoming):
    # Construct inputs outside attempt(). Only the actual merge may record an error.
    spec = incoming["sum_distance"]
    count = incoming["total"]
    total = count["value"] if count["kind"] == "python_int" else tensor(count)

    def apply(value):
        return attempt(metric.merge_state, {"sum_distance": value, "total": total})

    kind = spec["kind"]
    if kind == "python_float":
        return apply(spec["value"])
    if kind == "forward_ad_dual":
        dtype = _DTYPES[spec["dtype"]]
        with torch.autograd.forward_ad.dual_level():
            return apply(torch.autograd.forward_ad.make_dual(
                torch.tensor(spec["primal"], dtype=dtype), torch.tensor(spec["tangent"], dtype=dtype)
            ))
    value = tensor(spec)
    if kind == "functorch_vmap":
        outcomes = []

        def transform(wrapped):
            outcomes.append(apply(wrapped))
            return wrapped

        torch.vmap(transform)(value.reshape(1))
        outcome, = outcomes
        return outcome
    if kind == "requires_grad_tensor":
        value.requires_grad_()
    elif kind == "sparse_coo":
        value = value.to_sparse()
    elif kind == "nested_tensor":
        value = torch.nested.nested_tensor([value], dtype=value.dtype)
    elif kind != "tensor":
        raise ValueError(kind)
    return apply(value)


def merge_cases(spec):
    rows = []
    for case in spec["cases"]:
        metric = seeded(spec["prior_state"])
        before = snapshot(metric)
        outcome = merge(metric, case["incoming"])
        rows.append(dict(name=case["name"], before=before, merge=outcome, after=snapshot(metric)))
    return rows


def load_case(prior, checkpoint, *, strict=True, buffer=None):
    metric = seeded(prior)
    metric.persistent(True)
    if buffer is not None:
        metric.register_buffer(buffer, torch.zeros(()))
    before = snapshot(metric)
    result = attempt(metric.load_state_dict, state(checkpoint), strict=strict)
    return dict(before=before, load=result, after=snapshot(metric))


def strict_loads(spec):
    prior = spec["prior_state"]
    return dict(
        unexpected_key=load_case(prior, spec["unexpected_key_checkpoint"]),
        missing_key=load_case(prior, spec["missing_key_checkpoint"]),
    )


def accumulation(spec, mono):
    update = spec["int64_max_update_overflow"]
    waveforms = tuple(t[:update["update_waveforms"], 0] for t in mono)
    rows = {}
    for key, method in (("int64_max_update_overflow", "update"), ("int64_max_forward_overflow", "forward")):
        metric = seeded(update["prior_state"])
        before = snapshot(metric)
        op = attempt(metric.update if method == "update" else metric, *waveforms)
        rows[key] = dict(before=before, operation=op, after=snapshot(metric))

    doubling = spec["self_merge_63x_doubling_overflow"]
    metric = seeded(doubling["seed_state"])
    successes = 0
    for _ in range(doubling["doublings"] - 1):
        metric.merge_state(metric)
        successes += 1
    if doubling["populate_compute_cache_before_last_merge"]:
        metric.compute()
    before = snapshot(metric)
    op = attempt(metric.merge_state, metric)
    rows["self_merge_63x_doubling_overflow"] = dict(
        successful_doublings=successes, before_63rd=before, merge_63rd=op, after_63rd=snapshot(metric)
    )

    overflow = spec["float64_sum_overflow"]
    metric = seeded(overflow["prior_state"])
    before = snapshot(metric)
    op = attempt(metric.merge_state, {
        "sum_distance": torch.tensor(overflow["incoming_sum_distance"], dtype=torch.float64),
        "total": torch.tensor(overflow["incoming_total"], dtype=torch.int64),
    })
    rows["float64_sum_overflow"] = dict(before=before, operation=op, after=snapshot(metric))

    empty = spec["inconsistent_positive_sum_zero_total"]
    if empty["compute_order"] != "fresh_instance_per_operation_snapshot_before_compute":
        raise ValueError("unsupported empty-state recipe")
    prior = empty["prior_state"]
    metric = seeded(prior)
    row = dict(before=snapshot(metric), empty_compute=compute(metric.compute()))
    for name in ("load", "merge"):
        metric = seeded(prior)
        call = metric.load_state_dict if name == "load" else metric.merge_state
        row[name + "_inconsistent"] = attempt(call, state(empty["invalid_state"]))
        row["after_" + name] = snapshot(metric)
        row["compute_after_" + name] = compute(metric.compute())
    rows["inconsistent_positive_sum_zero_total"] = row
    return rows


def waveforms(spec):
    n = spec["mono_batch_shape"][-1]
    base = torch.linspace(-0.75, 0.75, n)
    alt = torch.tensor([0.8, -0.8, 0.4, -0.4] * (n // 4))
    zero = torch.zeros_like(base)
    mono = torch.stack([zero, zero])[:, None, :], torch.stack([alt, base])[:, None, :]
    stereo = (torch.stack([base.roll(17), zero, alt * 0.5, zero]).reshape(2, 2, n),
              torch.stack([base, alt, alt, base]).reshape(2, 2, n))
    return mono, stereo


def collection(spec, batches, groups):
    def members():
        return {key: Zimtohrli(**params) for key, params in spec["members"].items()}

    standalone = members()
    metrics = MetricCollection(members(), compute_groups=groups)
    for preds, target in batches:
        for metric in standalone.values():
            metric.update(preds, target)
        metrics.update(preds, target)
    out = metrics.compute()
    return dict(
        compute_groups=groups,
        compute_group_count=len(metrics.compute_groups),
        mono_batch_shape=list(batches[0][0].shape),
        stereo_batch_shape=list(batches[1][0].shape),
        standalone={k: dict(**totals(m), compute=compute(m.compute())) for k, m in standalone.items()},
        collection={k: dict(**totals(metrics[k]), compute=compute(out[k])) for k in standalone},
    )


def main():
    torch.set_num_threads(1)
    raw = sys.stdin.buffer.read()
    recipe = json.loads(raw)
    if recipe["schema"] != "metric-state-recipe-v2":
        raise ValueError("unsupported metric-state schema")
    spec = recipe["metric_collection_grouping"]
    batches = waveforms(spec)
    observation = dict(
        schema="metric-state-observation-v2",
        recipe_sha256=hashlib.sha256(raw).hexdigest(),
        torchzimtohrli_version=importlib.metadata.version("torchzimtohrli"),
        torch_version=str(torch.__version__),
        torchmetrics_version=importlib.metadata.version("torchmetrics"),
        python_version=platform.python_version(),
        metric_module_sha256=hashlib.sha256(Path(metric_module.__file__).read_bytes()).hexdigest(),
        merge_state_validation=merge_cases(recipe["merge_state_validation"]),
        checked_accumulation=accumulation(recipe["checked_accumulation"], batches[0]),
        strict_load_atomicity=strict_loads(recipe["strict_load_atomicity"]),
        metric_collection_grouping=collection(spec, batches, spec["compute_groups"]),
        grouped_collection=collection(spec, batches, spec["grouped_control"]),
    )
    print(json.dumps(observation, allow_nan=False))


if __name__ == "__main__":
    main()
