"""Observe Zimtohrli metric state transitions for verifier-supplied checkpoint recipes.

This tool lives outside the installed torchzimtohrli package. It receives only
checkpoint and waveform inputs, executes the public Zimtohrli API, and prints
raw observed dtypes, scalar values, update deltas, merge_state outcomes, and
exception details as strict JSON without expectations or verdicts.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext, suppress
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import struct
import sys
from pathlib import Path
from typing import Any

RECIPE_SCHEMA = "metric-state-recipe-v1"
OBSERVATION_SCHEMA = "metric-state-observation-v1"

_CASE_KEYS = frozenset(
    ("name", "assign", "strict", "merge_into_fresh", "initial_state", "checkpoint", "update")
)
_SUPPORTED_DTYPE_NAMES = (
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "uint8",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint16",
    "uint32",
    "uint64",
    "bool",
)


def _loads_unique_json(raw: bytes) -> Any:
    def unique_pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key!r}")
            result[key] = value
        return result

    def reject_constant(name: str) -> Any:
        raise ValueError(f"bare {name} is not JSON; write it as a string")

    return json.loads(
        raw.decode("utf-8"), object_pairs_hook=unique_pairs, parse_constant=reject_constant
    )


def _sha256_f32_le(values: list[float]) -> str:
    packed = struct.pack(f"<{len(values)}f", *values)
    return hashlib.sha256(packed).hexdigest()


def _parse_scalar_value(value: Any) -> int | float | bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("nan", "inf", "+inf", "-inf"):
            return float(lowered)
    raise ValueError(f"unsupported scalar recipe value: {value!r}")


def _build_tensor(torch_mod: Any, spec: dict[str, Any]) -> Any:
    if not isinstance(spec, dict) or set(spec.keys()) != {"dtype", "value"}:
        raise ValueError(f"tensor spec must have exact keys 'dtype' and 'value': {spec!r}")
    dtype_name = spec["dtype"]
    if not isinstance(dtype_name, str) or dtype_name not in _SUPPORTED_DTYPE_NAMES:
        raise ValueError(f"unsupported tensor dtype: {dtype_name!r}")
    dtype = getattr(torch_mod, dtype_name, None)
    if dtype is None:
        raise ValueError(f"torch runtime does not expose dtype {dtype_name!r}")
    scalar = _parse_scalar_value(spec["value"])
    return torch_mod.tensor(scalar, dtype=dtype)


def _build_state_dict(torch_mod: Any, raw_state: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw_state, dict) or not raw_state:
        raise ValueError("state mapping must be a non-empty JSON object")
    return {key: _build_tensor(torch_mod, spec) for key, spec in raw_state.items()}


def _snapshot_float_value(raw: float) -> dict[str, Any]:
    finite = math.isfinite(raw)
    return {
        "is_finite": finite,
        "value": raw if finite else None,
        "decimal": repr(raw),
        "hex": raw.hex(),
        "f64_bits_hex": struct.pack(">d", raw).hex(),
    }


def _snapshot_scalar(tensor: Any, torch_mod: Any) -> dict[str, Any]:
    detached = tensor.detach()
    shape = list(detached.shape)
    if detached.is_floating_point():
        raw = float(detached.to(dtype=torch_mod.float64).item())
        return {
            "dtype": str(detached.dtype),
            "shape": shape,
            "is_integer": False,
            **_snapshot_float_value(raw),
        }
    if detached.dtype == torch_mod.bool:
        raw_bool = bool(detached.item())
        return {
            "dtype": str(detached.dtype),
            "shape": shape,
            "is_integer": False,
            "is_finite": True,
            "value": raw_bool,
            "decimal": str(raw_bool),
            "hex": None,
            "f64_bits_hex": None,
        }
    raw_int = int(detached.item())
    return {
        "dtype": str(detached.dtype),
        "shape": shape,
        "is_integer": True,
        "is_finite": True,
        "value": raw_int,
        "decimal": str(raw_int),
        "hex": None,
        "f64_bits_hex": None,
    }


def _snapshot_metric(metric: Any, torch_mod: Any) -> dict[str, Any]:
    return {
        "metric_dtype": str(metric.dtype),
        "sum_distance": _snapshot_scalar(metric.sum_distance, torch_mod),
        "total": _snapshot_scalar(metric.total, torch_mod),
    }


def _observe_case(case: dict[str, Any], torch_mod: Any, zimtohrli_cls: Any) -> dict[str, Any]:
    if not isinstance(case, dict):
        raise ValueError("each case must be a JSON object")
    unknown = sorted(set(case) - _CASE_KEYS)
    if unknown:
        raise ValueError(f"unknown case keys: {unknown}")
    name = case.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("each case must have a non-empty string 'name'")
    assign = case.get("assign", False)
    strict = case.get("strict", True)
    merge_into_fresh = case.get("merge_into_fresh", True)
    if not isinstance(assign, bool) or not isinstance(strict, bool) or not isinstance(merge_into_fresh, bool):
        raise ValueError(f"case {name!r}: 'assign', 'strict', and 'merge_into_fresh' must be booleans")

    update_spec = case.get("update")
    sample_rate = 48_000
    if update_spec is not None:
        if not isinstance(update_spec, dict):
            raise ValueError(f"case {name!r}: 'update' must be an object or null")
        sr = update_spec.get("sample_rate", 48_000)
        if type(sr) is not int or sr <= 0:
            raise ValueError(f"case {name!r}: 'sample_rate' must be a positive integer")
        sample_rate = sr

    metric = zimtohrli_cls(fs=sample_rate)
    metric.persistent(True)

    initial_state_spec = case.get("initial_state")
    if initial_state_spec is not None:
        initial_state = _build_state_dict(torch_mod, initial_state_spec)
        metric.load_state_dict(initial_state, strict=True, assign=False)

    before_load = _snapshot_metric(metric, torch_mod)

    checkpoint_spec = case.get("checkpoint")
    checkpoint = _build_state_dict(torch_mod, checkpoint_spec)
    load_record: dict[str, Any]
    try:
        incompatible = metric.load_state_dict(checkpoint, strict=strict, assign=assign)
    except Exception as exc:
        load_record = {
            "rejected": True,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "missing_keys": None,
            "unexpected_keys": None,
        }
    else:
        load_record = {
            "rejected": False,
            "error_type": None,
            "error_message": None,
            "missing_keys": list(incompatible.missing_keys),
            "unexpected_keys": list(incompatible.unexpected_keys),
        }

    after_load = _snapshot_metric(metric, torch_mod)
    after_load_sum_f64 = float(metric.sum_distance.detach().to(dtype=torch_mod.float64).item())
    after_load_total_num = (
        float(metric.total.detach().to(dtype=torch_mod.float64).item())
        if metric.total.is_floating_point()
        else int(metric.total.detach().item())
    )

    update_record: dict[str, Any] | None = None
    if update_spec is not None:
        ref_list = update_spec.get("reference")
        est_list = update_spec.get("estimate")
        if (
            not isinstance(ref_list, list)
            or not isinstance(est_list, list)
            or not ref_list
            or len(ref_list) != len(est_list)
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in ref_list)
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in est_list)
        ):
            raise ValueError(f"case {name!r}: 'reference' and 'estimate' must be equal-length numeric arrays")
        reference = torch_mod.tensor(ref_list, dtype=torch_mod.float32)
        estimate = torch_mod.tensor(est_list, dtype=torch_mod.float32)
        ref_sha256 = _sha256_f32_le(reference.tolist())
        est_sha256 = _sha256_f32_le(estimate.tolist())
        try:
            metric.update(estimate, reference)
        except Exception as exc:
            update_record = {
                "executed": True,
                "rejected": True,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "sample_rate": sample_rate,
                "reference_sha256": ref_sha256,
                "estimate_sha256": est_sha256,
                "after_update": _snapshot_metric(metric, torch_mod),
                "delta_sum_distance": None,
                "delta_total": None,
            }
        else:
            after_update = _snapshot_metric(metric, torch_mod)
            after_update_sum_f64 = float(metric.sum_distance.detach().to(dtype=torch_mod.float64).item())
            delta_sum = _snapshot_float_value(after_update_sum_f64 - after_load_sum_f64)
            if metric.total.is_floating_point() or isinstance(after_load_total_num, float):
                after_update_total_f64 = float(metric.total.detach().to(dtype=torch_mod.float64).item())
                delta_total_raw = after_update_total_f64 - float(after_load_total_num)
                delta_total: int | float | None = delta_total_raw if math.isfinite(delta_total_raw) else None
            else:
                delta_total = int(metric.total.detach().item()) - int(after_load_total_num)
            update_record = {
                "executed": True,
                "rejected": False,
                "error_type": None,
                "error_message": None,
                "sample_rate": sample_rate,
                "reference_sha256": ref_sha256,
                "estimate_sha256": est_sha256,
                "after_update": after_update,
                "delta_sum_distance": delta_sum,
                "delta_total": delta_total,
            }

    merge_record: dict[str, Any] | None = None
    if merge_into_fresh:
        receiver = zimtohrli_cls(fs=sample_rate)
        try:
            receiver.merge_state(metric)
        except Exception as exc:
            merge_record = {
                "executed": True,
                "succeeded": False,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "receiver": _snapshot_metric(receiver, torch_mod),
            }
        else:
            merge_record = {
                "executed": True,
                "succeeded": True,
                "error_type": None,
                "error_message": None,
                "receiver": _snapshot_metric(receiver, torch_mod),
            }

    return {
        "name": name,
        "before_load": before_load,
        "load": load_record,
        "after_load": after_load,
        "update": update_record,
        "merge_state": merge_record,
    }


def observe_recipe_bytes(raw_recipe: bytes) -> dict[str, Any]:
    """Execute a raw JSON recipe and return raw observations without verdicts."""
    recipe_sha256 = hashlib.sha256(raw_recipe).hexdigest()
    recipe = _loads_unique_json(raw_recipe)
    if not isinstance(recipe, dict) or recipe.get("schema") != RECIPE_SCHEMA:
        raise ValueError(f"expected recipe schema {RECIPE_SCHEMA!r}")
    cases = recipe.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("recipe 'cases' must be a non-empty array")

    import torch
    from torchzimtohrli import Zimtohrli
    import torchzimtohrli.metric as metric_module

    metric_file = Path(metric_module.__file__).resolve()
    return {
        "schema": OBSERVATION_SCHEMA,
        "recipe_sha256": recipe_sha256,
        # Names the observer that produced this output.
        "observer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "torchzimtohrli_version": importlib.metadata.version("torchzimtohrli"),
        "torch_version": str(torch.__version__),
        "torchmetrics_version": importlib.metadata.version("torchmetrics"),
        "python_version": platform.python_version(),
        "metric_module_sha256": hashlib.sha256(metric_file.read_bytes()).hexdigest(),
        "cases": [_observe_case(case, torch, Zimtohrli) for case in cases],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recipe",
        required=True,
        help="Path to the metric-state-recipe-v1 JSON file, or '-' to read from stdin.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path for the metric-state-observation-v1 JSON (defaults to stdout).",
    )
    args = parser.parse_args(argv)
    if args.output is not None and args.recipe != "-":
        with suppress(OSError):
            if os.path.samefile(args.recipe, args.output):
                parser.error("--output is the recipe file")
    # Read the recipe first, because the shell may have opened the output file as our input.
    try:
        raw_recipe = sys.stdin.buffer.read() if args.recipe == "-" else Path(args.recipe).read_bytes()
    except BaseException:
        # A run that fails must not leave an older output as its result.
        if args.output is not None:
            args.output.write_text("", encoding="utf-8")
        raise
    # Opening empties an older output too. We open once, because the reader of a pipe leaves when we close it.
    with nullcontext(sys.stdout) if args.output is None else args.output.open("w", encoding="utf-8") as stream:
        observation = observe_recipe_bytes(raw_recipe)
        print(json.dumps(observation, allow_nan=False, separators=(",", ":")), file=stream)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
