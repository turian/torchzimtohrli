"""Observe torch.jit.trace of the public scorer, without verdicts.

The verifier's recipe on stdin supplies the signals and the changed estimates.
"""
import hashlib
import importlib.metadata
import json
import math
import platform
import struct
import sys
import warnings

import torch

import torchzimtohrli


def details(preds, target):
    return torchzimtohrli.zimtohrli_details(reference=target, degraded=preds).distance


# Releases before 0.9.4 have no zimtohrli_details, so we look it up only on use.
ENTRY_POINTS = {"zimtohrli": torchzimtohrli.zimtohrli, "zimtohrli_details": details}


def outcome(call, preds, target):
    try:
        value = call(preds, target).item()
    except Exception as exc:
        return {"error": type(exc).__name__, "kind": None, "value": None}
    kind = "nan" if math.isnan(value) else "inf" if math.isinf(value) else "finite"
    return {"error": None, "kind": kind, "value": value if kind == "finite" else None}


def observe(recipe):
    if recipe["schema"] != "jit-trace-recipe-v1":
        raise ValueError("unsupported jit-trace schema")
    target = torch.linspace(recipe["low"], recipe["high"], recipe["samples"])
    valid = target.flip(0)
    estimates = {"valid": valid}
    for case in recipe["cases"]:
        changed = valid * case.get("gain", 1.0)
        if "word" in case:
            changed[case["index"]] = struct.unpack(">f", bytes.fromhex(case["word"]))[0]
        estimates[case["id"]] = changed

    observed = {}
    for name in recipe["entry_points"]:
        call = ENTRY_POINTS[name]
        eager = {key: outcome(call, value, target) for key, value in estimates.items()}
        program, trace_error = None, None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                program = torch.jit.trace(call, (valid, target), check_trace=False)
        except Exception as exc:
            trace_error = {"type": type(exc).__name__, "message": str(exc)}
        traced = None
        if program is not None:
            traced = {key: outcome(program, value, target) for key, value in estimates.items()}
        observed[name] = {"eager": eager, "trace_error": trace_error, "traced": traced}
    return observed


def main():
    torch.set_num_threads(1)
    raw = sys.stdin.buffer.read()
    observed = observe(json.loads(raw))
    print(json.dumps(dict(
        schema="jit-trace-observation-v1",
        recipe_sha256=hashlib.sha256(raw).hexdigest(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        torchzimtohrli_version=importlib.metadata.version("torchzimtohrli"),
        observed=observed,
    ), allow_nan=False))


if __name__ == "__main__":
    main()
