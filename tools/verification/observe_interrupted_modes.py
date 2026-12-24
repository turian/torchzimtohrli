"""Record the thread's modes after interrupted Zimtohrli metric calls, without verdicts.

We raise KeyboardInterrupt at every trace event in the listed files while the caller is
inside torch.inference_mode, and catch it outside the caller's block.
"""

import hashlib
import json
import sys
from pathlib import Path

import torch
from torch.autograd import grad_mode
from torchzimtohrli import Zimtohrli, metric as metric_module

_FILES = {metric_module.__file__, grad_mode.__file__}


def _tracer(stop, seen):
    def trace(frame, event, arg):
        if frame.f_code.co_filename not in _FILES:
            return None
        frame.f_trace_opcodes = False
        seen[0] += 1
        if seen[0] == stop:
            raise KeyboardInterrupt
        return trace

    return trace


def _call(invoke, stop):
    """Return the trace events seen and the exception raised at event ``stop``."""
    metric = Zimtohrli()
    seen, kept = [0], None
    with torch.inference_mode():
        sys.settrace(_tracer(stop, seen))
        try:
            invoke(metric)
        except KeyboardInterrupt as error:
            kept = error
        finally:
            sys.settrace(None)
    return seen[0], kept


def _after():
    """Return the modes and whether a new product of a parameter still has a gradient."""
    weight = torch.ones(2, requires_grad=True)
    return (
        torch.is_inference_mode_enabled(),
        torch.is_grad_enabled(),
        (weight * 2).sum().requires_grad,
    )


def _operation(invoke):
    _call(invoke, 0)  # Warm up lazy imports before counting events.
    points = _call(invoke, 0)[0]
    outcomes = {}
    for stop in range(1, points + 1):
        kept = _call(invoke, stop)[1]
        key = ("interrupted" if kept is not None else "swallowed", *_after())
        outcomes[key] = outcomes.get(key, 0) + 1
        kept = None  # The traceback can hold the last reference to a mode guard.
        if _after() != (False, True, True):
            raise RuntimeError("releasing the traceback did not restore the modes")
    return {
        "points": points,
        "outcomes": [
            dict(
                zip(("call", "inference", "grad", "requires_grad"), key, strict=True),
                count=count,
            )
            for key, count in sorted(outcomes.items())
        ],
    }


def observe(raw):
    recipe = json.loads(raw)
    preds, target = (torch.tensor(recipe[k], dtype=torch.float32) for k in ("preds", "target"))
    operations = {
        "update": lambda metric: metric.update(preds, target),
        "reset": lambda metric: metric.reset(),
        "construct": lambda metric: Zimtohrli(),
    }
    return {
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "metric_sha256": hashlib.sha256(Path(metric_module.__file__).read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "operations": {name: _operation(operations[name]) for name in recipe["operations"]},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    json.dump(observe(sys.stdin.buffer.read()), sys.stdout, allow_nan=False, separators=(",", ":"))
