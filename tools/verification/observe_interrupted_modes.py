"""Record the thread's modes after interrupted Zimtohrli metric calls, without verdicts.

We raise KeyboardInterrupt at every trace event in metric.py and torch's grad_mode.py while
the caller is inside torch.inference_mode, and catch it inside that block. We read the modes
there, again after the block, and again after dropping the traceback.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gc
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
    """Raise at event ``stop``. Return events seen, the exception and the modes in the block."""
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
        inside = (torch.is_inference_mode_enabled(), torch.is_grad_enabled())
    return seen[0], kept, inside


def _modes():
    """Return the modes and whether a new product of a parameter still has a gradient."""
    weight = torch.ones(2, requires_grad=True)
    return (
        torch.is_inference_mode_enabled(),
        torch.is_grad_enabled(),
        (weight * 2).sum().requires_grad,
    )


def _interrupt(invoke, stop):
    """Return the modes inside the caller's block, after it, then without the traceback."""
    _, kept, inside = _call(invoke, stop)
    call = "interrupted" if kept is not None else "swallowed"
    held = _modes()
    kept = None  # The traceback can hold the last reference to a mode guard.
    gc.collect(0)
    return (call, *inside, *held, *_modes())


def _isolated(function, *args):
    """Run in a new thread, so that a mode left behind cannot reach the next case."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(function, *args).result()


def _operation(invoke):
    _isolated(_call, invoke, 0)  # Warm up lazy imports before counting events.
    points = _isolated(_call, invoke, 0)[0]
    outcomes = Counter(_isolated(_interrupt, invoke, stop) for stop in range(1, points + 1))
    names = ("call", "inside_inference", "inside_grad", "inference", "grad", "requires_grad")
    released = ("released_inference", "released_grad", "released_requires_grad")
    return {
        "points": points,
        "outcomes": [
            dict(zip((*names, *released), key, strict=True), count=count)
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
