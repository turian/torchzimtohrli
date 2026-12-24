"""Record torch.compile applied to each public scoring function itself, without verdicts."""

import hashlib
import json
import sys
from pathlib import Path

import torch
import torchzimtohrli
from torchzimtohrli import _api


def _entry_points(reference, estimate):
    return {
        "zimtohrli": (torchzimtohrli.zimtohrli, (estimate, reference), {}),
        "zimtohrli_details": (
            torchzimtohrli.zimtohrli_details,
            (),
            {"reference": reference, "degraded": estimate},
        ),
        "distance": (_api.distance, (reference, estimate), {}),
        "distance_batch": (_api.distance_batch, (reference[None, None], estimate[None, None]), {}),
    }


def _outcome(call):
    try:
        out = call()
    except Exception as error:  # The verifier judges which refusals are right.
        return {"error": type(error).__name__}
    out = getattr(out, "distance", out)
    return {"values": [str(x) for x in out.detach().flatten().tolist()]}


def _case(name, waveforms, dynamic):
    reference, estimate = (torch.tensor(x, dtype=torch.float32) for x in waveforms)
    fn, args, kwargs = _entry_points(reference, estimate)[name]
    graphs = []

    def backend(graph_module, example_inputs):
        graphs.append(graph_module)
        return graph_module.forward

    eager = _outcome(lambda: fn(*args, **kwargs))
    torch._dynamo.reset()
    compiled = _outcome(
        lambda: torch.compile(fn, backend=backend, dynamic=dynamic)(*args, **kwargs)
    )
    return {"dynamic": dynamic, "eager": eager, "compiled": compiled, "graphs": len(graphs)}


def observe(raw):
    recipe = json.loads(raw)
    reference = recipe["reference"]
    estimates = {
        "valid": recipe["estimate"],
        "out_of_range": [recipe["out_of_range"], *recipe["estimate"][1:]],
        "not_finite": [float("nan"), *recipe["estimate"][1:]],
    }
    return {
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "api_sha256": hashlib.sha256(Path(_api.__file__).read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "cases": [
            {"entry": name, "input": label, **_case(name, (reference, estimate), dynamic)}
            for name in recipe["entry_points"]
            for label, estimate in estimates.items()
            for dynamic in (False, True)
        ],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    json.dump(observe(sys.stdin.buffer.read()), sys.stdout, allow_nan=False, separators=(",", ":"))
