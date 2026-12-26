"""Observe compiled Jacobians that reach the score, without verdicts."""
import hashlib
import importlib.metadata
import json
import platform
import struct
import sys

import torch
from torch.func import jacrev

from torchzimtohrli import zimtohrli


def _encode(values):
    return [{"value": x, "bits": struct.pack(">d", x).hex(), "kind": "finite"}
            for x in values.detach().flatten().tolist()]


def _compiled(function):
    return torch.compile(function, backend="aot_eager")


def observe_recipe(raw):
    recipe = json.loads(raw)
    if recipe["schema"] != "compiled-jacobian-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    reference, degraded = (torch.tensor(recipe[key], dtype=torch.float32) / 32768
                           for key in ("reference", "degraded"))
    probe = torch.tensor(recipe["probe"], dtype=torch.float32)

    def score(x):
        return zimtohrli(x, reference)

    def distance(x):
        # The arithmetic after the score is what exposes PyTorch's fault.
        return recipe["offset"] - score(x)

    def square(a):
        return a**2

    torch._dynamo.reset()
    unrelated = _compiled(jacrev(square))
    before = unrelated(probe)
    refusal = compiled = None
    try:
        compiled = _encode(_compiled(jacrev(distance))(degraded))
    except RuntimeError as error:
        refusal = str(error)
    after = unrelated(probe)
    torch._dynamo.reset()
    restored = _compiled(jacrev(square))(probe)

    eager = jacrev(distance)(degraded)
    # Two scores along the eager Jacobian, so that the verifier can form its own slope.
    step = recipe["step"] * eager / eager.norm()
    return {
        "schema": "compiled-jacobian-observation-v2",
        "recipe_sha256": hashlib.sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchzimtohrli_version": importlib.metadata.version("torchzimtohrli"),
        "square_before": _encode(before),
        "compiled": compiled,
        "refusal": refusal,
        "eager": _encode(eager),
        "square_after": _encode(after),
        "square_restored": _encode(restored),
        "scores": _encode(torch.stack([score(degraded + step), score(degraded - step)])),
    }


def main():
    torch.set_num_threads(1)
    print(json.dumps(observe_recipe(sys.stdin.buffer.read()), allow_nan=False))


if __name__ == "__main__":
    main()
