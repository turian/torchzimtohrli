"""Observe gradients where the similarity rounds to one, without verdicts."""
import hashlib
import importlib.metadata
import json
import platform
import struct
import sys

import torch

from torchzimtohrli import _nsim, zimtohrli


def _value(x):
    return {"value": x, "bits": struct.pack(">d", x).hex(), "kind": "finite"}


def _cell(a, b):
    """The similarity of a one-cell spectrogram pair and its derivative in b."""
    reference = torch.tensor([[[a]]], dtype=torch.float32)
    estimate = torch.tensor([[[b]]], dtype=torch.float32, requires_grad=True)
    paths = torch.zeros((1, 1, 2), dtype=torch.long)
    lengths = torch.ones(1, dtype=torch.long)
    similarity = _nsim.nsim(reference, estimate, paths, lengths)
    (gradient,) = torch.autograd.grad(similarity.sum(), estimate)
    return {"similarity": _value(similarity.item()), "gradient": _value(gradient.item())}


def observe_recipe(raw):
    recipe = json.loads(raw)
    if recipe["schema"] != "audio-zero-gradient-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    reference, estimate = (torch.tensor(recipe[key], dtype=torch.float32) / recipe["scale"]
                           for key in ("reference", "estimate"))
    estimate.requires_grad_()
    score = zimtohrli(estimate, reference)
    (gradient,) = torch.autograd.grad(score, estimate)
    return {
        "schema": "audio-zero-gradient-observation-v1",
        "recipe_sha256": hashlib.sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchzimtohrli_version": importlib.metadata.version("torchzimtohrli"),
        "cells": [_cell(a, b) for a, b in recipe["cells"]],
        "score": _value(score.item()),
        "gradient": [_value(x) for x in gradient.tolist()],
    }


def main():
    torch.set_num_threads(1)
    print(json.dumps(observe_recipe(sys.stdin.buffer.read()), allow_nan=False))


if __name__ == "__main__":
    main()
