"""Observe supplied mono waves and individual alignment and arithmetic operations."""

import hashlib
import json
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from torchzimtohrli import _alignment, _filterbank, _nsim, zimtohrli


class _Operands(TorchDispatchMode):
    """Record the dtype at the operator boundary, before output rounding."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.exp.default, torch.ops.aten.sqrt.default):
            self.calls.append([str(func), str(args[0].dtype)])
        return func(*args, **(kwargs or {}))


def _tensor(values):
    return torch.tensor(values, dtype=torch.float32, device="cpu")


def _scores(group):
    # The public API takes predictions first. Rows index the reference.
    waves = _tensor(group)
    scores = [zimtohrli(waves, x.expand_as(waves)) for x in waves]
    reverse = zimtohrli(waves.flip(0), waves[0].expand_as(waves))
    return {
        "rows": torch.stack(scores).tolist(),
        "reverse_first": reverse.tolist(),
        "single": zimtohrli(waves[1], waves[0]).item(),
    }


@torch.no_grad()
def observe(raw):
    recipe = json.loads(raw)
    paths, lengths = _alignment.align(_tensor(recipe["reference"]), _tensor(recipe["estimate"]))
    if len(paths) != 1:
        raise ValueError("the recipe must supply one alignment lane")
    # We call the helpers ourselves, so these dtypes describe the helpers. They do
    # not show that the public scorer calls them.
    with _Operands() as operands:
        exp = _filterbank._exp_f32(_tensor(recipe["exp"]))
        root = _nsim._sqrt(_tensor(recipe["sqrt"]))
    summed = _nsim._trailing_sum(_tensor(recipe["values"]), recipe["width"], 0)
    return {
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "path": paths[0, : lengths[0]].tolist(),
        "calls": operands.calls,
        "exp": exp.tolist(),
        "sqrt": root.tolist(),
        "trailing": summed.tolist(),
        "scores": {name: _scores(group) for name, group in recipe["waves"].items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    json.dump(observe(sys.stdin.buffer.read()), sys.stdout, allow_nan=False)
