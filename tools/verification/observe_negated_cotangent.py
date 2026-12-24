"""Record the memory that the installed CUDA adjoint hands its kernels, on CPU, without verdicts.

Stand-in kernels replace the compiled ones. Like a launched kernel, they read a
tensor's memory and ignore a lazy negation mark. No kernel arithmetic runs.
"""

import contextlib
import ctypes
import hashlib
import json
import sys
from unittest.mock import patch

import torch
from torchzimtohrli import _cuda_fused

_BANDS = 128


def _memory(tensor):
    if not tensor.is_contiguous() or tensor.dtype != torch.float32:
        raise ValueError("a kernel needs contiguous float32 memory")
    return list((ctypes.c_float * tensor.numel()).from_address(tensor.data_ptr()))


def _adjoint(case):
    lanes, samples = case["lanes"], case["samples"]
    frames = (samples + 563) // 564
    read = {}

    def cotangent(values, shape, negated):
        tensor = torch.tensor(values, dtype=torch.float32).reshape(shape)
        return torch._neg_view(tensor) if negated else tensor

    def bank(*, grid, block, args):
        read["energy"] = _memory(args[1])
        args[2].zero_()

    def resonate(*, grid, block, args):
        # The bank stand-in left zeros, so this holds the drive's cotangent alone.
        read["drive"] = _memory(args[0])
        args[1].zero_()

    with (
        patch.object(torch.cuda, "device", lambda _: contextlib.nullcontext()),
        patch.object(_cuda_fused, "_kernels", lambda device, **kwargs: (resonate, bank)),
    ):
        _cuda_fused._frontend_adjoint(
            torch.zeros(lanes, samples),
            cotangent(case["drive"], (lanes, samples), case["negated"]),
            cotangent(case["energy"], (lanes, frames, _BANDS), case["negated"]),
        )
    return read


@torch.no_grad()
def observe(raw):
    recipe = json.loads(raw)
    return {
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "calls": [_adjoint(case) for case in recipe["cases"]],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    json.dump(observe(sys.stdin.buffer.read()), sys.stdout, allow_nan=False)
