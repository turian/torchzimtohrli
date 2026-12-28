# SPDX-License-Identifier: Apache-2.0
"""Run the two sample loops in C on a CPU when nothing records the operations.

The wheel holds one small library per system. We load the one for this system and
keep the PyTorch loops where there is none. Both give the same bits: _cpu_loops.c has
the same operations in the same order, and we choose its rounding to match PyTorch's.
"""

import ctypes
from functools import cache
from pathlib import Path
import platform
import sys
from typing import NamedTuple

import torch
from torch import Tensor

# Private PyTorch helpers that count active modes. If a release drops one, we keep the PyTorch loops.
_dispatch_modes = getattr(torch._C, "_len_torch_dispatch_stack", lambda: 1)
_function_modes = getattr(torch._C, "_len_torch_function_stack", lambda: 1)

# With this ending, Python does not take them for extension modules.
LIBRARIES = {
    ("linux", "x86_64"): "_cpu_loops-linux-x86_64.bin",
    ("linux", "aarch64"): "_cpu_loops-linux-aarch64.bin",
    ("darwin", "arm64"): "_cpu_loops-macos-arm64.bin",
    ("win32", "AMD64"): "_cpu_loops-windows-x86_64.bin",
}


def _pointer(tensor: Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


class _Loops(NamedTuple):
    resonator: "ctypes._CFuncPtr"
    filterbank: "ctypes._CFuncPtr"

    def resonate(self, excitation: Tensor, feedback: tuple[float, float], x: Tensor, y: Tensor):
        """Return the first accumulator after each sample, and both final states."""
        excitation, out = excitation.contiguous(), torch.empty(excitation.shape, dtype=torch.float32, device="cpu")
        state = torch.stack((x, y), dim=1).contiguous()
        for lane in range(excitation.shape[0]):
            self.resonator(_pointer(excitation[lane]), excitation.shape[1], *feedback,
                           _pointer(state[lane]), _pointer(out[lane]))
        return out, state[:, 0], state[:, 1]

    def bank(self, drive: Tensor, block: int, coefficients: tuple[Tensor, ...]) -> Tensor:
        """Return the [lane, frame, band] energies of a [lane, sample] drive."""
        lanes, samples = drive.shape
        drive, coefficients = drive.contiguous(), [c.contiguous() for c in coefficients]
        out = torch.empty((lanes, -(-samples // block), 128), dtype=torch.float32, device="cpu")
        for lane in range(lanes):
            self.filterbank(_pointer(drive[lane]), samples, *map(_pointer, coefficients), _pointer(out[lane]))
        return out


def _matches_addcmul(muladd) -> bool:
    """Whether a C function rounds a + x * y as torch.addcmul does on this processor."""
    # About half of these triples round differently in one step and in two.
    x = torch.arange(1, 257, dtype=torch.float32, device="cpu") / 257
    a, y = x.flip(0) / 3, x.sqrt()
    out = torch.empty_like(x)
    muladd(_pointer(a), _pointer(x), _pointer(y), len(x), _pointer(out))
    return torch.equal(out, torch.addcmul(a, x, y))


@cache
def _load() -> _Loops | None:
    name = LIBRARIES.get((sys.platform, platform.machine()))
    if name is None:
        return None
    try:
        library = ctypes.CDLL(str(Path(__file__).with_name(name)))
    except OSError:
        return None
    pointer, count = ctypes.c_void_p, ctypes.c_longlong
    library.resonate.argtypes = [pointer, count, ctypes.c_float, ctypes.c_float, pointer, pointer]
    roundings = ["two_roundings"]
    # On x86-64 the fused loop needs AVX2 and FMA. PyTorch reports AVX2 or better only where both work.
    if platform.machine() not in ("x86_64", "AMD64") or torch.backends.cpu.get_cpu_capability().startswith("AVX"):
        roundings.append("one_rounding")
    for rounding in roundings:
        muladd, bank = getattr(library, f"muladd_{rounding}"), getattr(library, f"bank_{rounding}")
        muladd.argtypes = [pointer, pointer, pointer, count, pointer]
        bank.argtypes = [pointer, count, *[pointer] * 7]
        library.resonate.restype = muladd.restype = bank.restype = None
        if _matches_addcmul(muladd):
            return _Loops(library.resonate, bank)
    return None


def loops_for(tensor: Tensor) -> _Loops | None:
    """The C loops, if nothing can see that we do not run PyTorch operations on this tensor."""
    if (
        type(tensor) is not Tensor
        or tensor.device.type != "cpu"
        or tensor.dtype != torch.float32
        or (tensor.requires_grad and torch.is_grad_enabled())
    ):
        return None
    from ._resonator import _transforms_active

    if (
        _transforms_active()
        or _dispatch_modes()
        or _function_modes()
        or torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
    ):
        return None
    return _load()
