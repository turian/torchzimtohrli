"""CPU forward scoring through a compiled prototype of the Python-loop stages.

This is a measurement tool, not a package backend. It needs a C++17 compiler
(the CXX environment variable, default g++) and compiles cpu_kernel.cc for the
host CPU into a fresh temporary directory on first use. Perceptual mapping,
scaling and NSIM remain the package's own PyTorch operations, except NSIM's
prefix sums.
"""

import ctypes
import os
import subprocess
import tempfile
from functools import cache
from pathlib import Path
from unittest import mock

import torch
from torch import Tensor

from torchzimtohrli import _alignment, _filterbank, _nsim, _resonator
from torchzimtohrli._perceptual import perceptual, scale_pair

FLAGS = ("-std=c++17", "-O3", "-march=native", "-ffp-contract=off", "-fPIC", "-shared", "-pthread")


@cache
def _library() -> ctypes.CDLL:
    source = Path(__file__).with_name("cpu_kernel.cc")
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "cpu_kernel.so"
        subprocess.run(
            [os.environ.get("CXX", "g++"), *FLAGS, "-static-libstdc++", str(source), "-o", str(target)],
            check=True,
        )
        # The mapping outlives the directory.
        library = ctypes.CDLL(str(target))
    integer, pointer, flag = ctypes.c_int64, ctypes.c_void_p, ctypes.c_int
    real, wide = ctypes.c_float, ctypes.c_double
    library.zt_drive.argtypes = [pointer, pointer, real, real, integer, integer, pointer, flag]
    library.zt_energy.argtypes = [pointer] * 7 + [integer, integer, pointer, flag, flag]
    library.zt_align.argtypes = [
        pointer, pointer, integer, integer, integer, integer, wide, wide, integer,
        pointer, pointer, flag,
    ]
    library.zt_trailing.argtypes = [
        pointer, integer, integer, integer, flag, integer, pointer, flag,
    ]
    return library


def trailing_sum(values: Tensor, width: int, dim: int) -> Tensor:
    """Match torchzimtohrli._nsim._trailing_sum for CPU float32 [lanes, steps, bins]."""
    values = values.contiguous()
    lanes, steps, bins = values.shape
    out = torch.empty_like(values)
    _library().zt_trailing(
        values.data_ptr(), lanes, steps, bins, dim % 3, width,
        out.data_ptr(), torch.get_num_threads(),
    )
    return out


def drive(waveforms: Tensor) -> Tensor:
    """Match torchzimtohrli._resonator.drive for CPU float32 [lanes, samples]."""
    waveforms = waveforms.detach().contiguous()
    lanes, samples = waveforms.shape
    kernels = torch.tensor((_resonator._RESONATOR, _resonator._LINEAR), dtype=torch.float32)
    out = waveforms.new_empty((lanes, samples))
    _library().zt_drive(
        waveforms.data_ptr(), kernels.data_ptr(), _resonator._MUL0, _resonator._MUL1,
        lanes, samples, out.data_ptr(), torch.get_num_threads(),
    )
    return out


def frame_energy(signal: Tensor) -> Tensor:
    """Match torchzimtohrli._filterbank.frame_energy for CPU float32 drive."""
    signal = signal.detach().contiguous()
    lanes, samples = signal.shape
    block = _filterbank._BLOCK
    coefficients = [c.contiguous() for c in _filterbank._coefficients(signal.device)]
    out = signal.new_empty((lanes, (samples + block - 1) // block, 128))
    _library().zt_energy(
        signal.data_ptr(), *(c.data_ptr() for c in coefficients),
        lanes, samples, out.data_ptr(), torch.backends.cpu.get_cpu_capability() != "DEFAULT",
        torch.get_num_threads(),
    )
    return out


def align(reference: Tensor, estimate: Tensor) -> tuple[Tensor, Tensor]:
    """Match torchzimtohrli._alignment.align for CPU float32 spectrograms."""
    _alignment._check(reference, estimate)
    reference, estimate = reference.detach().contiguous(), estimate.detach().contiguous()
    lanes, rows, bins = reference.shape
    cols = estimate.shape[1]
    if bins % 4:
        raise ValueError("the prototype needs a multiple of four bins")
    capacity = _alignment._capacity(rows, cols)
    paths = torch.zeros((lanes, capacity, 2), dtype=torch.long)
    lengths = torch.ones(lanes, dtype=torch.long)
    _library().zt_align(
        reference.data_ptr(), estimate.data_ptr(), lanes, rows, cols, bins,
        _alignment._POWER, _alignment._DISCOUNT, capacity,
        paths.data_ptr(), lengths.data_ptr(), torch.get_num_threads(),
    )
    return paths, lengths


@torch.inference_mode()
def distances(reference: Tensor, estimate: Tensor) -> Tensor:
    """Return one distance per lane for matched CPU float32 [lanes, samples] at 48 kHz.

    Inputs are not validated. Use the package's public API for untrusted values.
    """
    combined = torch.cat((reference, estimate))
    samples = combined.shape[1]
    a, b = perceptual(frame_energy(drive(combined)), samples).chunk(2)
    a, b = scale_pair(a, b)
    paths, lengths = align(a, b)
    # Swap the per-frame Python prefix loop for the compiled one. Not thread safe.
    with mock.patch.object(_nsim, "_trailing_sum", trailing_sum):
        result = 1 - _nsim.nsim(a, b, paths, lengths)
    if not torch.isfinite(result).all():
        raise FloatingPointError("nonfinite channel distance")
    return result
