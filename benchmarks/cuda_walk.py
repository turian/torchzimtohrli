# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from google/zimtohrli bca3c9c, cpp/zimt/zimtohrli.cc.
"""Experimental CUDA prefix recurrence and forward walk, one block per lane.

We separately time supplied local costs and resident synthetic frames. The
frame experiment includes allocating and filling the binary64 local grid.
Neither experiment measures the waveform scorer.
"""

import argparse
import json
import statistics
import time
from functools import cache

import torch

from torchzimtohrli._alignment import align, alignment_trace

from .alignment_deltas import delta_pass
from .compact_alignment import _capacity, compact
from .measure import cuda_runtime_version, nvidia_driver

_MAX_FRAMES = (816_000 + 563) // 564
_SOURCE = r"""
extern "C" __global__ void walk(const double* local, long long* path, long long* length,
                                double* audit, int rows, int cols, int save) {
    __shared__ double ring[3][MAX_FRAMES];
    int lane = blockIdx.x, t = threadIdx.x;
    int i = 0, j = 0, count = 1;
    for (int k = 0; k < rows + cols - 1; ++k) {
        double* current = ring[k % 3];
        const double* prev = ring[(k + 2) % 3];
        const double* older = ring[(k + 1) % 3];
        for (int r = t; r < rows; r += blockDim.x) {
            int c = k - r, index = (lane * rows + r) * cols + c;
            double value = k == 0 && r == 0 ? 0.0 : 1.7976931348623157e308;
            if (r > 0 && c > 0 && c < cols) {
                double d = local[index];
                double diagonal = older[r-1] + 0.90394786214451761 * d;
                value = fmin(diagonal, fmin(prev[r-1], prev[r]) + d);
            }
            current[r] = value;
            if (save && c >= 0 && c < cols) audit[index] = value;
        }
        // The next iteration writes only older, which the walk no longer reads.
        __syncthreads();
        if (t == 0 && i + j == k - 2 && i + 1 < rows && j + 1 < cols) {
            double diag = current[i+1], down = prev[i+1], right = prev[i];
            if (diag <= down && diag <= right) { ++i; ++j; }
            else if (down <= right) ++i;
            else ++j;
            int slot = 2 * (lane * (rows + cols - 1) + count++);
            path[slot] = i;
            path[slot+1] = j;
        }
    }
    if (t == 0) length[lane] = count;
}
"""


@cache
def _kernel(device):
    from cuda.bindings import nvrtc
    from torch.cuda._utils import _cuda_load_module

    def check(result):
        status, *values = result
        if status != 0:
            raise RuntimeError(f"walk NVRTC returned {status}")
        return values[0] if values else None

    major, minor = torch.cuda.get_device_capability(device)
    source = f"#define MAX_FRAMES {_MAX_FRAMES}\n" + _SOURCE
    program = check(nvrtc.nvrtcCreateProgram(source.encode(), b"walk.cu", 0, [], []))
    try:
        flags = [f"--gpu-architecture=compute_{major}{minor}".encode(), b"--fmad=false"]
        (status,) = nvrtc.nvrtcCompileProgram(program, len(flags), flags)
        if status != 0:
            log = bytearray(check(nvrtc.nvrtcGetProgramLogSize(program)))
            check(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(f"walk NVRTC {status}: {log.decode(errors='replace')}")
        ptx = bytearray(check(nvrtc.nvrtcGetPTXSize(program)))
        check(nvrtc.nvrtcGetPTX(program, ptx))
    finally:
        check(nvrtc.nvrtcDestroyProgram(program))
    return _cuda_load_module(bytes(ptx), ["walk"])["walk"]


@torch.no_grad()
def cuda_walk(local, *, audit=False):
    """Consume finite interior binary64 deltas. Borders are never read."""
    if local.ndim != 3 or not local.numel() or local.dtype != torch.float64:
        raise ValueError("expected nonempty binary64 [lanes, rows, columns]")
    lanes, rows, cols = local.shape
    if lanes > 64 or max(rows, cols) > _MAX_FRAMES:
        raise ValueError("grid exceeds the bounded walk experiment")
    if not local.is_cuda or local.layout != torch.strided:
        raise ValueError("expected strided CUDA costs")
    with torch.cuda.device(local.device):
        local = local.resolve_neg().contiguous()
        paths = local.new_zeros((lanes, _capacity(rows, cols), 2), dtype=torch.long)
        lengths = local.new_empty((lanes,), dtype=torch.long)
        grid = local.new_empty(local.shape if audit else (1,))
        _kernel(local.device)(
            grid=(lanes, 1, 1), block=(256, 1, 1),
            args=[local, paths, lengths, grid, rows, cols, int(audit)],
        )
    return paths, lengths, grid if audit else None


def _check(expected, actual):
    names = ("path", "length", "prefix")[:len(expected)]
    for name, x, y in zip(names, expected, actual, strict=True):
        if x.shape != y.shape or x.dtype != y.dtype or x.device != y.device:
            raise RuntimeError(f"wrong {name} layout")
        if not torch.equal(x, y):
            offset = (x != y).byte().argmax().item()
            index = []
            for size in reversed(x.shape):
                offset, pos = divmod(offset, size)
                index.insert(0, pos)
            cell = tuple(index)
            detail = f"{name} mismatch at {cell}: {x[cell].item()} vs {y[cell].item()}"
            if name == "path" and len(expected) == 3 and index[1] > 0:
                lane, step, _ = index
                i, j = x[lane, step - 1].tolist()
                costs = expected[2][lane]
                if i + 1 < costs.size(0) and j + 1 < costs.size(1):
                    choices = [costs[i+1, j+1].item(), costs[i+1, j].item(), costs[i, j+1].item()]
                    best, second, _ = sorted(choices)
                    detail += f" successors={choices} margin={second - best}"
            raise RuntimeError(detail)


def _time(fn, expected, repeats):
    device = expected[0].device
    samples, peaks = [], []
    for _ in range(repeats + 1):
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        actual = fn()
        torch.cuda.synchronize(device)
        samples.append(time.perf_counter() - start)
        peaks.append(torch.cuda.max_memory_allocated(device) - baseline)
        _check(expected, actual)
        del actual
    return dict(
        warmup_s=samples[0], samples_s=samples[1:], median_s=statistics.median(samples[1:]),
        extra_peak_bytes=max(peaks),
    )


@torch.no_grad()
def profile(batch, repeats):
    shape = (2 * batch, 681, 128)
    gen = torch.Generator().manual_seed(17)
    a, b = (torch.rand(shape, generator=gen).cuda() for _ in range(2))
    trace = alignment_trace(a, b)
    expected = trace.paths, trace.lengths
    local = trace.deltas
    torch.cuda.synchronize(a.device)
    start = time.perf_counter()
    with torch.cuda.device(a.device):
        _kernel(a.device)
    compile_s = time.perf_counter() - start
    _check((*expected, trace.costs), cuda_walk(local, audit=True))
    _check(expected, compact(local))
    del trace
    grid = torch.empty_like(local)
    for once in (False, True):
        delta_pass(a, b, once=once, grid=grid)
        if not torch.equal(grid[:, 1:, 1:], local[:, 1:, 1:]):
            raise RuntimeError(f"changed powered deltas with {once=}")
    del grid
    supplied = {
        "compact": _time(lambda: compact(local), expected, repeats),
        "kernel": _time(lambda: cuda_walk(local)[:2], expected, repeats),
    }
    del local

    def candidate(once):
        grid = a.new_empty((shape[0], shape[1], shape[1]), dtype=torch.float64)
        delta_pass(a, b, once=once, grid=grid)
        return cuda_walk(grid)[:2]

    frames = {
        "production": _time(lambda: align(a, b), expected, repeats),
        "kernel": _time(lambda: candidate(False), expected, repeats),
        "kernel_reverse_once": _time(lambda: candidate(True), expected, repeats),
    }
    return dict(
        shape=shape, seed=17, torch=torch.__version__, device=torch.cuda.get_device_name(),
        capability=torch.cuda.get_device_capability(), driver=nvidia_driver(),
        runtime=cuda_runtime_version(torch), deterministic=torch.are_deterministic_algorithms_enabled(),
        precision="float32 subtraction, binary64 costs, --fmad=false",
        synchronization="CUDA device before and after every call",
        compile_load_s=compile_s, supplied_deltas=supplied, synthetic_frames=frames,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=(16, 32), required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("require positive repeats")
    if not torch.cuda.is_available():
        parser.exit(2, "BLOCKED: CUDA unavailable\n")
    print(json.dumps(profile(args.batch, args.repeats), allow_nan=False))
