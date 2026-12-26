# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from google/zimtohrli bca3c9c, cpp/zimt/zimtohrli.cc.
"""Compare the shipped CUDA prefix recurrence and forward walk with eager Torch.

We separately time supplied local costs and resident synthetic frames. The
frame experiment includes allocating and filling the binary64 local grid.
We use finite interior deltas for CUDA fmin. Only unused borders contain NaNs.
Times include the Python launch counter. Neither experiment measures the waveform scorer.
"""

import argparse
import json
import statistics
import time
from contextlib import contextmanager
from unittest.mock import patch

import torch

from torchzimtohrli import _cuda_fused
from torchzimtohrli._alignment import _cuda_walk as cuda_walk
from torchzimtohrli._alignment import align, alignment_trace

from .alignment_deltas import delta_pass
from .compact_alignment import compact
from .measure import cuda_runtime_version, nvidia_driver


class Unsupported(RuntimeError):
    """This environment cannot build the walk kernel."""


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
            # Past a lane's length the path is zero padding, with no walk step to explain.
            if (name == "path" and len(expected) == 3
                    and 0 < index[1] < expected[1][index[0]].item()):
                lane, step, _ = index
                i, j = x[lane, step - 1].tolist()
                costs = expected[2][lane]
                if i + 1 < costs.size(0) and j + 1 < costs.size(1):
                    choices = [costs[i+1, j+1].item(), costs[i+1, j].item(), costs[i, j+1].item()]
                    best, second, _ = sorted(choices)
                    detail += f" successors={choices} margin={second - best}"
            raise RuntimeError(detail)


@contextmanager
def _expect_walks(expected):
    """Count actual walk launches, including when a fallback returns identical paths."""
    load = _cuda_fused._kernels
    launches = 0

    def observe(device, *, walk=False, **options):
        kernels = load(device, walk=walk, **options)
        if not walk:
            return kernels
        kernel, local_grid = kernels

        def launch(**kwargs):
            nonlocal launches
            kernel(**kwargs)
            launches += 1

        return (launch, local_grid)

    with patch.object(_cuda_fused, "_kernels", observe):
        yield
    if launches != expected:
        raise RuntimeError(f"expected {expected} CUDA walk launches, observed {launches}")


def _time(fn, expected, repeats, *, walks):
    device = expected[0].device
    samples, peaks = [], []
    for _ in range(repeats + 1):
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        with _expect_walks(walks):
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
        try:
            _cuda_fused._kernels(a.device, walk=True)
        except (ImportError, RuntimeError) as exc:
            raise Unsupported(f"cannot compile the CUDA walk here: {exc}") from exc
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
        "compact": _time(lambda: compact(local), expected, repeats, walks=0),
        "kernel": _time(lambda: cuda_walk(local)[:2], expected, repeats, walks=1),
    }
    del local

    def per_diagonal():
        grid = a.new_empty((shape[0], shape[1], shape[1]), dtype=torch.float64)
        delta_pass(a, b, once=False, grid=grid)
        return cuda_walk(grid)[:2]

    frames = {
        "eager": _time(lambda: align(a, b), expected, repeats, walks=0),
        "kernel_reverse_per_diagonal": _time(per_diagonal, expected, repeats, walks=1),
        "kernel_reverse_once": _time(lambda: align(a, b, fused=True), expected, repeats, walks=1),
    }
    return dict(
        shape=shape, seed=17, torch=torch.__version__, device=torch.cuda.get_device_name(),
        capability=torch.cuda.get_device_capability(), driver=nvidia_driver(),
        runtime=cuda_runtime_version(torch), deterministic=torch.are_deterministic_algorithms_enabled(),
        precision="float32 subtraction, binary64 costs, --fmad=false",
        synchronization="CUDA device before and after every call",
        kernel_lookup_or_compile_load_s=compile_s, supplied_deltas=supplied, synthetic_frames=frames,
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
    try:
        report = profile(args.batch, args.repeats)
    except Unsupported as exc:
        parser.exit(2, f"BLOCKED: {exc}\n")
    print(json.dumps(report, allow_nan=False))
