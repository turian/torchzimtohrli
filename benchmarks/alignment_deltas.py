# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from google/zimtohrli bca3c9c, cpp/zimt/zimtohrli.cc.
"""Time just the equal-length powered deltas on resident diagnostic frames.

We compare reversing each slice with reversing the active estimate once.
Only the untimed checks materialize grids. The timer includes the reversal
and all eager reductions, excluding prefix costs, path extraction and NSIM.
"""

import argparse
import json
import statistics
import time

import torch

from torchzimtohrli._alignment import _POWER, _check, alignment_trace


def _reverse_start(n, k, lo):
    # The first row lo needs estimate k-lo in the reversed frames n-1..1.
    return n - 1 - k + lo


@torch.no_grad()
def delta_pass(a, b, *, once, grid=None):
    _check(a, b)
    if a.shape != b.shape:
        raise ValueError("this experiment requires equal frame counts")
    n = a.size(1)
    if grid is not None:
        grid.fill_(torch.nan)
    reverse = b[:, 1:].flip(1) if once else None
    for k in range(2, 2 * n - 1):
        lo, hi = max(1, k - n + 1), min(n, k)
        if reverse is None:
            other = b[:, k - hi + 1 : k - lo + 1].flip(1)
        else:
            start = _reverse_start(n, k, lo)
            other = reverse[:, start : start + hi - lo]
        diff = (a[:, lo:hi] - other).double()
        local = diff.square_().sum(dim=-1).pow_(_POWER)
        del diff, other
        if grid is not None:
            r = torch.arange(lo, hi, device=a.device)
            grid[:, r, k - r] = local


def measure(a, b, repeats):
    if repeats < 1:
        raise ValueError("require at least one timed pass")
    expected = alignment_trace(a, b).deltas
    grid = torch.empty_like(expected)
    for once in (False, True):
        delta_pass(a, b, once=once, grid=grid)
        if not torch.equal(grid[:, 1:, 1:], expected[:, 1:, 1:]):
            raise RuntimeError(f"powered deltas differ from production with {once=}")
    del grid, expected

    lanes, frames, bins = a.shape
    report = {}
    for once, name in ((False, "per_diagonal"), (True, "once")):
        elapsed = []
        peak = None
        for _ in range(repeats + 1):
            if a.is_cuda:
                torch.cuda.synchronize(a.device)
                baseline = torch.cuda.memory_allocated(a.device)
                torch.cuda.reset_peak_memory_stats(a.device)
            start = time.perf_counter()
            delta_pass(a, b, once=once)
            if a.is_cuda:
                torch.cuda.synchronize(a.device)
            elapsed.append(time.perf_counter() - start)
            if a.is_cuda:
                peak = max(peak or 0, torch.cuda.max_memory_allocated(a.device) - baseline)
        count = frames - 1 if once else (frames - 1) ** 2
        report[name] = {
            "calculated_flip_bytes": count * lanes * bins * b.element_size(),
            "warmup_s": elapsed[0], "samples_s": elapsed[1:],
            "median_s": statistics.median(elapsed[1:]), "extra_peak_cuda_bytes": peak,
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--batch", type=int, choices=(16, 32), required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.exit(2, "BLOCKED: CUDA unavailable\n")
    shape = (2 * args.batch, 681, 128)
    gen = torch.Generator().manual_seed(17)
    a, b = (torch.rand(shape, generator=gen).to(args.device) for _ in range(2))
    print(json.dumps({
        "scope": "synthetic powered deltas only", "shape": shape, "seed": 17,
        "torch": torch.__version__, "threads": torch.get_num_threads(),
        "device": torch.cuda.get_device_name() if a.is_cuda else "cpu",
        "timings": measure(a, b, args.repeats),
    }, allow_nan=False))
