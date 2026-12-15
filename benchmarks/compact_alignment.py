# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from google/zimtohrli bca3c9c DTW for supplied batched local costs.
"""Development experiment. Compare a stored prefix grid with two diagonals."""

import argparse
import json
import statistics
import time
from dataclasses import dataclass

import torch

_DISCOUNT = 0.90394786214451761
_BORDER = torch.finfo(torch.float64).max


@dataclass
class PrefixAudit:
    """Untimed copy of the prefix costs and size of the rolling allocation."""

    grid: torch.Tensor
    prefix_bytes: int = 0


def _capacity(rows, cols):
    # A singleton axis puts the origin on the stopping edge.
    return 1 if min(rows, cols) == 1 else rows + cols - 1


def _start(local):
    if local.ndim != 3 or local.numel() == 0 or local.dtype != torch.float64:
        raise ValueError("expected nonempty binary64 [lanes, rows, cols] local costs")
    lanes, rows, cols = local.shape
    lane = torch.arange(lanes, device=local.device)
    paths = lane.new_zeros((lanes, _capacity(rows, cols), 2))
    return lane, paths, torch.ones_like(lane), torch.zeros_like(lane), torch.zeros_like(lane)


def _diagonals(local):
    _, rows, cols = local.shape
    for k in range(2, rows + cols - 1):
        r = torch.arange(max(1, k - cols + 1), min(rows, k), device=local.device)
        yield k, r, k - r


@torch.no_grad()
def full(local):
    """Materialize every prefix cost, then walk the completed grid."""
    lane, path, length, i, j = _start(local)
    _, rows, cols = local.shape
    grid = torch.full_like(local, _BORDER)
    grid[:, 0, 0] = 0
    if path.size(1) == 1:
        return path, length, grid
    for _, r, c in _diagonals(local):
        d = local[:, r, c]
        diag = grid[:, r - 1, c - 1] + _DISCOUNT * d
        axial = torch.minimum(grid[:, r - 1, c], grid[:, r, c - 1])
        grid[:, r, c] = torch.minimum(diag, axial + d)

    for _ in range(rows + cols - 2):
        u, v = (i + 1).clamp_max(rows - 1), (j + 1).clamp_max(cols - 1)
        choices = torch.stack((grid[lane, u, v], grid[lane, u, j], grid[lane, i, v]))
        step = choices.argmin(dim=0)
        active = (i < rows - 1) & (j < cols - 1)
        i, j = i + (active & (step != 2)), j + (active & (step != 1))
        length += active
        path[lane, length - 1] = torch.stack((i, j), dim=1)
    return path, length, grid


@torch.no_grad()
def compact(local, *, audit: PrefixAudit | None = None):
    """Recycle k-2 after reading its predecessors."""
    lane, path, length, i, j = _start(local)
    lanes, rows, cols = local.shape
    if audit is not None:
        audit.grid.fill_(_BORDER)
        audit.grid[:, 0, 0] = 0
        audit.prefix_bytes = 0
    if path.size(1) == 1:
        return path, length
    # Either coordinate uniquely indexes a cell on a fixed anti-diagonal.
    # Keep the input and walk in their original orientation.
    by_column = cols < rows
    width = min(rows, cols)
    buffers = local.new_full((2, lanes, width), _BORDER)
    if audit is not None:
        audit.prefix_bytes = buffers.untyped_storage().nbytes()
    recycled, previous = buffers.unbind()
    recycled[:, 0] = 0
    for k, r, c in _diagonals(local):
        slot = c if by_column else r
        d = local[:, r, c]
        diag = recycled[:, slot - 1] + _DISCOUNT * d
        axial = torch.minimum(previous[:, slot - 1], previous[:, slot])
        recycled.fill_(_BORDER)
        recycled[:, slot] = torch.minimum(diag, axial + d)
        if audit is not None:
            audit.grid[:, r, c] = recycled[:, slot]

        # k contains the diagonal successor, k-1 both axial successors.
        active = (i + j == k - 2) & (i < rows - 1) & (j < cols - 1)
        index = j if by_column else i
        u = (index + 1).clamp_max(width - 1)
        both, down, right = recycled[lane, u], previous[lane, u], previous[lane, index]
        if by_column:
            down, right = right, down
        i += active & ((both <= right) | (down <= right))
        j += active & ((both <= down) | (right < down))
        length += active
        path[lane, length - 1] = torch.stack((i, j), dim=1)
        previous, recycled = recycled, previous
    return path, length


def storage(lanes, rows, cols):
    capacity = _capacity(rows, cols)
    return {
        "local": 8 * lanes * rows * cols,
        "full_prefix": 8 * lanes * rows * cols,
        "compact_prefix": 0 if capacity == 1 else 16 * lanes * min(rows, cols),
        "path_and_length": 8 * lanes * (2 * capacity + 1),
    }


def _preflight(local, sizes):
    """Release both diagnostic grids before measuring either implementation."""
    paths, lengths, grid = full(local)
    audit = PrefixAudit(torch.empty_like(grid))
    actual, counts = compact(local, audit=audit)
    if not torch.equal(grid, audit.grid):
        # Locate the first row-major mismatch without listing all bad cells.
        offset = (grid != audit.grid).to(torch.uint8).argmax().item()
        lane_row, col = divmod(offset, grid.size(2))
        lane, row = divmod(lane_row, grid.size(1))
        cell = lane, row, col
        raise RuntimeError(
            f"prefix mismatch at {cell} full={grid[cell].item()} compact={audit.grid[cell].item()}"
        )
    if not torch.equal(paths, actual) or not torch.equal(lengths, counts):
        raise RuntimeError("audited compact walk changed a path or length")
    full_bytes = grid.untyped_storage().nbytes()
    if full_bytes != sizes["full_prefix"] or audit.prefix_bytes != sizes["compact_prefix"]:
        raise RuntimeError(
            f"unexpected prefix storage full={full_bytes} compact={audit.prefix_bytes}"
        )
    return (paths, lengths), full_bytes, audit.prefix_bytes


def measure(local, repeats):
    gpu = local.is_cuda
    sizes = storage(*local.shape)
    expected, full_bytes, compact_bytes = _preflight(local, sizes)
    report = {}
    for fn, prefix_bytes in ((full, full_bytes), (compact, compact_bytes)):
        samples = []
        peak = None
        for _ in range(repeats + 1):
            if gpu:
                torch.cuda.synchronize(local.device)
                baseline = torch.cuda.memory_allocated(local.device)
                torch.cuda.reset_peak_memory_stats(local.device)
            start = time.perf_counter()
            actual = fn(local)[:2]
            if gpu:
                torch.cuda.synchronize(local.device)
            samples.append(time.perf_counter() - start)
            if gpu:
                peak = max(peak or 0, torch.cuda.max_memory_allocated(local.device) - baseline)
            if not all(torch.equal(x, y) for x, y in zip(actual, expected, strict=True)):
                raise RuntimeError(f"{fn.__name__} changed a path or length")
            retained = sum(t.untyped_storage().nbytes() for t in actual)
            if retained != sizes["path_and_length"]:
                raise RuntimeError(f"{fn.__name__} retained unexpected path storage")
            del actual
        report[fn.__name__] = {
            "warmup_s": samples[0], "samples_s": samples[1:],
            "verified_prefix_cells": local.numel(),
            "prefix_storage_bytes": prefix_bytes,
            "local_storage_bytes": local.untyped_storage().nbytes(),
            "path_and_length_bytes": retained,
            "median_s": statistics.median(samples[1:]),
            "extra_peak_cuda_bytes": peak,
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    for name, default in (("lanes", 4), ("rows", 64), ("cols", 64), ("repeats", 3)):
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args()
    shape = args.lanes, args.rows, args.cols
    if min(*shape, args.repeats) < 1:
        parser.error("dimensions and repeats must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.exit(2, "BLOCKED: CUDA unavailable\n")
    local = torch.rand(shape, dtype=torch.float64, generator=torch.Generator().manual_seed(17))
    print(json.dumps({
        "shape": shape, "seed": 17, "torch": torch.__version__, "threads": torch.get_num_threads(),
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "storage_bytes": storage(*shape), "timings": measure(local.to(args.device), args.repeats),
    }))
