# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from google/zimtohrli bca3c9c, cpp/zimt/zimtohrli.cc.
# We use batched rolling anti-diagonals in PyTorch and CUDA.
"""Discrete alignment of already scaled [lanes, frames, features] tensors."""

from typing import NamedTuple

import torch
from torch import Tensor

from ._inputs import _cuda_device_guard

# The C++ exponent is a float promoted to double in std::pow.
_POWER = 0.32264041900634765625  # binary32(0.32264042946823823)
_DISCOUNT = 0.90394786214451761
_BORDER = torch.finfo(torch.float64).max

_MAX_FRAMES = (816_000 + 563) // 564
_CHECKPOINT_FRAMES = (384_000 + 563) // 564
_MAX_GRID_CELLS = 64 * _CHECKPOINT_FRAMES**2
_WALK_SOURCE = f"#define MAX_FRAMES {_MAX_FRAMES}\n" + r"""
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


# One thread per cell of a whole grid. It adds the 128 squared float32
# differences in Google's order. Torch's sum uses another order, which can
# change the last bit of a cost. Borders are left as the caller filled them.
_GRID_SOURCE = r"""
extern "C" __global__ void local_grid(
    const float* reference, const float* estimate, double* grid, int frames, int cells
) {
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cells) return;
    int side = frames - 1;
    int lane = cell / (side * side), rest = cell % (side * side);
    int i = rest / side + 1, j = rest % side + 1;
    const float* x = reference + ((long long)lane * frames + i) * 128;
    const float* y = estimate + ((long long)lane * frames + j) * 128;
    double a = 0, b = 0, c = 0, d = 0;
    for (int k = 0; k < 128; k += 4) {
        // Subtract in float32, then widen, as the other routes do.
        double p = x[k] - y[k], q = x[k+1] - y[k+1];
        double r = x[k+2] - y[k+2], s = x[k+3] - y[k+3];
        a += p * p;
        b += q * q;
        c += r * r;
        d += s * s;
    }
    grid[((long long)lane * frames + i) * frames + j] = (a + c) + (b + d);
}
"""


def _capacity(rows: int, cols: int) -> int:
    return 1 if min(rows, cols) == 1 else rows + cols - 1


def _fits_walk(lanes: int, rows: int, cols: int) -> bool:
    # Limit the grid to the tested 64 x 681² cells. Both grid and path
    # offsets (at most 64 x 2893 pairs) then fit signed 32-bit indices.
    return (
        0 < lanes <= 64 and 0 < rows <= _MAX_FRAMES and 0 < cols <= _MAX_FRAMES
        and lanes * rows * cols <= _MAX_GRID_CELLS
    )


def _walk_chunks(lanes: int, frames: int) -> tuple[int, ...]:
    """Split legal fused-walk lanes into balanced bounded chunks, or return ()."""
    if (
        lanes <= 0 or lanes > 64 or frames <= 1 or frames > _MAX_FRAMES
        or (lanes > 28 and frames > _CHECKPOINT_FRAMES)
    ):
        return ()
    max_lanes = _MAX_GRID_CELLS // (frames * frames)
    if max_lanes < 1:
        return ()
    if lanes <= max_lanes:
        return (lanes,)
    chunks = (lanes + max_lanes - 1) // max_lanes
    base, extra = divmod(lanes, chunks)
    return (base + 1,) * extra + (base,) * (chunks - extra)


def _fused_chunks(reference: Tensor, estimate: Tensor, *, fused: bool) -> tuple[int, ...]:
    if not (fused and reference.is_cuda and reference.shape == estimate.shape):
        return ()
    lanes, frames, bins = reference.shape
    if bins != 128:
        return ()
    chunks = _walk_chunks(lanes, frames)
    if not chunks:
        return ()
    from ._cuda_fused import (
        _SILENT_REASONS,
        _KernelLoadError,
        _UNAVAILABLE,
        _unavailable_reason,
        available,
        needs_grad,
    )

    if needs_grad(reference) or needs_grad(estimate):
        return ()
    if not available(reference.device):
        reason = _unavailable_reason(reference.device)
        if reason is not None and reason not in _SILENT_REASONS:
            raise _KernelLoadError(reason)
        return ()
    return chunks


def _local_grid(reference: Tensor, estimate: Tensor) -> Tensor:
    """Return the [lanes, frames, frames] powered deltas. Borders are NaN."""
    lanes, frames, _ = reference.shape
    grid = reference.new_full((lanes, frames, frames), torch.nan, dtype=torch.float64)
    if not reference.is_cuda:
        # CPU tensors reach this route only with a replaced walker.
        _delta_pass(reference, estimate, once=True, grid=grid)
        return grid
    from ._cuda_fused import _check_not_capturing, _kernels

    with torch.cuda.device(reference.device):
        _check_not_capturing(reference.device)
        _, local_grid = _kernels(reference.device, walk=True)
        cells = lanes * (frames - 1) ** 2
        local_grid(
            grid=((cells + 255) // 256, 1, 1), block=(256, 1, 1),
            args=[reference.resolve_neg().contiguous(), estimate.resolve_neg().contiguous(),
                  grid, frames, cells],
        )
        grid[:, 1:, 1:].pow_(_POWER)
    return grid


def _chunked_walk(
    reference: Tensor, estimate: Tensor, chunks: tuple[int, ...]
) -> tuple[Tensor, Tensor]:
    lanes, frames, _ = reference.shape
    if len(chunks) == 1:
        return _cuda_walk(_local_grid(reference, estimate))[:2]
    paths = reference.new_empty((lanes, _capacity(frames, frames), 2), dtype=torch.long)
    lengths = reference.new_empty((lanes,), dtype=torch.long)
    start = 0
    for size in chunks:
        stop = start + size
        grid = _local_grid(reference[start:stop], estimate[start:stop])
        chunk_paths, chunk_lengths, _ = _cuda_walk(grid)
        del grid
        paths[start:stop] = chunk_paths
        lengths[start:stop] = chunk_lengths
        start = stop
    return paths, lengths


@torch.no_grad()
def _cuda_walk(local: Tensor, *, audit: bool = False) -> tuple[Tensor, Tensor, Tensor | None]:
    """Consume finite interior binary64 deltas. Borders are never read."""
    from ._cuda_fused import (
        _SILENT_REASONS,
        _KernelLoadError,
        _UNAVAILABLE,
        _check_not_capturing,
        _kernels,
        _unavailable_reason,
        available,
    )

    if not isinstance(audit, bool):
        raise TypeError("audit must be a bool")
    if local.ndim != 3 or not local.numel() or local.dtype != torch.float64:
        raise ValueError("expected nonempty binary64 [lanes, rows, columns]")
    lanes, rows, cols = local.shape
    if not _fits_walk(lanes, rows, cols):
        raise ValueError("grid exceeds the bounded walk dimensions")
    if not local.is_cuda or local.layout != torch.strided:
        raise ValueError("expected strided CUDA costs")
    if not available(local.device):
        reason = _unavailable_reason(local.device)
        if reason is not None and reason not in _SILENT_REASONS:
            raise _KernelLoadError(reason)
        raise RuntimeError(reason or _UNAVAILABLE)
    with torch.cuda.device(local.device):
        _check_not_capturing(local.device)
        local = local.resolve_neg().contiguous()
        paths = local.new_zeros((lanes, _capacity(rows, cols), 2), dtype=torch.long)
        lengths = local.new_empty((lanes,), dtype=torch.long)
        grid = local.new_empty(local.shape if audit else (1,))
        walk, _ = _kernels(local.device, walk=True)
        walk(
            grid=(lanes, 1, 1), block=(256, 1, 1),
            args=[local, paths, lengths, grid, rows, cols, int(audit)],
        )
    return paths, lengths, grid if audit else None


def _every_fourth(bins: int, device: torch.device) -> Tensor:
    """Return which of four running totals takes each bin after the first four."""
    return torch.arange(4, bins, device=device) % 4


def _cpu_cost(square: Tensor, totals: Tensor) -> Tensor:
    """Overwrite [bins, lanes, cells] squares and return their powered sums."""
    # Google's SSE2 build adds every fourth square to one of four totals.
    # index_add_ keeps that order. Torch's sum uses another order, which can
    # change the last bit and break a path tie.
    a, b, c, d = square[:4].index_add_(0, totals, square[4:])
    # Torch uses a SIMD pow on contiguous CPU memory and std::pow for leftover
    # elements. They can differ in the last bit, so equal costs would differ by
    # position. On strided memory Torch uses std::pow throughout, like Google.
    # A one-element tensor counts as contiguous whatever its stride, so we add
    # an unused element.
    total = square.new_zeros((a.numel() + 1, 2))[:, 0]
    total[:-1] = a.add_(c).add_(b.add_(d)).reshape(-1)
    return total.pow_(_POWER)[:-1].view_as(a)


def _bins_first(frames: Tensor) -> Tensor:
    """Return contiguous [bins, lanes, frames], with zero bins up to a multiple of four."""
    return torch.nn.functional.pad(frames, (0, -frames.size(-1) % 4)).permute(2, 0, 1).contiguous()


def _google_sum(diff: Tensor) -> Tensor:
    """Add squared differences in Google's order with Torch alone. May overwrite them."""
    square = diff.square_()
    square = torch.nn.functional.pad(square, (0, -square.size(-1) % 4))
    groups = square.unflatten(-1, (-1, 4)).unbind(-2)
    totals = groups[0].clone()
    for group in groups[1:]:
        totals += group
    a, b, c, d = totals.unbind(-1)
    return (a + c).add_(b + d)


def _local_cost(diff: Tensor) -> Tensor:
    """Return the powered norms of binary64 frame differences. May overwrite them."""
    if diff.is_cuda:
        return _google_sum(diff).pow_(_POWER)
    square = _bins_first(diff).square_()
    return _cpu_cost(square, _every_fourth(len(square), square.device))


def _reverse_start(n: int, k: int, lo: int) -> int:
    # The first row lo needs estimate k-lo in the reversed frames n-1..1.
    return n - 1 - k + lo


@torch.no_grad()
def _delta_pass(a: Tensor, b: Tensor, *, once: bool, grid: Tensor | None = None) -> None:
    """Evaluate equal-length diagonals. The benchmark can omit grid writes."""
    _check(a, b)
    if a.shape != b.shape:
        raise ValueError("delta grid requires equal frame counts")
    if grid is not None and grid.device != a.device:
        raise ValueError("delta grid must be on the same device as inputs")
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
        local = _local_cost(diff)
        del diff, other
        if grid is not None:
            r = torch.arange(lo, hi, device=a.device)
            grid[:, r, k - r] = local


class AlignmentTrace(NamedTuple):
    paths: Tensor
    lengths: Tensor
    deltas: Tensor
    costs: Tensor
    successors: Tensor
    margins: Tensor


def _check(reference: Tensor, estimate: Tensor) -> None:
    if reference.ndim != 3 or estimate.ndim != 3:
        raise ValueError("alignment requires [lanes, frames, features]")
    if reference.shape[::2] != estimate.shape[::2]:
        raise ValueError("alignment requires matching lanes and features")
    if reference.numel() == 0 or estimate.numel() == 0:
        raise ValueError("alignment requires nonempty spectrograms")
    if reference.dtype != torch.float32 or estimate.dtype != torch.float32:
        raise TypeError("alignment requires float32 inputs")
    if reference.device != estimate.device:
        raise ValueError("alignment requires both inputs on the same device")


@torch.no_grad()
def _rolling(
    reference: Tensor, estimate: Tensor, grids: tuple[Tensor, Tensor] | None = None
) -> tuple[Tensor, Tensor]:
    lanes, rows, _ = reference.shape
    cols = estimate.shape[1]
    device = reference.device
    capacity = _capacity(rows, cols)
    paths = torch.zeros((lanes, capacity, 2), dtype=torch.long, device=device)
    lengths = torch.ones(lanes, dtype=torch.long, device=device)
    if capacity == 1:
        return paths, lengths

    # Diagonals k-2 and k-1, indexed by reference row. Only the origin
    # is reachable on the top and left borders.
    older = torch.full((lanes, rows), _BORDER, device=device, dtype=torch.float64)
    previous = torch.full_like(older, _BORDER)
    older[:, 0] = 0
    lane = torch.arange(lanes, device=device)
    i = torch.zeros_like(lane)
    j = torch.zeros_like(lane)
    if not reference.is_cuda:
        rows_first, cols_first = _bins_first(reference), _bins_first(estimate.flip(1))
        totals = _every_fourth(len(rows_first), device)

    for k in range(2, rows + cols - 1):
        # Interior cells (r, k-r), lo <= r < hi. Subtract in float32
        # before widening. Never materialize [lanes, rows, cols, features].
        lo, hi = max(1, k - cols + 1), min(rows, k)
        if reference.is_cuda:
            b = estimate[:, k - hi + 1 : k - lo + 1].flip(1)
            local = _local_cost((reference[:, lo:hi] - b).double())
            del b
        else:
            start = cols - 1 - k + lo
            b = cols_first[..., start : start + hi - lo]
            local = _cpu_cost((rows_first[..., lo:hi] - b).double().square_(), totals)
        sync = older[:, lo - 1 : hi - 1] + _DISCOUNT * local
        axial = torch.minimum(previous[:, lo - 1 : hi - 1], previous[:, lo:hi])
        current = torch.full_like(older, _BORDER)
        current[:, lo:hi] = torch.minimum(sync, axial + local)
        if grids is not None:
            r = torch.arange(lo, hi, device=device)
            grids[0][:, r, k - r] = local
            grids[1][:, r, k - r] = current[:, lo:hi]

        # At k we know all successors of each position with i+j == k-2.
        # A diagonal step skips the next turn. Finished lanes stay still.
        active = (i + j == k - 2) & (i < rows - 1) & (j < cols - 1)
        next_i = (i + 1).clamp_max(rows - 1)
        diagonal = current[lane, next_i]
        down = previous[lane, next_i]
        right = previous[lane, i]
        # Strict comparison order is diagonal, reference-only, estimate-only.
        down_only = (down < diagonal) & (down <= right)
        right_only = (right < diagonal) & (right < down)
        i = i + (active & ~right_only)
        j = j + (active & ~down_only)
        lengths = lengths + active
        paths[lane, lengths - 1] = torch.stack((i, j), dim=1)
        older, previous = previous, current

    return paths, lengths


def align(reference: Tensor, estimate: Tensor, *, fused: bool = False) -> tuple[Tensor, Tensor]:
    """Return padded long [L,P,2] paths and [L] valid lengths, including (0,0)."""
    _check(reference, estimate)
    with _cuda_device_guard(reference.device):
        chunks = _fused_chunks(reference, estimate, fused=fused)
        if chunks:
            return _chunked_walk(reference, estimate, chunks)
        return _rolling(reference, estimate)


def alignment_trace(reference: Tensor, estimate: Tensor) -> AlignmentTrace:
    """Replay with full grids. NaN denotes unused deltas and absent successors."""
    _check(reference, estimate)
    with _cuda_device_guard(reference.device):
        shape = (reference.shape[0], reference.shape[1], estimate.shape[1])
        deltas = reference.new_full(shape, torch.nan, dtype=torch.float64)
        costs = torch.full_like(deltas, _BORDER)
        costs[:, 0, 0] = 0
        paths, lengths = _rolling(reference, estimate, (deltas, costs))

        i, j = paths.unbind(dim=-1)
        lane = torch.arange(shape[0], device=costs.device)[:, None]
        down = (i + 1).clamp_max(shape[1] - 1)
        right = (j + 1).clamp_max(shape[2] - 1)
        successors = torch.stack(
            (costs[lane, down, right], costs[lane, down, j], costs[lane, i, right]),
            dim=-1,
        )
        steps = torch.arange(paths.shape[1], device=costs.device)
        absent = steps >= lengths[:, None] - 1
        successors.masked_fill_(absent[..., None], torch.nan)
        ordered = successors.sort(dim=-1).values
        margins = ordered[..., 1] - ordered[..., 0]
        return AlignmentTrace(paths, lengths, deltas, costs, successors, margins)
