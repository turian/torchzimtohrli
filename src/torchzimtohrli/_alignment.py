# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from google/zimtohrli bca3c9c, cpp/zimt/zimtohrli.cc.
# We replace the full matrix with batched rolling anti-diagonals in PyTorch.
"""Discrete alignment of already scaled [lanes, frames, features] tensors."""

from typing import NamedTuple

import torch
from torch import Tensor

# The C++ exponent is a float promoted to double in std::pow.
_POWER = 0.32264041900634765625  # binary32(0.32264042946823823)
_DISCOUNT = 0.90394786214451761
_BORDER = torch.finfo(torch.float64).max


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
    capacity = 1 if min(rows, cols) == 1 else rows + cols - 1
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

    for k in range(2, rows + cols - 1):
        # Interior cells (r, k-r), lo <= r < hi. Subtract in float32
        # before widening. Never materialize [lanes, rows, cols, features].
        lo, hi = max(1, k - cols + 1), min(rows, k)
        b = estimate[:, k - hi + 1 : k - lo + 1].flip(1)
        diff = (reference[:, lo:hi] - b).double()
        local = diff.square_().sum(dim=-1).pow_(_POWER)
        del diff, b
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


def align(reference: Tensor, estimate: Tensor) -> tuple[Tensor, Tensor]:
    """Return padded long [L,P,2] paths and [L] valid lengths, including (0,0)."""
    _check(reference, estimate)
    return _rolling(reference, estimate)


def alignment_trace(reference: Tensor, estimate: Tensor) -> AlignmentTrace:
    """Replay with full grids. NaN denotes unused deltas and absent successors."""
    _check(reference, estimate)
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
