# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from google/zimtohrli bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94
# (WindowMean and NSIMImpl) for differentiable, padded PyTorch batches.
"""Similarity on a supplied alignment, followed by optional channel pooling."""

from itertools import accumulate

import torch
from torch import Tensor

STRUCTURE_FLOOR = 0.6325126087671703


def _trailing_sum(values: Tensor, width: int, dim: int) -> Tensor:
    # Keep the left-to-right float32 addition order of WindowMean. A scan
    # that widens or reassociates additions changes the prefix differences.
    prefix = torch.stack(tuple(accumulate(values.unbind(dim))), dim=dim)
    if width >= values.size(dim):
        return prefix
    head = prefix.narrow(dim, 0, width)
    tail = prefix.narrow(dim, width, values.size(dim) - width)
    past = prefix.narrow(dim, 0, values.size(dim) - width)
    return torch.cat((head, tail - past), dim=dim)


def _sqrt(values: Tensor) -> Tensor:
    # Choose a zero gradient at zero. Mask the argument before
    # sqrt so padding and silent cells cannot create 0 * inf in backward.
    zero = values == 0
    return values.masked_fill(zero, 1).sqrt().masked_fill(zero, 0)


def nsim(
    reference: Tensor,
    estimate: Tensor,
    paths: Tensor,
    lengths: Tensor,
    *,
    step_window: int = 8,
    channel_window: int = 5,
    trace: dict[str, Tensor] | None = None,
) -> Tensor:
    """Return one similarity per lane using ordered path coordinates [L,P,2].

    Each lane supplies valid indices for its first lengths[lane] steps.
    Repeated indices contribute once for every occurrence in the path.
    """
    lanes, steps, _ = paths.shape
    bins = reference.size(-1)
    if not steps or not bins or not step_window or not channel_window:
        return reference.new_zeros((lanes,))

    valid = (torch.arange(steps, device=paths.device) < lengths[:, None])[..., None]
    indices = paths.masked_fill(~valid, 0)
    a = reference.gather(1, indices[..., :1].expand(-1, -1, bins)).masked_fill(~valid, 0)
    b = estimate.gather(1, indices[..., 1:].expand(-1, -1, bins)).masked_fill(~valid, 0)

    # Only the leading boundary is incomplete. The denominator is the
    # complete window size after capping to the lane's unpadded dimensions.
    area = lengths.clamp(1, step_window) * min(channel_window, bins)
    reciprocal = area.double().reciprocal().to(reference.dtype)[:, None, None]

    def mean(values: Tensor) -> Tensor:
        rows = _trailing_sum(values, step_window, 1)
        windows = _trailing_sum(rows, channel_window, 2)
        return (windows * reciprocal).masked_fill(~valid, 0)

    mean_a, mean_b = mean(a), mean(b)
    # Every cell uses its own mean before a second window is applied.
    da, db = a - mean_a, b - mean_b
    var_a, var_b, cov = mean(da.square()), mean(db.square()), mean(da * db)

    c1, c3 = 26.426389124321354, 1.9522719384622791
    numerator = 2 * _sqrt(mean_a * mean_b) + c1
    intensity = (numerator / (mean_a.abs() + mean_b.abs() + c1)).pow(1.0500187278772866)
    structure_base = (cov + c3) / (_sqrt(var_a) * _sqrt(var_b) + c3)
    structure = structure_base.clamp_min(STRUCTURE_FLOOR).pow(0.25808223975919764)

    # Google widens each factor before multiplying, then narrows the quotient
    # to float before clamping the similarity. The caller computes 1 - NSIM.
    products = (intensity.double() * structure.double()).masked_fill(~valid, 0)
    count = (lengths.clamp_min(1) * bins).to(reference.dtype)
    pre_clamp = (products.sum(dim=(1, 2)) / count).to(reference.dtype)
    if trace is not None:
        trace.update(
            valid=valid,
            aligned_a=a,
            aligned_b=b,
            reciprocal=reciprocal,
            mean_a=mean_a,
            mean_b=mean_b,
            var_a=var_a,
            var_b=var_b,
            cov=cov,
            intensity=intensity.masked_fill(~valid, 0),
            structure_base=structure_base.masked_fill(~valid, 0),
            structure=structure.masked_fill(~valid, 0),
            pre_clamp=pre_clamp,
        )
    return pre_clamp.clamp(0, 1)


def reduce_channels(distances: Tensor, reduction: str) -> Tensor:
    """Pool independent channel distances [B,C] without combining examples."""
    if reduction == "none":
        return distances
    if reduction == "mean":
        return distances.mean(dim=1)
    if reduction == "rms":
        return _sqrt(distances.square().mean(dim=1))
    raise ValueError("reduction must be 'mean', 'rms' or 'none'")
