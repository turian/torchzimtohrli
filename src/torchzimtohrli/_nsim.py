# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from google/zimtohrli bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94
# (WindowMean and NSIMImpl) for differentiable, padded PyTorch batches.
"""Similarity on a supplied alignment, followed by optional channel pooling."""

import math
from itertools import accumulate

import torch
from torch import Tensor

from ._inputs import _cuda_device_guard

STRUCTURE_FLOOR = 0.6325126087671703


def _window_sum(values: Tensor, width: int, dim: int, *, leading: bool) -> Tensor:
    size = values.size(dim)
    if size == 0:
        return values.clone()
    if width <= 0:
        return values * 0
    window = min(width, size)
    if window == 1:
        return values.clone()
    pad_shape = list(values.shape)
    pad_shape[dim] = window - 1
    zeros = values.new_zeros(pad_shape)
    padded = (
        torch.cat((values, zeros), dim=dim)
        if leading
        else torch.cat((zeros, values), dim=dim)
    )
    return padded.unfold(dim, window, 1).sum(dim=-1)


class _TrailingSum(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(values: Tensor, width: int, dim: int) -> Tensor:
        # Keep the left-to-right float32 prefix-sum subtraction of Google C++
        # WindowMean (cpp/zimt/zimtohrli.h:395-481). Widening or switching to a
        # direct active-window sum eliminates shared prefix-sum cancellation
        # after large leading spikes, but diverges from pinned Google C++ by up
        # to 4.77e-7 on valid 17-second waveforms (torchzimtohrli#289).
        with _cuda_device_guard(values.device):
            prefix = torch.stack(tuple(accumulate(values.unbind(dim))), dim=dim)
            if width >= values.size(dim):
                return prefix
            head = prefix.narrow(dim, 0, width)
            tail = prefix.narrow(dim, width, values.size(dim) - width)
            past = prefix.narrow(dim, 0, values.size(dim) - width)
            return torch.cat((head, tail - past), dim=dim)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        _, width, dim = inputs
        ctx.width = width
        ctx.dim = dim

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None, None]:
        # Differentiate strictly over the local window so large or non-finite
        # gradients at causally disconnected frames cannot cancel or poison.
        with _cuda_device_guard(grad_output.device):
            return _window_sum(grad_output, ctx.width, ctx.dim, leading=True), None, None

    @staticmethod
    def jvp(
        ctx, grad_values: Tensor | None, _grad_width: None, _grad_dim: None
    ) -> Tensor | None:
        if grad_values is None:
            return None
        with _cuda_device_guard(grad_values.device):
            return _window_sum(grad_values, ctx.width, ctx.dim, leading=False)


def _trailing_sum(values: Tensor, width: int, dim: int) -> Tensor:
    if width < 0:
        raise ValueError("width must be non-negative")
    dim = dim + values.ndim if dim < 0 else dim
    if values.size(dim) == 0:
        return values.clone()
    if width == 0:
        return values * 0
    return _TrailingSum.apply(values, width, dim)


def _sqrt_f32(values: Tensor) -> Tensor:
    # Some CPU vector kernels miss the IEEE-754 binary32 square root by one
    # float32 step. Binary64 sqrt rounded back to binary32 has no double
    # rounding for any binary32 input, matching SSE2 sqrtps / IEEE sqrtf.
    return values.double().sqrt().float()


def _sqrt(values: Tensor) -> Tensor:
    # Choose a zero gradient on nonpositive inputs. Mask the argument before
    # sqrt so padding, silent cells, and negative products cannot create NaN
    # or 0 * inf in backward.
    nonpositive = values <= 0
    safe = values.masked_fill(nonpositive, 1)
    root = _sqrt_f32(safe) if safe.dtype == torch.float32 else safe.sqrt()
    return root.masked_fill(nonpositive, 0)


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
    if len({reference.device, estimate.device, paths.device, lengths.device}) != 1:
        raise ValueError("nsim requires all inputs on the same device")
    if step_window < 0 or channel_window < 0:
        raise ValueError("step_window and channel_window must be non-negative")
    with _cuda_device_guard(reference.device):
        return _nsim_impl(
            reference,
            estimate,
            paths,
            lengths,
            lanes=lanes,
            steps=steps,
            bins=bins,
            step_window=step_window,
            channel_window=channel_window,
            trace=trace,
        )


def _nsim_impl(
    reference: Tensor,
    estimate: Tensor,
    paths: Tensor,
    lengths: Tensor,
    *,
    lanes: int,
    steps: int,
    bins: int,
    step_window: int,
    channel_window: int,
    trace: dict[str, Tensor] | None,
) -> Tensor:
    invalid_lengths = (lengths < 0) | (lengths > steps)
    host_checked = (
        lengths.device.type == "cpu"
        and not torch._C._functorch.is_batchedtensor(invalid_lengths)
        and not torch.compiler.is_compiling()
    )
    if host_checked and invalid_lengths.any():
        raise ValueError("lengths must be between 0 and the path length")
    if not steps or not bins or not step_window or not channel_window:
        empty = (
            reference[:, :0, :0].sum(dim=(1, 2))
            + estimate[:, :0, :0].sum(dim=(1, 2))
        )
        if not host_checked:
            return torch.where(
                invalid_lengths, empty.new_full((), float("nan")), empty
            )
        return empty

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
    count = lengths.clamp_min(1).to(products.dtype) * bins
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
    similarity = pre_clamp.clamp(0, 1)
    if not host_checked:
        return torch.where(
            invalid_lengths, similarity.new_full((), float("nan")), similarity
        )
    return similarity


def reduce_channels(distances: Tensor, reduction: str) -> Tensor:
    """Pool independent channel distances [B,C] without combining examples."""
    if reduction == "none":
        return distances
    if reduction == "mean":
        return distances.mean(dim=1)
    if reduction == "rms":
        channels = distances.size(1)
        if channels == 0:
            return distances[:, :0].sum(dim=1)
        peak = (
            torch.autograd.forward_ad.unpack_dual(distances)
            .primal.detach()
            .abs()
            .amax(dim=1, keepdim=True)
        )
        finfo = torch.finfo(distances.dtype)
        low = math.sqrt(finfo.tiny * channels) * 16.0
        high = math.sqrt(finfo.max / channels) / 16.0
        need_scale = torch.isfinite(peak) & (peak > 0) & ((peak < low) | (peak > high))
        scale = torch.where(need_scale, peak, peak.new_ones(()))
        wide = torch.promote_types(distances.dtype, torch.float64)
        scaled = distances.to(wide) / scale.to(wide)
        safe = (_sqrt(scaled.square().mean(dim=1)) * scale.squeeze(1).to(wide)).to(
            distances.dtype
        )
        raw_in = torch.where(need_scale, distances.new_zeros(()), distances)
        raw = _sqrt(raw_in.square().mean(dim=1))
        return torch.where(need_scale.squeeze(1), safe, raw)
    raise ValueError("reduction must be 'mean', 'rms' or 'none'")
