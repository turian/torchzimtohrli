# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from google/zimtohrli bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94
# (WindowMean and NSIMImpl) for differentiable, padded PyTorch batches.
"""Similarity on a supplied alignment, followed by optional channel pooling."""

import math
from itertools import accumulate

import torch
from torch import Tensor
from torch.autograd import forward_ad

from ._inputs import _compiler_disable, _cuda_device_guard, _is_batched, _is_vmap_tensor

STRUCTURE_FLOOR = 0.6325126087671703

# Below PyTorch's parallel grain of 32,768, and a multiple of every vector width.
_POW_BLOCK = 16_384

# The CUDA form of _loop_trailing_sum: one thread per line of [before, length, after],
# with the same binary32 additions and subtractions in the same order.
_SUM_SOURCE = r"""
extern "C" __global__ void trailing_sum(
    const float* values, float* output, int lines, int length, int after, int width
) {
    int line = blockIdx.x * blockDim.x + threadIdx.x;
    if (line >= lines) return;
    int start = line / after * length * after + line % after;
    const float* v = values + start;
    float* out = output + start;
    float running = v[0];
    out[0] = running;
    for (int t = 1; t < length; ++t) {
        running += v[t * after];
        out[t * after] = running;
    }
    // Descending, so the prefix that we subtract is still in place.
    for (int t = length - 1; t >= width; --t)
        out[t * after] -= out[(t - width) * after];
}
"""

# The transpose of gathering frames along a path. One thread owns each band of a
# lane and adds its steps in path order. PyTorch's scatter_add_ uses atomic
# additions, so a frame that a path visits three times could sum in any order.
_REPEAT_SOURCE = r"""
extern "C" __global__ void repeat_sum(
    const float* grad, const long long* index, float* output,
    int lines, int steps, int frames, int bins
) {
    int line = blockIdx.x * blockDim.x + threadIdx.x;
    if (line >= lines) return;
    long long lane = line / bins, bin = line % bins;
    float* out = output + lane * frames * bins + bin;
    for (int t = 0; t < steps; ++t)
        out[index[lane * steps + t] * bins] += grad[(lane * steps + t) * bins + bin];
}
"""


def _is_mapped(tensor: Tensor) -> bool:
    # _is_vmap_tensor also finds a batch under an outer grad. _is_batched still
    # works if a PyTorch release drops the wrapper helpers it needs.
    return _is_batched(tensor) or _is_vmap_tensor(tensor)


def _window_sum(values: Tensor, width: int, dim: int, *, leading: bool) -> Tensor:
    size = values.size(dim)
    if size == 0:
        return values.clone()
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


def _loop_trailing_sum(values: Tensor, width: int, dim: int) -> Tensor:
    prefix = torch.stack(tuple(accumulate(values.unbind(dim))), dim=dim)
    if width >= values.size(dim):
        return prefix
    head = prefix.narrow(dim, 0, width)
    tail = prefix.narrow(dim, width, values.size(dim) - width)
    past = prefix.narrow(dim, 0, values.size(dim) - width)
    return torch.cat((head, tail - past), dim=dim)


def _kernel_trailing_sum(values: Tensor, width: int, dim: int) -> Tensor:
    from ._cuda_fused import _kernels

    trailing_sum, _ = _kernels(values.device, nsim=True)
    # A kernel reads memory and misses a lazy negation mark.
    values = values.resolve_neg().contiguous()
    output = torch.empty_like(values)
    length = values.size(dim)
    after = math.prod(values.shape[dim + 1 :])
    lines = values.numel() // length
    trailing_sum(
        grid=((lines + 255) // 256, 1, 1), block=(256, 1, 1),
        args=[values, output, lines, length, after, min(width, length)],
    )
    return output


class _TrailingSum(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(values: Tensor, width: int, dim: int, fused: bool) -> Tensor:
        # Keep the left-to-right float32 prefix-sum subtraction of Google C++
        # WindowMean (cpp/zimt/zimtohrli.h:395-481). Widening or switching to a
        # direct active-window sum changes prefix rounding; on the reported
        # 17-second valid-audio witness, direct active-window summation
        # differed from pinned Google C++ by 4.77e-7 (torchzimtohrli#289).
        with _cuda_device_guard(values.device):
            # Under vmap a tensor has no memory of its own to hand to a kernel.
            if (
                fused
                and values.is_cuda
                and values.dtype == torch.float32
                and 0 < values.numel() < 2**31
                and not _is_mapped(values)
            ):
                return _kernel_trailing_sum(values, width, dim)
            return _loop_trailing_sum(values, width, dim)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        _, width, dim, _ = inputs
        ctx.width = width
        ctx.dim = dim

    @staticmethod
    @_compiler_disable
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None, None, None]:
        # Differentiate strictly over the local window so large or non-finite
        # gradients at causally disconnected frames cannot cancel or poison.
        with _cuda_device_guard(grad_output.device):
            return _window_sum(grad_output, ctx.width, ctx.dim, leading=True), None, None, None

    @staticmethod
    def jvp(
        ctx, grad_values: Tensor | None, _grad_width: None, _grad_dim: None, _grad_fused: None
    ) -> Tensor | None:
        if grad_values is None:
            return None
        # PyTorch turns forward mode off while it calls this method. Without it,
        # an enclosing torch.func.jvp or jacfwd silently loses its tangent here.
        with _cuda_device_guard(grad_values.device), forward_ad._set_fwd_grad_enabled(True):
            return _window_sum(grad_values, ctx.width, ctx.dim, leading=False)


def _trailing_sum(values: Tensor, width: int, dim: int, *, fused: bool = False) -> Tensor:
    if width < 0:
        raise ValueError("width must be non-negative")
    dim = dim + values.ndim if dim < 0 else dim
    if values.size(dim) == 0:
        return values.clone()
    if width == 0:
        return values * 0
    return _TrailingSum.apply(values, width, dim, fused)


class _TakeFrames(torch.autograd.Function):
    """Gather [lanes, frames, bins] at [lanes, steps, 1] with a repeatable CUDA backward."""

    @staticmethod
    def forward(ctx, values: Tensor, index: Tensor) -> Tensor:
        ctx.save_for_backward(index)
        ctx.frames = values.size(1)
        return values.gather(1, index.expand(-1, -1, values.size(2)))

    @staticmethod
    @_compiler_disable
    def backward(ctx, grad: Tensor) -> tuple[Tensor, None]:
        from ._cuda_fused import _kernels, _plain_cotangent
        from ._resonator import _transforms_active

        (index,) = ctx.saved_tensors
        lanes, steps, bins = grad.shape
        with _cuda_device_guard(index.device):
            output = grad.new_zeros((lanes, ctx.frames, bins))
            if (
                torch.is_grad_enabled() or _transforms_active() or not _plain_cotangent(grad)
                or not grad.numel()
            ):
                # A kernel cannot follow these or launch on zero lanes, so keep PyTorch's operation.
                return output.scatter_add(1, index.expand(-1, -1, bins), grad), None
            _, repeat_sum = _kernels(index.device, nsim=True)
            lines = lanes * bins
            repeat_sum(
                grid=((lines + 255) // 256, 1, 1), block=(256, 1, 1),
                # A kernel reads memory and misses a lazy negation mark.
                args=[grad.resolve_neg().contiguous(), index.contiguous(), output,
                      lines, steps, ctx.frames, bins],
            )
            return output, None


def _take_frames(values: Tensor, index: Tensor, *, fused: bool) -> Tensor:
    if fused and values.is_cuda and values.dtype == torch.float32:
        from ._cuda_fused import reverse_only

        if reverse_only(values):
            return _TakeFrames.apply(values, index)
    return values.gather(1, index.expand(-1, -1, values.size(2)))


def _sqrt_f32(values: Tensor) -> Tensor:
    # Some CPU vector kernels miss the IEEE-754 binary32 square root by one
    # float32 step. Binary64 sqrt rounded back to binary32 has no double
    # rounding for any binary32 input, matching SSE2 sqrtps / IEEE sqrtf.
    return values.double().sqrt().float()


def _pow(values: Tensor, exponent: float) -> Tensor:
    # Google's exponents are binary32. A Python float exponent is binary64:
    # Torch 2.14 narrows it in its CPU vector kernel and Torch 2.16 does not,
    # which moves float32 results by one step. A tensor in the values' dtype
    # fixes the exponent for both, and for the derivative's exponent - 1.
    # float64 operands keep the binary64 exponent. A 0-dim CPU tensor serves
    # every device, so we pin it against torch.set_default_device.
    dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
    power = torch.tensor(exponent, dtype=dtype, device="cpu")
    # On CPU, PyTorch raises most elements with a vector routine and the
    # leftovers of each thread's share with std::pow, which can differ in the
    # last bit. A large batch splits over threads, so the same element could
    # get another value than when its pair is scored alone. One thread per
    # block leaves no leftovers in our [lanes, steps, 128] tensors. Under
    # torch.func.vmap, numel() counts one mapped example, so this does not
    # cover a large mapped batch of small examples.
    if values.is_cuda or values.numel() <= _POW_BLOCK:
        return values.pow(power)
    blocks = values.flatten().split(_POW_BLOCK)
    return torch.cat([block.pow(power) for block in blocks]).view_as(values)


def _sqrt(values: Tensor) -> Tensor:
    # Choose a zero gradient on nonpositive inputs. Mask the argument before
    # sqrt so padding, silent cells, and negative products cannot create NaN
    # or 0 * inf in backward.
    nonpositive = values <= 0
    safe = values.masked_fill(nonpositive, 1)
    root = _sqrt_f32(safe) if safe.dtype == torch.float32 else safe.sqrt()
    return root.masked_fill(nonpositive, 0)


def _nan_lanes(
    similarity: Tensor, invalid: Tensor, reference: Tensor, estimate: Tensor
) -> Tensor:
    """Return NaN, with NaN derivatives of every order, on invalid lanes."""
    # A constant NaN would leave a bad lane with all-zero derivatives, which a
    # caller of torch.func.grad or hessian cannot tell from real ones. NaN times
    # a sum only reaches the gradient, so we take exp, which every derivative
    # keeps. Valid lanes sum zeros and multiply by zero, so their backward never
    # multiplies by NaN.
    bad = invalid[:, None, None]
    total = sum(
        torch.where(bad, x, x.new_zeros(())).sum(dim=(1, 2)) for x in (reference, estimate)
    )
    factor = torch.where(
        invalid, similarity.new_full((), float("nan")), similarity.new_zeros(())
    )
    return torch.where(invalid, total.exp() * factor, similarity)


def _validate_nsim_metadata(
    reference: Tensor,
    estimate: Tensor,
    paths: Tensor,
    lengths: Tensor,
    *,
    step_window: int,
    channel_window: int,
) -> tuple[int, int, int, int, int]:
    """Validate nsim tensor metadata without performing any device-to-host scalar reads."""
    if not all(isinstance(t, Tensor) for t in (reference, estimate, paths, lengths)):
        raise TypeError("nsim requires torch.Tensor operands")
    if len({reference.device, estimate.device, paths.device, lengths.device}) != 1:
        raise ValueError("nsim requires all inputs on the same device")
    if (
        isinstance(step_window, bool)
        or isinstance(channel_window, bool)
        or not isinstance(step_window, int)
        or not isinstance(channel_window, int)
        or step_window < 0
        or channel_window < 0
    ):
        raise ValueError("step_window and channel_window must be non-negative")
    if reference.ndim != 3 or estimate.ndim != 3:
        raise ValueError("reference and estimate must be 3D [lanes, frames, bins] tensors")
    if paths.ndim != 3 or paths.size(-1) != 2:
        raise ValueError("paths must have shape [lanes, steps, 2]")
    if lengths.ndim != 1:
        raise ValueError("lengths must be a 1D [lanes] tensor")
    lanes = paths.size(0)
    if reference.size(0) != lanes or estimate.size(0) != lanes or lengths.size(0) != lanes:
        raise ValueError("reference, estimate, paths, and lengths must have matching lane counts")
    bins = reference.size(2)
    if estimate.size(2) != bins:
        raise ValueError("reference and estimate must have matching feature bins")
    if not reference.is_floating_point() or not estimate.is_floating_point():
        raise TypeError("reference and estimate must have floating-point dtypes")
    if reference.dtype != estimate.dtype:
        raise TypeError("reference and estimate must have matching dtypes")
    if paths.dtype != torch.long:
        raise TypeError("paths must have dtype torch.int64")
    if lengths.dtype != torch.long:
        raise TypeError("lengths must have dtype torch.int64")
    return lanes, reference.size(1), estimate.size(1), paths.size(1), bins


def validate_nsim_operands(
    reference: Tensor,
    estimate: Tensor,
    paths: Tensor,
    lengths: Tensor,
    *,
    step_window: int = 8,
    channel_window: int = 5,
    check_bounds: bool = True,
) -> None:
    """Validate nsim operands eagerly, optionally checking length and coordinate bounds.

    When ``check_bounds=False``, only tensor metadata (devices, ranks, shapes,
    dtypes, and window sizes) is checked, performing zero scalar reads.
    When ``check_bounds=True``, active path steps ``0 <= step < lengths[lane]``
    are also checked to satisfy ``0 <= lengths <= steps`` and
    ``0 <= path_a < T_a``, ``0 <= path_b < T_b`` before ``gather``.
    """
    _, frames_a, frames_b, steps, _ = _validate_nsim_metadata(
        reference,
        estimate,
        paths,
        lengths,
        step_window=step_window,
        channel_window=channel_window,
    )
    if not check_bounds:
        return
    with _cuda_device_guard(reference.device):
        invalid_lengths = (lengths < 0) | (lengths > steps)
        # Test is_compiling first: torch.compile cannot trace the mapped check.
        if torch.compiler.is_compiling() or _is_mapped(invalid_lengths):
            raise RuntimeError(
                "validate_nsim_operands(check_bounds=True) is not supported under vmap or torch.compile"
            )
        if invalid_lengths.any():
            raise ValueError("lengths must be between 0 and the path length")
        if steps > 0:
            valid_mask = torch.arange(steps, device=paths.device) < lengths[:, None]
            bad_a = (paths[..., 0] < 0) | (paths[..., 0] >= frames_a)
            bad_b = (paths[..., 1] < 0) | (paths[..., 1] >= frames_b)
            if (valid_mask & (bad_a | bad_b)).any():
                raise ValueError("active path coordinates must lie in [0, T_a) x [0, T_b)")


def nsim(
    reference: Tensor,
    estimate: Tensor,
    paths: Tensor,
    lengths: Tensor,
    *,
    step_window: int = 8,
    channel_window: int = 5,
    trace: dict[str, Tensor] | None = None,
    step_similarity_out: Tensor | None = None,
    validate_operands: bool = False,
    fused: bool = False,
) -> Tensor:
    """Return one similarity per lane using ordered path coordinates [L,P,2].

    Each lane supplies valid indices for its first lengths[lane] steps.
    Repeated indices contribute once for every occurrence in the path.

    Metadata checks (devices, ranks, matching lanes/bins, paths.shape[-1] == 2,
    and dtypes) always run without device-to-host scalar reads. On CPU eager
    calls or when ``validate_operands=True``, length and active coordinate
    bounds ``[0, T_a) x [0, T_b)`` are also validated eagerly before ``gather``.
    On production CUDA (``validate_operands=False``), no scalar reads occur;
    out-of-bounds lanes are masked before ``gather`` and yield ``NaN``, with
    ``NaN`` derivatives of every order with respect to ``reference`` and ``estimate``.

    ``fused=True`` takes the window sums in one CUDA kernel each, with the same bits,
    and adds the gradients of repeated frames in path order, so that they repeat.
    CPU, binary64 and mapped tensors keep the recorded operations.
    """
    lanes, frames_a, frames_b, steps, bins = _validate_nsim_metadata(
        reference,
        estimate,
        paths,
        lengths,
        step_window=step_window,
        channel_window=channel_window,
    )
    with _cuda_device_guard(reference.device):
        return _nsim_impl(
            reference,
            estimate,
            paths,
            lengths,
            lanes=lanes,
            frames_a=frames_a,
            frames_b=frames_b,
            steps=steps,
            bins=bins,
            step_window=step_window,
            channel_window=channel_window,
            trace=trace,
            step_similarity_out=step_similarity_out,
            validate_operands=validate_operands,
            fused=fused,
        )


def _nsim_impl(
    reference: Tensor,
    estimate: Tensor,
    paths: Tensor,
    lengths: Tensor,
    *,
    lanes: int,
    frames_a: int,
    frames_b: int,
    steps: int,
    bins: int,
    step_window: int,
    channel_window: int,
    trace: dict[str, Tensor] | None,
    step_similarity_out: Tensor | None,
    validate_operands: bool,
    fused: bool,
) -> Tensor:
    invalid_lengths = (lengths < 0) | (lengths > steps)
    # Test is_compiling first: torch.compile cannot trace the mapped check.
    is_transformed = torch.compiler.is_compiling() or _is_mapped(invalid_lengths)
    if validate_operands and is_transformed:
        raise RuntimeError(
            "nsim(..., validate_operands=True) is not supported under vmap or torch.compile"
        )
    host_checked = validate_operands or (
        lengths.device.type == "cpu" and not is_transformed
    )
    if host_checked and invalid_lengths.any():
        raise ValueError("lengths must be between 0 and the path length")
    if steps > 0:
        valid_mask = torch.arange(steps, device=paths.device) < lengths[:, None]
        bad_a = (paths[..., 0] < 0) | (paths[..., 0] >= frames_a)
        bad_b = (paths[..., 1] < 0) | (paths[..., 1] >= frames_b)
        invalid_coords = (valid_mask & (bad_a | bad_b)).any(dim=1)
    else:
        valid_mask = None
        bad_a = bad_b = None
        invalid_coords = torch.zeros_like(invalid_lengths)
    if host_checked and invalid_coords.any():
        raise ValueError("active path coordinates must lie in [0, T_a) x [0, T_b)")
    invalid_lanes = invalid_lengths | invalid_coords

    if (
        not steps
        or not bins
        or not step_window
        or not channel_window
        or not frames_a
        or not frames_b
    ):
        empty = (
            reference[:, :0, :0].sum(dim=(1, 2))
            + estimate[:, :0, :0].sum(dim=(1, 2))
        )
        if not host_checked:
            return _nan_lanes(empty, invalid_lanes, reference, estimate)
        return empty

    assert valid_mask is not None and bad_a is not None and bad_b is not None
    valid = valid_mask[..., None]
    safe_a = paths[..., :1].masked_fill(~valid | bad_a[..., None], 0)
    safe_b = paths[..., 1:].masked_fill(~valid | bad_b[..., None], 0)
    a = _take_frames(reference, safe_a, fused=fused).masked_fill(~valid, 0)
    b = _take_frames(estimate, safe_b, fused=fused).masked_fill(~valid, 0)

    # Only the leading boundary is incomplete. The denominator is the
    # complete window size after capping to the lane's unpadded dimensions.
    area = lengths.clamp(1, step_window) * min(channel_window, bins)
    reciprocal = area.double().reciprocal().to(reference.dtype)[:, None, None]

    def mean(values: Tensor) -> Tensor:
        # Pass the keyword only when set, so that a replacement may take three arguments.
        options = {"fused": True} if fused else {}
        rows = _trailing_sum(values, step_window, 1, **options)
        windows = _trailing_sum(rows, channel_window, 2, **options)
        return (windows * reciprocal).masked_fill(~valid, 0)

    mean_a, mean_b = mean(a), mean(b)
    # Every cell uses its own mean before a second window is applied.
    da, db = a - mean_a, b - mean_b
    var_a, var_b, cov = mean(da.square()), mean(db.square()), mean(da * db)

    c1, c3 = 26.426389124321354, 1.9522719384622791
    numerator = 2 * _sqrt(mean_a * mean_b) + c1
    intensity = _pow(numerator / (mean_a.abs() + mean_b.abs() + c1), 1.0500187278772866)
    structure_base = (cov + c3) / (_sqrt(var_a) * _sqrt(var_b) + c3)
    structure = _pow(structure_base.clamp_min(STRUCTURE_FLOOR), 0.25808223975919764)

    # Google widens each factor before multiplying, then narrows the quotient
    # to float before clamping the similarity. The caller computes 1 - NSIM.
    products = (intensity.double() * structure.double()).masked_fill(~valid, 0)
    count = lengths.clamp_min(1).to(products.dtype) * bins
    pre_clamp = (products.sum(dim=(1, 2)) / count).to(reference.dtype)
    if step_similarity_out is not None:
        # Observe the actual products without changing the reduction above.
        means = products.detach().mean(dim=-1)
        step_similarity_out.copy_(means.masked_fill(~valid_mask, float("nan")))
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
    # Exact NSIM never exceeds 1 (Cauchy-Schwarz and the AM-GM inequality), so the
    # clamp only removes binary32 rounding. Keep its value, but differentiate the
    # unclamped similarity: Torch 2.14 and later give the clamp a zero slope at 1,
    # which silently erased the whole gradient of a small degradation.
    similarity = pre_clamp.clamp(0, 1).detach() + (pre_clamp - pre_clamp.detach())
    if not host_checked:
        return _nan_lanes(similarity, invalid_lanes, reference, estimate)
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
