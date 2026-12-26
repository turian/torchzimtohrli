"""Prediction-first functional scoring, keyword-only diagnostics, and MOS mapping."""

import math
from typing import Literal, NamedTuple, overload

import torch
from torch import Tensor

from ._api import _compiler_disable, _score
from ._inputs import (
    _autocast_disabled, _check_pair, _cuda_device_guard, _is_vmap_tensor, _outside_functionalize,
)
from ._nsim import reduce_channels
from ._perceptual import _BLOCK

# Google Zimtohrli approximate MOS mapping from pinned cpp/zimt/mos.h
# (google/zimtohrli bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94, Apache-2.0):
#   mos_params = {1.000e+00, -6.799e-09, 6.487e+01}
#   sigmoid(x) = a / (b + exp(c * x))
#   MOS(d) = 1.0 + 4.0 * sigmoid(d) / sigmoid(0)
# Rewritten as 1.0 + 4.0 * ((1.0 + b) * exp(-c * d)) / (1.0 + b * exp(-c * d))
# so large non-negative distances decay smoothly to 1.0 without exp overflow
# or NaN backward gradients.
_MOS_B = -6.799e-9
_MOS_C = 64.87
_MOS_ZERO_CROSSING_RECIPROCAL = 1.0 + _MOS_B


class ZimtohrliDetails(NamedTuple):
    """Detailed Zimtohrli dissimilarity, approximate MOS, and per-channel scores.

    Returned by :func:`zimtohrli_details` (strictly keyword-only
    ``reference=...``, ``degraded=...``). ``distance`` and ``mos`` share the
    leading example shape (scalar for a single clip, ``(B,)`` for ``(B, C, T)``
    with ``channel_dim=-2``). ``channel_distances`` preserves the unreduced
    per-channel dissimilarity tensor (shape ``(..., C)`` when ``channel_dim``
    is specified, or ``(..., 1)`` when ``channel_dim is None``).
    ``sample_rate`` records the validated sample rate in Hz (``48_000``).
    """

    distance: Tensor
    mos: Tensor
    channel_distances: Tensor
    sample_rate: int


class AlignmentWindows(NamedTuple):
    """Step-weighted diagnostics on one clock, indexed by example, channel and window."""

    step_counts: Tensor
    visited_frames: Tensor
    total_frames: Tensor
    mean_similarity: Tensor

    @property
    def has_steps(self) -> Tensor:
        """A nonempty window can still have unvisited frame labels."""
        return self.step_counts > 0


class ZimtohrliAlignment(NamedTuple):
    """The ordered frame pairs and detached similarities from a single scoring pass.

    The first ``lengths`` entries per channel are valid. The last axis of
    ``paths`` holds (reference, degraded) indices. Padding has indices -1
    and NaN similarity. Frame i has sample label i * hop_samples.
    """

    paths: Tensor
    lengths: Tensor
    step_similarity: Tensor
    sample_count: int
    hop_samples: int

    @property
    def valid_steps(self) -> Tensor:
        return torch.arange(self.paths.size(-2), device=self.paths.device) < self.lengths[..., None]

    @property
    def last_frames(self) -> Tensor:
        """Last visited (reference, degraded) pair per example and channel."""
        index = (self.lengths - 1)[..., None, None].expand(*self.lengths.shape, 1, 2)
        return self.paths.gather(-2, index).squeeze(-2)

    def windows(
        self, count: int, *, clock: Literal["reference", "degraded", "later"]
    ) -> AlignmentWindows:
        """Group steps in equal half-open intervals on an explicit sample clock.

        Each step has equal weight, including repeats. The later clock groups
        by the larger index and measures progress on the joint path. The
        mean is the unclamped similarity over steps and bands, with NaN
        for empty cells. It retains global scaling and trailing context.
        """
        if type(count) is not int:
            raise TypeError("count must be an integer")
        if not 1 <= count <= self.sample_count:
            raise ValueError("count must be between one and the number of samples")
        if clock == "reference":
            frames = self.paths[..., 0]
        elif clock == "degraded":
            frames = self.paths[..., 1]
        elif clock == "later":
            frames = self.paths.amax(-1)
        else:
            raise ValueError("clock must be 'reference', 'degraded' or 'later'")

        # First frame label at or beyond each boundary, using integer sample
        # arithmetic even when the sample count is not divisible by count.
        edges = torch.arange(count + 1, device=frames.device) * self.sample_count
        stride = count * self.hop_samples
        starts = (edges + stride - 1) // stride
        valid = self.valid_steps
        ordered = frames.masked_fill(~valid, self.sample_count)
        boundaries = starts.expand(*self.lengths.shape, count + 1).contiguous()
        offsets = torch.searchsorted(ordered, boundaries)
        counts = offsets.diff(dim=-1)
        # Each axis starts at zero and advances by zero or one per step.
        end = frames.gather(-1, (self.lengths - 1).unsqueeze(-1)) + 1
        visited = torch.minimum(starts, end).diff(dim=-1)
        sums = self.step_similarity.masked_fill(~valid, 0).cumsum(-1)
        prefix = torch.nn.functional.pad(sums, (1, 0))
        totals = prefix.gather(-1, offsets).diff(dim=-1)
        means = (totals / counts.clamp_min(1)).masked_fill(counts == 0, float("nan"))
        return AlignmentWindows(counts, visited, starts.diff().expand_as(counts), means)


def _check_fs(fs: int) -> None:
    if isinstance(fs, bool) or not isinstance(fs, int):
        raise TypeError("fs must be an integer sample rate in Hz")
    if fs != 48_000:
        raise ValueError("fs must be 48000 Hz")


def _check_channel_dim_arg(channel_dim: int | None) -> None:
    if channel_dim is not None and (type(channel_dim) is not int or channel_dim == -1):
        raise ValueError("channel_dim must be None or an integer axis other than -1")


def _check_channel_reduction(channel_reduction: str) -> None:
    if not isinstance(channel_reduction, str):
        raise TypeError("channel_reduction must be a string")
    if channel_reduction not in ("mean", "rms"):
        raise ValueError("channel_reduction must be 'mean' or 'rms'")


def _check_backend(backend: str) -> None:
    if not isinstance(backend, str):
        raise TypeError("backend must be a string")
    if backend not in ("auto", "torch", "cuda_fused"):
        raise ValueError("backend must be 'auto', 'torch' or 'cuda_fused'")


@overload
def zimtohrli_to_mos(distance: Tensor) -> Tensor: ...


@overload
def zimtohrli_to_mos(distance: float) -> float: ...


def zimtohrli_to_mos(distance: Tensor | float) -> Tensor | float:
    """Map non-negative Zimtohrli dissimilarity to Google's approximate 1-5 MOS scale.

    Implements the monotonic logistic curve from pinned Google C++ ``cpp/zimt/mos.h``
    (``bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94``): ``0.0`` maps to ``5.0`` and
    larger dissimilarities decay smoothly toward ``1.0``.

    This mapping is an approximate reference curve calibrated on upstream v0.1.5
    settings. For corpus evaluation or statistical reporting, prefer raw
    ``1 - NSIM`` scores with rank-order metrics (Spearman) or ITU-T P.1401
    monotonic fitting.
    """
    if isinstance(distance, bool):
        raise TypeError("distance must be a floating-point torch.Tensor or real number")
    if isinstance(distance, (int, float)):
        try:
            value = float(distance)
        except OverflowError as exc:
            raise ValueError("distance must be finite and non-negative") from exc
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("distance must be finite and non-negative")
        exp_neg = math.exp(-_MOS_C * value)
        return 1.0 + 4.0 * (_MOS_ZERO_CROSSING_RECIPROCAL * exp_neg) / (1.0 + _MOS_B * exp_neg)
    if not isinstance(distance, Tensor) or distance.is_nested or distance.layout != torch.strided:
        raise TypeError("distance must be a dense strided floating-point torch.Tensor or real number")
    if not distance.is_floating_point():
        raise TypeError("distance must have a floating-point dtype")
    if distance.device.type == "mps":
        raise ValueError(
            "distance must be on CPU or CUDA; Apple Silicon MPS is currently "
            "unsupported because zimtohrli_to_mos uses float64 arithmetic "
            "— move tensors with .cpu() before mapping"
        )
    if distance.device.type not in ("cpu", "cuda"):
        raise ValueError(
            f"distance must be on CPU or CUDA, got {distance.device.type!r}; "
            "move tensors with .cpu() before mapping"
        )
    with _cuda_device_guard(distance.device), _autocast_disabled(distance.device):
        if distance.numel() == 0:
            return distance.clone()
        if not torch.compiler.is_compiling() and not _is_vmap_tensor(distance):
            primal = torch.autograd.forward_ad.unpack_dual(distance).primal.detach()
            lo, hi = torch.aminmax(primal)
            if not (torch.isfinite(lo) & torch.isfinite(hi)) or not (lo >= 0):
                raise ValueError("distance must be finite and non-negative")
        exp_neg = torch.exp((-_MOS_C) * distance.double())
        mos = 1.0 + 4.0 * (_MOS_ZERO_CROSSING_RECIPROCAL * exp_neg) / (1.0 + _MOS_B * exp_neg)
        return mos.to(dtype=distance.dtype)


def _prepare_lanes(
    preds: Tensor,
    target: Tensor,
    fs: int,
    *,
    channel_dim: int | None = None,
    preds_name: str = "preds (estimate)",
    target_name: str = "target (reference)",
    roles: str = "target = reference, preds = estimate",
) -> tuple[Tensor, Tensor, tuple[int, ...], int]:
    """Check public operands and return reference-first [B, C, T] lanes, example shape, and channels."""
    _check_fs(fs)
    _check_channel_dim_arg(channel_dim)
    for name, signal in ((preds_name, preds), (target_name, target)):
        if not isinstance(signal, Tensor) or signal.is_nested or signal.layout != torch.strided:
            raise TypeError(f"{name} must be a dense strided tensor")
        if signal.ndim == 0 or signal.numel() == 0:
            raise ValueError(f"{name} must have nonempty shape (..., time)")
    if preds.shape != target.shape:
        raise RuntimeError(f"{preds_name} and {target_name} must have the same shape")
    if channel_dim is not None:
        if (
            not -preds.ndim <= channel_dim < preds.ndim
            or channel_dim % preds.ndim == preds.ndim - 1
            or preds.size(channel_dim) not in (1, 2)
        ):
            raise ValueError("channel_dim must select one or two channels before the time axis")
        preds_view = preds.movedim(channel_dim, -2)
        target_view = target.movedim(channel_dim, -2)
        example_shape = tuple(preds_view.shape[:-2])
        channels = int(preds_view.shape[-2])
    else:
        preds_view = preds
        target_view = target
        example_shape = tuple(preds.shape[:-1])
        channels = 1
    try:
        # Validate dtype, device, extent, gradient budget and sample bounds before reshape.
        _, samples = _check_pair(target_view, preds_view)
        batch = math.prod(example_shape)
        return (
            target_view.reshape(batch, channels, samples),
            preds_view.reshape(batch, channels, samples),
            example_shape,
            channels,
        )
    except (TypeError, ValueError) as error:
        # Preserve the original object, including any specialized constructor.
        if type(error) in (TypeError, ValueError):
            error.args = (f"{error} ({roles})",)
        else:
            error.add_note(roles)
        raise


def _prepare_waveforms(preds: Tensor, target: Tensor, fs: int) -> tuple[Tensor, Tensor]:
    """Check public operands and return reference-first mono lanes."""
    reference, estimate, _, _ = _prepare_lanes(preds, target, fs)
    return reference, estimate


@_compiler_disable
@_outside_functionalize
def zimtohrli(
    preds: Tensor,
    target: Tensor,
    fs: int = 48_000,
    *,
    channel_dim: int | None = None,
    channel_reduction: str = "mean",
    backend: str = "auto",
) -> Tensor:
    """Return full-reference Zimtohrli psychoacoustic dissimilarity scores (lower is closer).

    Follows the PyTorch/TorchMetrics ``(preds, target)`` positional convention:
    pass the predicted/degraded audio first and the clean reference second
    (``higher_is_better=False``).

    Both inputs must have the same shape ``(..., time)``, device (CPU or CUDA),
    and ``float32`` dtype, with finite samples in ``[-1, 1]`` at 48,000 Hz.
    When ``channel_dim is None`` (default), every leading index identifies an
    independent mono waveform and the result preserves all leading dimensions.
    When ``channel_dim`` selects a 1- or 2-channel axis before the time axis
    (for example ``channel_dim=-2`` for ``(B, C, T)`` stereo batches), each
    channel is scored independently and pooled per example with
    ``channel_reduction`` (``"mean"`` or ``"rms"``), removing the channel axis.

    The default ``backend="auto"`` uses fused CUDA kernels for compatible calls
    with at least 4,096 samples, or at least 256 when tracking gradients in
    ordinary reverse mode. CPU, shorter clips, and other derivatives use
    ``"torch"``. Explicit ``"cuda_fused"`` requires CUDA and rejects gradient
    tracking. Under ``torch.compile``, scoring executes
    eagerly across a clean graph break. With ``fullgraph=True``, compiled
    code that calls this function raises ``torch._dynamo.exc.Unsupported``.
    Compiling this function itself raises ``RuntimeError`` from PyTorch 2.13,
    runs eagerly from 2.7 to 2.12 and raises ``torch._dynamo.exc.Unsupported``
    before 2.7.
    """
    _check_channel_reduction(channel_reduction)
    _check_backend(backend)
    if channel_dim is None:
        reference, estimate = _prepare_waveforms(preds, target, fs)
        example_shape = tuple(preds.shape[:-1])
    else:
        reference, estimate, example_shape, _ = _prepare_lanes(
            preds, target, fs, channel_dim=channel_dim
        )
    with _cuda_device_guard(reference.device), _autocast_disabled(reference.device):
        values, _ = _score(reference, estimate, backend=backend)
        if channel_dim is not None:
            values = reduce_channels(values, channel_reduction)
        return values.reshape(example_shape)


@overload
def zimtohrli_details(
    *, reference: Tensor, degraded: Tensor, fs: int = 48_000, channel_dim: int | None = None,
    channel_reduction: str = "mean", backend: str = "auto", return_alignment: Literal[False] = False,
) -> ZimtohrliDetails: ...


@overload
def zimtohrli_details(
    *, reference: Tensor, degraded: Tensor, fs: int = 48_000, channel_dim: int | None = None,
    channel_reduction: str = "mean", backend: str = "auto", return_alignment: Literal[True],
) -> tuple[ZimtohrliDetails, ZimtohrliAlignment]: ...


@overload
def zimtohrli_details(
    *, reference: Tensor, degraded: Tensor, fs: int = 48_000, channel_dim: int | None = None,
    channel_reduction: str = "mean", backend: str = "auto", return_alignment: bool,
) -> ZimtohrliDetails | tuple[ZimtohrliDetails, ZimtohrliAlignment]: ...


@_compiler_disable
@_outside_functionalize
def zimtohrli_details(
    *,
    reference: Tensor,
    degraded: Tensor,
    fs: int = 48_000,
    channel_dim: int | None = None,
    channel_reduction: str = "mean",
    backend: str = "auto",
    return_alignment: bool = False,
) -> ZimtohrliDetails | tuple[ZimtohrliDetails, ZimtohrliAlignment]:
    """Return detailed Zimtohrli dissimilarity, approximate MOS, and per-channel scores.

    All arguments are strictly keyword-only (``reference=...``,
    ``degraded=...``) so DSP callers cannot accidentally swap the asymmetric
    reference and degraded signals positionally. Inputs follow the same
    48,000 Hz dense ``float32`` ``[-1, 1]`` contract as :func:`zimtohrli`.

    Returns a :class:`ZimtohrliDetails` named tuple with fields ``distance``,
    ``mos``, ``channel_distances``, and ``sample_rate``. When ``channel_dim``
    selects a 1- or 2-channel axis (for example ``channel_dim=-2`` on
    ``(B, 2, T)``), ``distance`` and ``mos`` have shape ``(B,)`` pooled with
    ``channel_reduction`` (``"mean"`` or ``"rms"``), while ``channel_distances``
    retains the unreduced ``(B, 2)`` per-channel dissimilarities.

    With ``return_alignment=True``, return ``(details, alignment)`` from
    the same pass. The detached alignment keeps the channel axis even for
    mono. Use ``alignment.windows(16, clock="reference")`` to count steps
    assigned to each sixteenth. An empty window has no similarity estimate.
    """
    if type(return_alignment) is not bool:
        raise TypeError("return_alignment must be a bool")
    _check_channel_reduction(channel_reduction)
    _check_backend(backend)
    ref_lanes, est_lanes, example_shape, channels = _prepare_lanes(
        degraded,
        reference,
        fs,
        channel_dim=channel_dim,
        preds_name="degraded (estimate)",
        target_name="reference",
        roles="reference = reference, degraded = estimate",
    )
    with _cuda_device_guard(ref_lanes.device), _autocast_disabled(ref_lanes.device):
        values, trace = _score(ref_lanes, est_lanes, backend=backend, diagnostics=return_alignment)
        channel_distances = values.reshape((*example_shape, channels))
        pooled = (
            reduce_channels(values, channel_reduction).reshape(example_shape)
            if channel_dim is not None
            else values.reshape(example_shape)
        )
        mos = zimtohrli_to_mos(pooled)
        details = ZimtohrliDetails(
            distance=pooled,
            mos=mos,
            channel_distances=channel_distances,
            sample_rate=fs,
        )
        if not return_alignment:
            return details
        assert trace is not None
        lengths = trace.lengths.reshape(channel_distances.shape)
        paths = trace.paths.reshape(*lengths.shape, -1, 2)
        valid = torch.arange(paths.size(-2), device=paths.device) < lengths[..., None]
        return details, ZimtohrliAlignment(
            paths.masked_fill(~valid[..., None], -1),
            lengths,
            trace.step_similarity.reshape(*lengths.shape, -1),
            ref_lanes.size(-1),
            _BLOCK,
        )
