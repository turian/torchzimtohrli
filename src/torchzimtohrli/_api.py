"""Reference-first waveform scoring, with independent batch and channel lanes."""

from dataclasses import dataclass
import warnings

import torch
from torch import Tensor

from ._alignment import align
from ._filterbank import frame_energy
from ._inputs import _cuda_device_guard, prepare_pair
from ._nsim import nsim, reduce_channels
from ._perceptual import perceptual, scale_pair
from ._resonator import drive


@dataclass(frozen=True)
class _Diagnostics:
    """Lane i corresponds to batch i // C and channel i % C.

    The drive and energy tensors hold all reference lanes followed by all
    estimate lanes. Only the first lengths[i] pairs in paths[i] are valid.
    """

    drive: Tensor
    energy: Tensor
    reference: Tensor
    estimate: Tensor
    scaled_reference: Tensor
    scaled_estimate: Tensor
    paths: Tensor
    lengths: Tensor
    similarity: Tensor
    distances: Tensor


def _forward_backend(pcm: Tensor, chunk_size: int | None) -> str:
    """Avoid compilation for small calls and preserve both modes of autograd."""
    if not pcm.is_cuda or pcm.shape[-1] < 4096 or chunk_size is not None:
        return "torch"
    from ._cuda_fused import available, needs_grad

    if needs_grad(pcm) or not available(pcm.device):
        return "torch"
    return "cuda_fused"


def _score(
    reference: Tensor,
    estimate: Tensor,
    *,
    diagnostics: bool = False,
    backend: str = "auto",
    chunk_size: int | None = None,
) -> tuple[Tensor, _Diagnostics | None]:
    """Run the same stages for a single pair, a batch and diagnostic replay."""
    if reference.device != estimate.device:
        raise ValueError("reference and estimate must be on the same device")
    batch, channels, samples = reference.shape
    # A caller's mixed-precision context must not silently alter the profile.
    with _cuda_device_guard(reference.device), torch.autocast(
        device_type=reference.device.type, enabled=False
    ):
        combined = torch.cat((reference.flatten(0, 1), estimate.flatten(0, 1)))
        if backend == "auto":
            backend = _forward_backend(combined, chunk_size)
        if backend == "cuda_fused":
            from ._cuda_fused import frontend

            if chunk_size is not None:
                raise ValueError("cuda_fused requires complete waveforms")
            signal, energy = frontend(combined)
            del combined
        elif backend == "torch":
            signal = drive(combined, chunk_size=chunk_size)
            del combined
            energy = frame_energy(signal, chunk_size=chunk_size)
        else:
            raise ValueError("backend must be 'auto', 'torch' or 'cuda_fused'")
        a, b = perceptual(energy, samples).chunk(2)
        scaled_a, scaled_b = scale_pair(a, b)
        # Only the discrete route is held fixed. NSIM gathers the connected
        # scaled tensors, including any repeated positions along the route.
        with torch.no_grad():
            if backend == "cuda_fused":
                paths, lengths = align(scaled_a, scaled_b, fused=True)
            else:
                paths, lengths = align(scaled_a, scaled_b)
        similarity = nsim(scaled_a, scaled_b, paths, lengths)
        distances = (1 - similarity).reshape(batch, channels)
        if not torch.isfinite(distances).all():
            raise FloatingPointError("nonfinite channel distance")

    if not diagnostics:
        return distances, None
    return distances, _Diagnostics(
        signal, energy, a, b, scaled_a, scaled_b, paths, lengths, similarity, distances
    )


def _diagnose(
    reference: Tensor, estimate: Tensor, *, chunk_size: int | None = None
) -> _Diagnostics:
    """Retain intermediate operands for a [B,C,T] development probe at 48 kHz."""
    a, b = prepare_pair(
        reference, estimate, batched=True, sample_rate=48_000, reduction="none"
    )
    _, trace = _score(a, b, diagnostics=True, chunk_size=chunk_size)
    assert trace is not None
    return trace


def _distance(
    reference: Tensor,
    estimate: Tensor,
    *,
    sample_rate: int,
    reduction: str,
    batched: bool,
) -> Tensor:
    a, b = prepare_pair(
        reference, estimate, batched=batched, sample_rate=sample_rate, reduction=reduction
    )
    with _cuda_device_guard(a.device):
        distances, _ = _score(a, b)
        result = reduce_channels(distances, reduction)
        return result if batched else result[0]


_COMPILE_DISABLE_REASON = (
    "torchzimtohrli executes eagerly to preserve its exact numerical profile "
    "and CUDA kernel dispatch"
)


def _compiler_disable(fn):
    """Apply torch.compiler.disable without leaking import-time warnings.filters changes."""
    with warnings.catch_warnings():
        return torch.compiler.disable(fn, reason=_COMPILE_DISABLE_REASON)


@_compiler_disable
def distance(
    reference: Tensor,
    estimate: Tensor,
    *,
    sample_rate: int = 48_000,
    reduction: str = "mean",
) -> Tensor:
    """Score matched [T] or [C,T] float32 waveforms at 48 kHz in [-1,1].

    Return a scalar channel mean or RMS, or a [C] tensor for reduction="none".
    Lower raw distance indicates greater similarity according to the metric.
    Under ``torch.compile``, scoring executes eagerly across a clean graph
    break (``fullgraph=True`` raises an unsupported graph-break error).
    """
    return _distance(
        reference, estimate, sample_rate=sample_rate, reduction=reduction, batched=False
    )


@_compiler_disable
def distance_batch(
    reference: Tensor,
    estimate: Tensor,
    *,
    sample_rate: int = 48_000,
    reduction: str = "mean",
) -> Tensor:
    """Score matched [B,C,T] float32 waveforms at 48 kHz in [-1,1].

    Return [B] channel means or RMS values, or [B,C] for reduction="none".
    We score each mono or stereo example independently. Under ``torch.compile``,
    scoring executes eagerly across a clean graph break (``fullgraph=True``
    raises an unsupported graph-break error).
    """
    return _distance(
        reference, estimate, sample_rate=sample_rate, reduction=reduction, batched=True
    )
