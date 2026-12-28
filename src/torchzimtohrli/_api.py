"""Reference-first waveform scoring, with independent batch and channel lanes."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ._alignment import align
from ._filterbank import frame_energy
from ._inputs import (
    _autocast_disabled,
    _compiler_disable,
    _cuda_device_guard,
    _is_functorch_wrapped,
    _needs_grad,
    _outside_functionalize,
    check_recorded,
    prepare_pair,
)
from ._nsim import nsim, reduce_channels
from ._perceptual import perceptual, scale_pair
from ._resonator import _adjoint_operands, _refuse_extra_score, drive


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
    step_similarity: Tensor


# Training repeats one shape many times, and the recorded graph costs about
# 0.8 ms per sample at any batch size, so the kernels soon repay their compilation.
_MIN_GRADIENT_SAMPLES = 256


def _forward_backend(pcm: Tensor, chunk_size: int | None) -> str:
    """Avoid compilation for small calls and for derivatives the kernels cannot track."""
    if not pcm.is_cuda or chunk_size is not None:
        return "torch"
    # torch.func.grad and jvp wrap every tensor made inside them, also from plain
    # inputs. A wrapper has no memory for a kernel to read, and it can hide a
    # gradient that an outer transform or ordinary autograd still needs.
    if _is_functorch_wrapped(pcm):
        return "torch"
    from ._cuda_fused import (
        _SILENT_REASONS,
        _UNAVAILABLE,
        _strict_cuda_fused,
        _unavailable_reason,
        _warn_fallback_once,
        available,
        needs_grad,
        reverse_only,
    )

    tracked = needs_grad(pcm)
    if pcm.shape[-1] < (_MIN_GRADIENT_SAMPLES if tracked else 4096):
        return "torch"
    if tracked and not reverse_only(pcm):
        return "torch"
    if not available(pcm.device):
        reason = _unavailable_reason(pcm.device)
        if _strict_cuda_fused():
            raise RuntimeError(reason or _UNAVAILABLE)
        if reason is not None and reason not in _SILENT_REASONS:
            _warn_fallback_once(pcm.device, reason)
        return "torch"
    # A tensor subclass can keep its data in other tensors and have no address itself.
    if not pcm.data_ptr():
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
    auto = backend == "auto"
    # A caller's mixed-precision context must not silently alter the profile.
    with _cuda_device_guard(reference.device), _autocast_disabled(reference.device):
        combined = torch.cat((reference.flatten(0, 1), estimate.flatten(0, 1)))
        if auto:
            backend = _forward_backend(combined, chunk_size)
        if backend == "cuda_fused":
            from ._cuda_fused import (
                _KernelLoadError,
                _record_load_failure,
                _strict_cuda_fused,
                _warn_fallback_once,
                differentiable_frontend,
                frontend,
                needs_grad,
            )

            if chunk_size is not None:
                raise ValueError("cuda_fused requires complete waveforms")
            try:
                # An explicit request still refuses gradients, inside frontend.
                launch = differentiable_frontend if auto and needs_grad(combined) else frontend
                signal, energy = launch(combined)
            except _KernelLoadError as exc:
                if not auto or _strict_cuda_fused():
                    raise
                _record_load_failure(combined.device, str(exc))
                _warn_fallback_once(combined.device, str(exc))
                backend = "torch"
            else:
                del combined
        if backend == "torch":
            if _needs_grad(combined) and _adjoint_operands(combined) is None:
                check_recorded(reference.numel())
            _refuse_extra_score(combined)
            # An explicit backend or chunk size keeps the PyTorch operations.
            compiled = auto and chunk_size is None
            signal = drive(combined, chunk_size=chunk_size, compiled=compiled)
            del combined
            energy = frame_energy(signal, chunk_size=chunk_size, compiled=compiled)
        elif backend != "cuda_fused":
            raise ValueError("backend must be 'auto', 'torch' or 'cuda_fused'")
        a, b = perceptual(energy, samples).chunk(2)
        scaled_a, scaled_b = scale_pair(a, b)
        # Only the discrete route is held fixed. NSIM gathers the connected
        # scaled tensors, including any repeated positions along the route.
        with torch.no_grad():
            if backend == "cuda_fused":
                from ._cuda_fused import (
                    _KernelLoadError,
                    _record_load_failure,
                    _strict_cuda_fused,
                    _warn_fallback_once,
                )

                try:
                    paths, lengths = align(scaled_a, scaled_b, fused=True)
                except _KernelLoadError as exc:
                    if not auto or _strict_cuda_fused():
                        raise
                    _record_load_failure(scaled_a.device, str(exc))
                    _warn_fallback_once(scaled_a.device, str(exc))
                    paths, lengths = align(scaled_a, scaled_b)
            else:
                paths, lengths = align(scaled_a, scaled_b)
        options = {}
        if backend == "cuda_fused" and scaled_a.is_cuda:
            from ._cuda_fused import (
                _KernelLoadError,
                _kernels,
                _record_load_failure,
                _strict_cuda_fused,
                _warn_fallback_once,
            )

            try:
                _kernels(scaled_a.device, nsim=True)
                options["fused"] = True
            except _KernelLoadError as exc:
                if not auto or _strict_cuda_fused():
                    raise
                _record_load_failure(scaled_a.device, str(exc))
                _warn_fallback_once(scaled_a.device, str(exc))
        if diagnostics:
            step_similarity = paths.new_full(paths.shape[:-1], float("nan"), dtype=torch.float64)
            similarity = nsim(
                scaled_a, scaled_b, paths, lengths, step_similarity_out=step_similarity, **options
            )
        else:
            similarity = nsim(scaled_a, scaled_b, paths, lengths, **options)
        distances = (1 - similarity).reshape(batch, channels)
        if not torch.isfinite(distances).all():
            raise FloatingPointError("nonfinite channel distance")

    if not diagnostics:
        return distances, None
    return distances, _Diagnostics(
        signal, energy, a, b, scaled_a, scaled_b, paths, lengths, similarity, distances,
        step_similarity,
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
    with _cuda_device_guard(a.device), _autocast_disabled(a.device):
        distances, _ = _score(a, b)
        result = reduce_channels(distances, reduction)
        return result if batched else result[0]


@_compiler_disable
@_outside_functionalize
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
    break. With ``fullgraph=True``, compiled code that calls this function
    raises ``torch._dynamo.exc.Unsupported``. Compiling this function itself
    raises ``RuntimeError`` from PyTorch 2.13, runs eagerly from 2.7 to 2.12
    and raises ``torch._dynamo.exc.Unsupported`` before 2.7.
    """
    return _distance(
        reference, estimate, sample_rate=sample_rate, reduction=reduction, batched=False
    )


@_compiler_disable
@_outside_functionalize
def distance_batch(
    reference: Tensor,
    estimate: Tensor,
    *,
    sample_rate: int = 48_000,
    reduction: str = "mean",
) -> Tensor:
    """Score matched [B,C,T] float32 waveforms at 48 kHz in [-1,1].

    Return [B] channel means or RMS values, or [B,C] for reduction="none".
    We score each mono or stereo example independently. ``torch.compile``
    behaves as for :func:`distance`.
    """
    return _distance(
        reference, estimate, sample_rate=sample_rate, reduction=reduction, batched=True
    )
