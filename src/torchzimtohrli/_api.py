"""Reference-first waveform scoring, with independent batch and channel lanes."""

from dataclasses import dataclass
from functools import wraps
import sys

import torch
from torch import Tensor

from ._alignment import align
from ._filterbank import frame_energy
from ._inputs import _autocast_disabled, _cuda_device_guard, prepare_pair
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
    step_similarity: Tensor


# Training repeats one shape many times, and the recorded graph costs about
# 0.8 ms per sample at any batch size, so the kernels soon repay their compilation.
_MIN_GRADIENT_SAMPLES = 256


def _forward_backend(pcm: Tensor, chunk_size: int | None) -> str:
    """Avoid compilation for small calls and for derivatives the kernels cannot track."""
    if not pcm.is_cuda or chunk_size is not None:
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
            signal = drive(combined, chunk_size=chunk_size)
            del combined
            energy = frame_energy(signal, chunk_size=chunk_size)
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
        if diagnostics:
            step_similarity = paths.new_full(paths.shape[:-1], float("nan"), dtype=torch.float64)
            similarity = nsim(
                scaled_a, scaled_b, paths, lengths, step_similarity_out=step_similarity
            )
        else:
            similarity = nsim(scaled_a, scaled_b, paths, lengths)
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


_COMPILE_DISABLE_REASON = (
    "torchzimtohrli executes eagerly to preserve its exact numerical profile "
    "and CUDA kernel dispatch"
)


def _skip_code_recursively(code) -> None:
    """Skip wrapper and callees in C++ eval_frame without importing torch._dynamo."""
    dynamo_c = getattr(torch._C, "_dynamo", None)
    eval_frame = getattr(dynamo_c, "eval_frame", None)
    set_strategy = getattr(eval_frame, "set_code_exec_strategy", None)
    strategy_cls = getattr(eval_frame, "_FrameExecStrategy", None)
    action_cls = getattr(eval_frame, "_FrameAction", None)
    if set_strategy is not None and strategy_cls is not None and action_cls is not None:
        set_strategy(code, strategy_cls(action_cls.SKIP, action_cls.SKIP))


def _compiler_disable(fn):
    """Disable TorchDynamo lazily so importing torchzimtohrli never imports torch._dynamo."""
    disabled = None

    @wraps(fn)
    def wrapper(*args, **kwargs):
        nonlocal disabled
        if sys.modules.get("torch._dynamo") is not None:
            target = disabled
            if target is None:
                try:
                    target = torch.compiler.disable(fn, reason=_COMPILE_DISABLE_REASON)
                except TypeError:
                    target = torch.compiler.disable(fn)
                disabled = target
            return target(*args, **kwargs)
        return fn(*args, **kwargs)

    _skip_code_recursively(wrapper.__code__)
    # Do not set _torchdynamo_orig_callable. torch.compile(entry_point) follows it
    # past this wrapper and traces the scorer that the wrapper keeps eager.
    wrapper._torchdynamo_disable = True  # type: ignore[attr-defined]
    wrapper._torchdynamo_disable_msg = _COMPILE_DISABLE_REASON  # type: ignore[attr-defined]
    wrapper._torchdynamo_disable_recursive = True  # type: ignore[attr-defined]
    return wrapper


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
    break. With ``fullgraph=True``, compiled code that calls this function
    raises ``torch._dynamo.exc.Unsupported``. Compiling this function itself
    raises ``RuntimeError`` from PyTorch 2.13, runs eagerly from 2.7 to 2.12
    and raises ``torch._dynamo.exc.Unsupported`` before 2.7.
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
    We score each mono or stereo example independently. ``torch.compile``
    behaves as for :func:`distance`.
    """
    return _distance(
        reference, estimate, sample_rate=sample_rate, reduction=reduction, batched=True
    )
