"""Functional audio metric with the TorchMetrics (..., time) convention."""

import torch
from torch import Tensor

from ._api import _score
from ._inputs import check_extent, prepare_pair


def _check_fs(fs: int) -> None:
    if isinstance(fs, bool) or not isinstance(fs, int):
        raise TypeError("fs must be an integer sample rate in Hz")
    if fs != 48_000:
        raise ValueError("fs must be 48000 Hz")


def _check_backend(backend: str) -> None:
    if not isinstance(backend, str):
        raise TypeError("backend must be a string")
    if backend not in ("auto", "torch", "cuda_fused"):
        raise ValueError("backend must be 'auto', 'torch' or 'cuda_fused'")


def zimtohrli(
    preds: Tensor, target: Tensor, fs: int = 48_000, *, backend: str = "auto"
) -> Tensor:
    """Return raw distances between predictions and references, lower is closer.

    Both inputs must have the same shape (..., time), device and float32
    dtype, with finite samples in [-1, 1]. Every leading index identifies an
    independent waveform. The result preserves all leading dimensions.
    For shape (batch, channels, time), use .mean(-1) on the result for one
    arithmetic channel mean per example.

    The default "auto" uses fused CUDA kernels for compatible forward calls
    with at least 4096 samples. CPU, shorter clips and gradient tracking use
    "torch". Explicit "cuda_fused" requires CUDA and rejects gradient tracking.
    Kernels compile once per device on first use.
    """
    _check_backend(backend)
    reference, estimate = _prepare_waveforms(preds, target, fs)
    values, _ = _score(reference, estimate, backend=backend)
    return values.reshape(preds.shape[:-1])


def _prepare_waveforms(preds: Tensor, target: Tensor, fs: int) -> tuple[Tensor, Tensor]:
    """Check public operands and return reference-first mono lanes."""
    _check_fs(fs)
    for name, signal in (("preds (estimate)", preds), ("target (reference)", target)):
        if not isinstance(signal, Tensor) or signal.is_nested or signal.layout != torch.strided:
            raise TypeError(f"{name} must be a dense strided tensor")
        if signal.ndim == 0 or signal.numel() == 0:
            raise ValueError(f"{name} must have nonempty shape (..., time)")
    if preds.shape != target.shape:
        raise RuntimeError("preds (estimate) and target (reference) must have the same shape")
    samples = preds.shape[-1]
    try:
        # Bound possible materialization of noncontiguous inputs before reshape.
        check_extent(preds.numel() // samples, samples)
        return prepare_pair(
            reference=target.reshape(-1, 1, samples),
            estimate=preds.reshape(-1, 1, samples),
            batched=True,
            sample_rate=fs,
            reduction="none",
        )
    except (TypeError, ValueError) as error:
        # Preserve the original object, including any specialized constructor.
        roles = "target = reference, preds = estimate"
        if type(error) in (TypeError, ValueError):
            error.args = (f"{error} ({roles})",)
        else:
            error.add_note(roles)
        raise
