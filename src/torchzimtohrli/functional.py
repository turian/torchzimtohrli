"""Functional audio metric with the TorchMetrics (..., time) convention."""

import torch
from torch import Tensor

from ._api import distance_batch
from ._inputs import check_extent


def _check_fs(fs: int) -> None:
    if isinstance(fs, bool) or not isinstance(fs, int):
        raise TypeError("fs must be an integer sample rate in Hz")
    if fs != 48_000:
        raise ValueError("fs must be 48000 Hz")


def zimtohrli(preds: Tensor, target: Tensor, fs: int = 48_000) -> Tensor:
    """Return raw distances between predictions and references, lower is closer.

    Both inputs must have the same shape (..., time), device and float32
    dtype, with finite samples in [-1, 1]. Every leading index identifies an
    independent waveform. The result preserves all leading dimensions.
    For shape (batch, channels, time), use .mean(-1) on the result for one
    arithmetic channel mean per example.
    """
    _check_fs(fs)
    for name, signal in (("preds (estimate)", preds), ("target (reference)", target)):
        if not isinstance(signal, Tensor) or signal.is_nested or signal.layout != torch.strided:
            raise TypeError(f"{name} must be a dense strided tensor")
        if signal.ndim == 0 or signal.numel() == 0:
            raise ValueError(f"{name} must have nonempty shape (..., time)")
    if preds.shape != target.shape:
        raise RuntimeError("preds (estimate) and target (reference) must have the same shape")
    try:
        return _waveform_distances(preds, target, fs)
    except (TypeError, ValueError) as error:
        # Keep the PCM validator's first failing operand and exception type.
        raise type(error)(f"{error} (target = reference, preds = estimate)") from error


def _waveform_distances(preds: Tensor, target: Tensor, fs: int) -> Tensor:
    samples = preds.shape[-1]
    # Bound possible materialization of noncontiguous inputs before reshape.
    check_extent(preds.numel() // samples, samples)
    values = distance_batch(
        reference=target.reshape(-1, 1, samples),
        estimate=preds.reshape(-1, 1, samples),
        sample_rate=fs,
        reduction="none",
    )
    return values.reshape(preds.shape[:-1])
