"""Stateful mean over independently scored waveforms."""

from collections.abc import Callable
from functools import wraps
from typing import Any

import torch
from torch import Tensor
from torchmetrics import Metric

from .functional import _check_fs, _prepare_waveforms, zimtohrli


class Zimtohrli(Metric):
    """Mean raw distance, weighted by waveform count across updates.

    Call with (preds, target) for the current batch mean. Use compute() for
    the accumulated mean and reset() to clear it. Move the metric to the
    inputs' device before use. Each leading index counts as one waveform.
    Gradients through forward are local to the selected alignment.
    """

    full_state_update = False
    higher_is_better = False
    is_differentiable = True
    sum_distance: Tensor
    total: Tensor

    def __init__(self, fs: int = 48_000, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        _check_fs(fs)
        self.fs = fs
        self.add_state("sum_distance", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def _check_metric_device(self, preds: Tensor, target: Tensor) -> None:
        # Leave non-tensors and mismatched pairs to the functional validator.
        if (
            isinstance(preds, Tensor)
            and isinstance(target, Tensor)
            and preds.device == target.device
            and preds.device != self.sum_distance.device
        ):
            raise RuntimeError(
                f"Zimtohrli is on {self.sum_distance.device}, but preds (estimate) and "
                f"target (reference) are on {preds.device}. Use metric.to(preds.device)"
            )

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        """Reject invalid inputs before TorchMetrics resets the running totals."""
        self._check_metric_device(preds, target)
        # TorchMetrics enables gradients for the batch even under no_grad().
        # Apply the same sample budget here. Only forward repeats validation.
        with torch.enable_grad():
            _prepare_waveforms(preds, target, self.fs)
        return super().forward(preds, target)

    def _wrap_update(self, update: Callable) -> Callable:
        # TorchMetrics 1.9 counts calls before executing update, including
        # rejected inputs. Our update validates and scores before accumulation.
        counted = super()._wrap_update(update)

        @wraps(update)
        def checked(*args: Any, **kwargs: Any) -> None:
            previous = self.update_count
            try:
                counted(*args, **kwargs)
            except (TypeError, ValueError, RuntimeError, FloatingPointError):
                self._update_count = previous
                raise

        return checked

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Accumulate a sum and count without retaining the individual results."""
        self._check_metric_device(preds, target)
        values = zimtohrli(preds, target, self.fs)
        self.sum_distance += values.sum()
        self.total += values.numel()

    def compute(self) -> Tensor:
        """Return the global mean, or NaN when no waveforms have been observed."""
        return self.sum_distance / self.total
