"""Stateful mean over independently scored waveforms."""

from typing import Any

import torch
from torch import Tensor
from torchmetrics import Metric

from .functional import _check_fs, zimtohrli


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

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Accumulate a sum and count without retaining the individual results."""
        values = zimtohrli(preds, target, self.fs)
        if values.device != self.sum_distance.device:
            raise RuntimeError("move Zimtohrli to the input device with metric.to(preds.device)")
        self.sum_distance += values.sum()
        self.total += values.numel()

    def compute(self) -> Tensor:
        """Return the global mean, or NaN when no waveforms have been observed."""
        return self.sum_distance / self.total
