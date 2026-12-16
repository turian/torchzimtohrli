"""Stateful mean over independently scored waveforms."""

from collections.abc import Callable
from functools import wraps
from typing import Any

import torch
from torch import Tensor
from torchmetrics import Metric

from .functional import _check_fs, _prepare_waveforms, zimtohrli


class _RestoreOnError:
    """Restore local metric state and grad mode if a call exits via an exception."""

    __slots__ = ("_metric", "_previous", "_grad_enabled")

    def __init__(self, metric: "Zimtohrli") -> None:
        self._metric = metric
        self._previous: dict[str, Any] = {}
        self._grad_enabled = True

    def __enter__(self) -> None:
        # TorchMetrics 1.9 temporarily resets state and changes these flags
        # during forward. Step synchronization can also update the global
        # totals in place before scoring the batch a second time.
        metric = self._metric
        self._grad_enabled = torch.is_grad_enabled()
        previous = metric._copy_state_dict()
        for name in (
            "_update_count", "_computed", "_forward_cache", "_enable_grad",
            "_to_sync", "_should_unsync", "_is_synced", "_cache", "compute_on_cpu",
        ):
            previous[name] = getattr(metric, name)
        self._previous = previous

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        # An interrupt on entry to __exit__ abandons this context instead of
        # restoring; because restoration runs only here, later garbage
        # collection never writes the old snapshot over newer state.
        if exc_type is not None:
            self._metric.__dict__.update(self._previous)
            torch.set_grad_enabled(self._grad_enabled)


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
        # A reduced-precision default can round away entire float32 updates.
        dtype = torch.promote_types(torch.get_default_dtype(), torch.float32)
        self.add_state("sum_distance", default=torch.tensor(0.0, dtype=dtype), dist_reduce_fx="sum")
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
        # A reshape that copies under inference mode loses requires_grad.
        # Validate all layouts under the same gradient budget.
        grad_enabled = torch.is_grad_enabled()
        try:
            with torch.inference_mode(False), torch.enable_grad():
                _prepare_waveforms(preds, target, self.fs)
        except BaseException:
            torch.set_grad_enabled(grad_enabled)
            raise
        with self._restore_on_error():
            value = super().forward(preds, target)
            if isinstance(self._forward_cache, Tensor):
                self._forward_cache = self._forward_cache.detach()
            return value

    def _restore_on_error(self) -> _RestoreOnError:
        return _RestoreOnError(self)

    # TorchMetrics 1.9 changes the totals on load and merge without
    # invalidating compute(). Nested modules also load through this hook.
    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._computed = None
        super()._load_from_state_dict(*args, **kwargs)

    def merge_state(self, incoming_state: dict[str, Any] | Metric) -> None:
        # TorchMetrics adds one state at a time, so a missing state or an
        # interrupt could otherwise leave a partial merge.
        with self._restore_on_error():
            self._computed = None
            super().merge_state(incoming_state)

    def _wrap_compute(self, compute: Callable) -> Callable:
        synced = super()._wrap_compute(compute)

        @wraps(compute)
        def checked(*args: Any, **kwargs: Any) -> Tensor:
            if self._computed is not None or not self._to_sync:
                return synced(*args, **kwargs)
            # A failed gather can leave a partial sync cache even when
            # TorchMetrics has yet to set its synchronized flag.
            with self._restore_on_error():
                return synced(*args, **kwargs)

        return checked

    def _wrap_update(self, update: Callable) -> Callable:
        # TorchMetrics 1.9 counts calls before executing update, including
        # rejected inputs. Our update validates and scores before accumulation.
        counted = super()._wrap_update(update)

        @wraps(update)
        def checked(*args: Any, **kwargs: Any) -> None:
            # An interrupt can arrive after update has replaced the totals,
            # so we restore the totals together with the count and cache.
            with self._restore_on_error():
                counted(*args, **kwargs)

        return checked

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Accumulate a sum and count without retaining the individual results."""
        self._check_metric_device(preds, target)
        values = zimtohrli(preds, target, self.fs)
        # A prior inference-mode forward can leave inference tensors in state.
        # Compute both replacements before changing either running total.
        new_sum = (self.sum_distance + values.sum()).to(self.sum_distance)
        self.sum_distance, self.total = new_sum, self.total + values.numel()

    def compute(self) -> Tensor:
        """Return the global mean, or NaN when no waveforms have been observed."""
        return self.sum_distance / self.total
