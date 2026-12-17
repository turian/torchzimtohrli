"""Stateful mean over independently scored waveforms."""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from functools import wraps
from typing import Any

import torch
from torch import Tensor

try:
    from torchmetrics import Metric
except ModuleNotFoundError as exc:
    if exc.name == "torchmetrics" or (exc.name is not None and exc.name.startswith("torchmetrics.")):
        raise ModuleNotFoundError(
            "Zimtohrli requires the optional 'metrics' extra: pip install 'torchzimtohrli[metrics]'",
            name="torchmetrics",
        ) from exc
    raise

from .functional import _check_backend, _check_fs, _prepare_waveforms, zimtohrli


def _exit_inference() -> AbstractContextManager[None]:
    """Leave inference mode only when active so non-inference calls avoid the C++ guard."""
    return torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()


def _in_autograd_backward() -> bool:
    """Return True while the autograd engine is executing a backward graph task.

    PyTorch activation checkpointing (both ``use_reentrant=True`` and
    ``use_reentrant=False``) recomputes the checkpointed region inside an active
    backward graph task without exposing a public recomputation predicate.
    Trade-off: calling ``Zimtohrli`` from a backward hook or a custom
    ``torch.autograd.Function.backward`` also sees an active graph task and
    skips persistent state accumulation while still returning the batch mean.
    """
    return torch._C._current_graph_task_id() != -1


class _RestoreOnError:
    """Restore local metric state and grad mode on exception or requested rollback."""

    __slots__ = ("_metric", "_previous", "_grad_enabled", "_always_restore")

    def __init__(self, metric: "Zimtohrli", *, always_restore: bool = False) -> None:
        self._metric = metric
        self._previous: dict[str, Any] = {}
        self._grad_enabled = True
        self._always_restore = always_restore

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
        if exc_type is not None or self._always_restore:
            self._metric.__dict__.update(self._previous)
            torch.set_grad_enabled(self._grad_enabled)


class Zimtohrli(Metric):
    """Mean raw distance, weighted by waveform count across updates.

    Call with (preds, target) for the current batch mean. Use compute() for
    the accumulated mean and reset() to clear it. Move the metric to the
    inputs' device before use. Each leading index counts as one waveform.
    Gradients through forward are local to the selected alignment. Running
    totals stay in float64 (sum) and int64 (count) across module dtype
    conversions, while compute() returns float32. Backward recomputation
    under activation checkpointing skips persistent state accumulation so
    each waveform is counted once.
    """

    full_state_update = False
    higher_is_better = False
    is_differentiable = True
    sum_distance: Tensor
    total: Tensor

    def __init__(self, fs: int = 48_000, *, backend: str = "auto", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        _check_fs(fs)
        _check_backend(backend)
        self.fs = fs
        self.backend = backend
        # Keep full-precision accumulation even under reduced default or model dtypes,
        # and keep state tensors outside inference mode even if constructed inside it.
        with _exit_inference():
            self.add_state(
                "sum_distance", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum"
            )
            self.add_state("total", default=torch.tensor(0, dtype=torch.int64), dist_reduce_fx="sum")
        self._dtype = torch.float64

    def _apply(self, fn: Callable, *args: Any, **kwargs: Any) -> Any:
        # Preserve float64 sum_distance, int64 total, and float32 cached outputs
        # across direct, parent, .to(dtype=...), .type(...), and set_dtype(...)
        # casts while still honoring device moves.
        def convert(tensor: Tensor) -> Tensor:
            converted = fn(tensor)
            if converted.dtype != tensor.dtype:
                return tensor if converted.device == tensor.device else tensor.to(device=converted.device)
            return converted

        out = super()._apply(convert, *args, **kwargs)
        out._dtype = out.sum_distance.dtype
        return out

    def _copy_state_dict(self) -> dict[str, Any]:
        with _exit_inference():
            return super()._copy_state_dict()

    def _detach_state(self) -> None:
        with _exit_inference():
            self.sum_distance = self.sum_distance.detach().clone()
            self.total = self.total.detach().clone()

    def reset(self) -> None:
        with _exit_inference():
            super().reset()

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
            with _exit_inference(), torch.enable_grad():
                _prepare_waveforms(preds, target, self.fs)
        except BaseException:
            torch.set_grad_enabled(grad_enabled)
            raise
        recomputing = _in_autograd_backward()
        with self._restore_on_error(always_restore=recomputing):
            value = super().forward(preds, target)
            if not recomputing:
                if isinstance(self._forward_cache, Tensor):
                    self._forward_cache = self._forward_cache.detach()
                self._detach_state()
            return value

    def _restore_on_error(self, *, always_restore: bool = False) -> _RestoreOnError:
        return _RestoreOnError(self, always_restore=always_restore)

    # TorchMetrics 1.9 changes the totals on load and merge without
    # invalidating compute(). Nested modules also load through this hook.
    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._computed = None
        super()._load_from_state_dict(*args, **kwargs)

    def _normalize_merge_state(
        self, incoming_state: dict[str, Any] | Metric
    ) -> dict[str, Any] | Metric:
        if isinstance(incoming_state, Metric):
            if not isinstance(incoming_state, self.__class__):
                return incoming_state
            raw_state = incoming_state.metric_state
        elif isinstance(incoming_state, dict):
            raw_state = incoming_state
        else:
            return incoming_state

        target_device = self.sum_distance.device
        normalized: dict[str, Any] = {}
        with _exit_inference():
            for key, value in raw_state.items():
                if (
                    key in self._defaults
                    and isinstance(value, Tensor)
                    and value.device != target_device
                ):
                    if value.is_meta or self.sum_distance.is_meta:
                        raise RuntimeError(
                            f"Cannot merge state {key!r} on {value.device} into Zimtohrli on "
                            f"{target_device}: dataless meta tensors cannot be transferred "
                            f"across devices"
                        )
                    value = value.detach().to(device=target_device)
                normalized[key] = value
        return normalized

    def merge_state(self, incoming_state: dict[str, Any] | Metric) -> None:
        """Merge incoming running totals onto this metric's device without mutating the source."""
        # TorchMetrics adds one state at a time, and PyTorch promotes 0-D CPU + CUDA
        # sums onto CUDA. Normalize incoming state tensors onto self's device first,
        # inside _restore_on_error so a missing state, meta error or interrupt rolls back.
        with self._restore_on_error():
            normalized = self._normalize_merge_state(incoming_state)
            self._computed = None
            super().merge_state(normalized)
            self._detach_state()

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
            if not self._enable_grad and _in_autograd_backward():
                return
            # An interrupt can arrive after update has replaced the totals,
            # so we restore the totals together with the count and cache.
            with self._restore_on_error():
                counted(*args, **kwargs)

        return checked

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Accumulate a sum and count without retaining the individual results."""
        self._check_metric_device(preds, target)
        values = zimtohrli(preds, target, self.fs, backend=self.backend)
        batch_sum = values.sum(dtype=self.sum_distance.dtype)
        count = values.numel()
        if self._enable_grad:
            # Forward call: preserve reverse/forward AD for batch compute() only.
            new_sum = (self.sum_distance + batch_sum).to(self.sum_distance)
            self.sum_distance, self.total = new_sum, self.total + count
        else:
            # Strip reverse/forward AD and inference mode from persistent state.
            # Compute both replacements before changing either running total.
            # Enter inference_mode(False) only when inference mode is active:
            # inside TorchMetrics' set_grad_enabled(False) wrapper, an orphaned
            # _InferenceMode guard's destructor would otherwise restore grad=False
            # after _RestoreOnError restores the caller's grad=True.
            with _exit_inference():
                new_sum = (self.sum_distance.detach() + batch_sum.detach()).to(self.sum_distance).clone()
                new_total = (self.total.detach() + count).clone()
            self.sum_distance, self.total = new_sum, new_total

    def compute(self) -> Tensor:
        """Return the global mean as float32, or NaN when no waveforms have been observed."""
        return (self.sum_distance / self.total).to(torch.float32)
