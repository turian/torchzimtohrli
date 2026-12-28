"""Stateful mean over independently scored waveforms."""

from collections import OrderedDict
from collections.abc import Callable, KeysView, Mapping
from contextlib import AbstractContextManager, nullcontext
import copy
from functools import partial, wraps
import math
import sys
from typing import Any

import torch
from torch import Tensor
from torch.utils._python_dispatch import (
    _disable_current_modes,
    _get_current_dispatch_mode_stack,
)

try:
    from torchmetrics import Metric
    from torchmetrics.utilities.distributed import gather_all_tensors
    from torchmetrics.utilities.exceptions import TorchMetricsUserError
except ModuleNotFoundError as exc:
    if exc.name == "torchmetrics" or (exc.name is not None and exc.name.startswith("torchmetrics.")):
        raise ModuleNotFoundError(
            "Zimtohrli requires the optional 'metrics' extra: pip install 'torchzimtohrli[metrics]'",
            name="torchmetrics",
        ) from exc
    raise

from ._api import _compiler_disable
from ._inputs import (
    _autocast_disabled,
    _cuda_device_guard,
    _get_unwrapped,
    _inside_functionalize,
    _is_functorch_wrapped,
    _outside_functionalize,
)
from ._resonator import _transforms_active
from .functional import (
    _check_backend,
    _check_channel_dim_arg,
    _check_channel_reduction,
    _check_fs,
    _prepare_lanes,
    zimtohrli,
)


# Leaves inference mode for the duration of a ``with`` block. This is the C++ guard,
# built by a C callable so no Python frame ever holds it: releasing it restores the
# caller's modes, and an interrupt releases it as it unwinds. An interrupt inside a
# Python wrapper such as torch.inference_mode leaves the guard referenced by the
# traceback, which would switch the thread back into inference mode after the
# caller's own block had ended. Outside inference mode it only puts back the grad
# mode it found.
_exit_inference = partial(torch._C._InferenceMode, False)


def _unwrapped(value: Any) -> Any:
    while isinstance(value, Tensor) and _is_functorch_wrapped(value):
        inner = _get_unwrapped(value)
        if inner is None:  # A release without the unwrapper keeps the tensor.
            break
        value = inner
    return value


def _strip_transform_wrappers(metric: "Zimtohrli") -> None:
    """Replace torch.func wrappers in persistent state with the tensors they hold.

    ``torch.func.grad`` and ``jvp`` wrap every tensor created inside them, even
    from unrelated inputs. A wrapper stored on the metric outlives the transform
    and breaks ``deepcopy``, pickling and ``.numpy()``. We strip only after the
    outermost call returns: TorchMetrics ``forward`` sets ``_enable_grad`` while
    the states still carry the batch derivative.
    """
    attributes = metric.__dict__
    # Construction can fail before TorchMetrics creates its state.
    if attributes.get("_enable_grad", True):
        return
    defaults = attributes.get("_defaults", {})
    for key, value in defaults.items():
        defaults[key] = _unwrapped(value)
    for key in (*defaults, "_computed", "_forward_cache"):
        value = attributes.get(key)
        if isinstance(value, Tensor) and _is_functorch_wrapped(value):
            attributes[key] = _unwrapped(value)
    cache = attributes.get("_cache")
    if isinstance(cache, dict):
        for key, value in cache.items():
            cache[key] = _unwrapped(value)


def _keeps_state_unwrapped(method: Callable) -> Callable:
    """Strip transform wrappers from the metric's state when ``method`` exits."""

    @wraps(method)
    def stripped(metric: "Zimtohrli", *args: Any, **kwargs: Any) -> Any:
        try:
            return method(metric, *args, **kwargs)
        finally:
            _strip_transform_wrappers(metric)

    return stripped


def _outside_func_transforms() -> AbstractContextManager[Any]:
    """Suspend ``torch.func`` transforms while creating or copying metric state.

    TorchMetrics' ``add_state`` copies each default, which a wrapper refuses.
    """
    peek = getattr(torch._C._functorch, "peek_interpreter_stack", None)
    if peek is None or peek() is None:
        return nullcontext()
    try:
        from torch._functorch.pyfunctorch import temporarily_clear_interpreter_stack
    except ImportError as error:
        raise RuntimeError(
            f"torchzimtohrli cannot suspend torch.func transforms with PyTorch {torch.__version__}; "
            "create, copy and synchronize Zimtohrli metrics outside torch.func transforms"
        ) from error

    return temporarily_clear_interpreter_stack()


def _outside_selective_checkpoint() -> AbstractContextManager[Any]:
    """Hide operations from selective activation checkpointing, when it is active.

    It hands saved results to operations by their order, so work that differs between
    the forward pass and its recomputation must stay out of its sight. We leave every
    other dispatch mode alone: export needs its own to run its fake tensors.
    """
    # We do not import it: that loads sympy and changes warnings.filters. If nothing
    # else has imported it, no checkpoint can be active.
    torch_checkpoint = sys.modules.get("torch.utils.checkpoint")
    if torch_checkpoint is None:
        return nullcontext()
    checkpoint_modes = tuple(
        mode
        for name in ("_CachingTorchDispatchMode", "_CachedTorchDispatchMode")
        if (mode := getattr(torch_checkpoint, name, None)) is not None
    )
    # PyTorch before 2.5 has no selective checkpointing, and asking for the mode stack
    # there changes warnings.filters.
    if not checkpoint_modes:
        return nullcontext()
    if any(isinstance(mode, checkpoint_modes) for mode in _get_current_dispatch_mode_stack()):
        return _disable_current_modes()
    return nullcontext()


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


_INTEGER_STATE_DTYPES = (
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    *(dtype for name in ("uint16", "uint32") if (dtype := getattr(torch, name, None)) is not None),
)
_INT64_MAX = (1 << 63) - 1
# The scorer clamps the similarity to [0, 1], so a distance, and the mean or RMS of two, is at
# most 1. One save in bfloat16 can round a sum up by almost 1 part in 257. The rest of the
# margin covers the float64 rounding of 2^36 updates or merges.
_MAX_PER_EXAMPLE = 1
_MAX_SUM_PER_EXAMPLE = _MAX_PER_EXAMPLE * (1 + 2**-8)


def _scalar_float(value: Tensor) -> float:
    return float(torch.autograd.forward_ad.unpack_dual(value).primal.detach().item())


def _scalar_int(value: Tensor) -> int:
    return int(value.detach().item())


def _distributed_sync_active(metric: "Zimtohrli") -> bool:
    return metric._to_sync and _distributed_available(metric)


def _distributed_available(metric: "Zimtohrli") -> bool:
    dist_available = getattr(metric, "distributed_available_fn", None)
    if callable(dist_available):
        return bool(dist_available())
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _validate_state_pair(sum_distance: Tensor, total: Tensor, *, context: str) -> None:
    if sum_distance.device != total.device:
        raise RuntimeError(
            f"{context.capitalize()} state leaves 'sum_distance' on {sum_distance.device} and "
            f"'total' on {total.device}"
        )
    if sum_distance.is_meta or total.is_meta:
        return
    sum_val = _scalar_float(sum_distance)
    total_val = _scalar_int(total)
    if not math.isfinite(sum_val) or sum_val < 0.0:
        raise ValueError(
            f"Expected finite non-negative {context} 'sum_distance' state, got {sum_val}"
        )
    if total_val < 0:
        raise ValueError(f"Expected non-negative {context} 'total' state, got {total_val}")
    if total_val == 0 and sum_val > 0.0:
        raise ValueError(
            f"Inconsistent {context} state: 'sum_distance' ({sum_val}) must be 0 when 'total' is 0"
        )
    if sum_val > _MAX_SUM_PER_EXAMPLE * total_val:
        raise ValueError(
            f"Inconsistent {context} state: 'sum_distance' ({sum_val}) must be at most "
            f"{_MAX_PER_EXAMPLE} per example, but 'total' is {total_val}"
        )


def _check_state_addition(
    cur_sum: Tensor,
    cur_total: Tensor,
    add_sum: Tensor,
    add_total: int | Tensor,
    *,
    operation: str,
) -> None:
    if cur_sum.is_meta or cur_total.is_meta or add_sum.is_meta:
        return
    if isinstance(add_total, Tensor):
        if add_total.is_meta:
            return
        inc_total = _scalar_int(add_total)
    else:
        inc_total = int(add_total)
    cur_total_val = _scalar_int(cur_total)
    if cur_total_val < 0 or inc_total < 0:
        raise ValueError(
            f"Expected non-negative 'total' counts for {operation}, got {cur_total_val} and {inc_total}"
        )
    if cur_total_val > _INT64_MAX - inc_total:
        raise OverflowError(
            f"Accumulated 'total' overflows int64 during {operation} "
            f"({cur_total_val} + {inc_total} > {_INT64_MAX})"
        )
    cur_sum_val = _scalar_float(cur_sum)
    inc_sum_val = _scalar_float(add_sum)
    if not math.isfinite(cur_sum_val) or cur_sum_val < 0.0:
        raise ValueError(
            f"Expected finite non-negative existing 'sum_distance' during {operation}, got {cur_sum_val}"
        )
    if not math.isfinite(inc_sum_val) or inc_sum_val < 0.0:
        raise ValueError(
            f"Expected finite non-negative incoming 'sum_distance' during {operation}, got {inc_sum_val}"
        )
    if not math.isfinite(cur_sum_val + inc_sum_val):
        raise OverflowError(
            f"Accumulated 'sum_distance' overflows float64 during {operation} "
            f"({cur_sum_val} + {inc_sum_val})"
        )


class _ScopedKeysView(KeysView[str]):
    """KeysView that matches another KeysView only when metric semantics match."""

    __slots__ = ("_scope",)

    def __init__(self, mapping: "_ScopedDefaults", scope: tuple[Any, ...]) -> None:
        super().__init__(mapping)
        self._scope = scope

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _ScopedKeysView):
            return self._scope == other._scope and super().__eq__(other)
        if isinstance(other, KeysView):
            return False
        return super().__eq__(other)


class _ScopedDefaults(dict[str, Any]):
    """State-default dict that prevents MetricCollection from grouping mismatched semantics."""

    __slots__ = ("_scope",)

    def __init__(self, scope: tuple[Any, ...], *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._scope = scope

    def keys(self) -> _ScopedKeysView:  # type: ignore[override]
        return _ScopedKeysView(self, self._scope)

    def copy(self) -> "_ScopedDefaults":
        return _ScopedDefaults(self._scope, self)

    @_compiler_disable  # Traced code cannot see that it runs inside functionalize.
    def __deepcopy__(self, memo: dict[int, Any]) -> "_ScopedDefaults":
        # _CopiedOutsideTransforms suspends the transforms before it copies us. A subclass that
        # returns a state of its own bypasses it, and PyTorch would copy the totals beside us to
        # arbitrary values.
        if _inside_functionalize():
            raise RuntimeError(
                "torchzimtohrli cannot copy this metric inside torch.func.functionalize, because its class "
                "replaces the state that Zimtohrli.__reduce_ex__ returns, and PyTorch would copy the "
                "totals to arbitrary values; edit that state in place, or copy the metric outside functionalize"
            )
        copied = _ScopedDefaults(self._scope)
        memo[id(self)] = copied
        for key, value in self.items():
            copied[copy.deepcopy(key, memo)] = copy.deepcopy(value, memo)
        return copied

    def __reduce__(self) -> tuple[Any, ...]:
        return (_ScopedDefaults, (self._scope, dict(self)))


class _CopiedOutsideTransforms(dict[str, Any]):
    """Metric state that ``copy.deepcopy`` copies outside every ``torch.func`` transform.

    Inside ``torch.func.functionalize`` PyTorch copies a tensor to arbitrary values. We wrap the
    state because ``__deepcopy__`` on the metric would also run for ``torch.compile(metric)``,
    which forwards it, and would bypass a subclass's own ``__reduce__``.
    """

    __slots__ = ("_state",)

    def __init__(self, state: dict[str, Any]) -> None:
        super().__init__(state)
        self._state = state

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        with _outside_func_transforms():
            state = self._state
            pairs = zip(self.items(), state.items())
            if len(self) == len(state) and all(a is b and x is y for (a, x), (b, y) in pairs):
                return copy.deepcopy(state, memo)
            # A subclass edited our items in place, so we copy those. We leave the state alone,
            # because it may be the metric's own __dict__, and take only its type.
            if id(state) in memo:
                return memo[id(state)]
            empty = copy.copy(state)
            empty.clear()
            result = memo[id(state)] = copy.deepcopy(empty, memo)
            for key, value in self.items():
                result[copy.deepcopy(key, memo)] = copy.deepcopy(value, memo)
            return result

    def __reduce__(self) -> tuple[Any, ...]:
        return OrderedDict, (dict(self),)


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
            "_dtype", "_device",
        ):
            previous[name] = getattr(metric, name)
        previous["_defaults"] = metric._defaults.copy()
        self._previous = previous

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        # An interrupt on entry to __exit__ abandons this context instead of
        # restoring; because restoration runs only here, later garbage
        # collection never writes the old snapshot over newer state.
        if exc_type is not None or self._always_restore:
            self._metric.__dict__.update(self._previous)
            torch.set_grad_enabled(self._grad_enabled)


@_compiler_disable
@_keeps_state_unwrapped
def _run_wrapped_compute(
    metric: "Zimtohrli", synced: Callable, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Tensor:
    # A cached value makes a recomputation skip these operations. The totals carry no
    # derivative outside forward(), so selective checkpointing need not see them.
    modes = nullcontext() if metric._inside_forward else _outside_selective_checkpoint()
    with modes, metric._device_guard():
        # After a manual sync() the totals are global. The cached local mean must not
        # answer for them, and the global mean must not be cached for the local totals.
        manual_sync = metric._is_synced
        dist_sync = manual_sync or _distributed_sync_active(metric)
        if not dist_sync and (metric._computed is not None or not metric._to_sync):
            return synced(*args, **kwargs)
        # A failed gather can leave a partial sync cache even when
        # TorchMetrics has yet to set its synchronized flag.
        # When distributed synchronization is active, bypass any local
        # _computed cache so every rank enters the collective even after
        # uneven per-rank updates without reset().
        with metric._restore_on_error():
            if dist_sync:
                metric._computed = None
            should_unsync = metric._should_unsync
            try:
                if manual_sync:
                    # TorchMetrics would unsync as compute() returns, so a second
                    # compute() would silently give the local mean.
                    metric._should_unsync = False
                result = synced(*args, **kwargs)
            finally:
                metric._should_unsync = should_unsync
            if manual_sync:
                metric._computed = None
            return result


def _refuse_while_synced(metric: "Zimtohrli", call: str) -> None:
    # unsync() restores the earlier local totals, so it would silently drop this change.
    if metric._is_synced:
        raise TorchMetricsUserError(
            f"The Metric shouldn't be synced when performing ``{call}``. "
            "HINT: Did you forget to call ``unsync``?"
        )


@_compiler_disable
@_keeps_state_unwrapped
def _run_wrapped_update(
    metric: "Zimtohrli", counted: Callable, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    if not metric._enable_grad and _in_autograd_backward():
        return
    _refuse_while_synced(metric, "update")
    # An interrupt can arrive after update has replaced the totals,
    # so we restore the totals together with the count and cache.
    # Selective checkpointing hands saved results to operations by their order, and the
    # recomputation returns above. A direct update carries no derivative, so we keep it
    # out of sight in the forward pass too. An update that carries the derivative runs in
    # both passes. forward() with full_state_update or dist_sync_on_step also makes one
    # that does not, so we choose by the same flag as the early return.
    modes = nullcontext() if metric._enable_grad else _outside_selective_checkpoint()
    with metric._device_guard(), modes, metric._restore_on_error():
        counted(*args, **kwargs)


class Zimtohrli(Metric):
    """Mean full-reference Zimtohrli psychoacoustic dissimilarity across updates.

    Follows the TorchMetrics ``(preds, target)`` argument order (predicted or
    degraded audio first, clean reference second) with
    ``higher_is_better = False``.

    Call with ``(preds, target)`` for the current batch mean. Use ``compute()``
    for the accumulated mean and ``reset()`` to clear it. Move the metric to
    the inputs' device before use. When ``channel_dim is None`` (default), each
    leading index counts as one independent waveform; pass ``channel_dim=-2``
    for ``(B, C, T)`` stereo batches to pool channels per example with
    ``channel_reduction`` (``"mean"`` or ``"rms"``) before averaging across
    examples. Gradients through ``forward`` are local to the selected
    alignment. Running totals stay in ``float64`` (``sum_distance``) and
    ``int64`` (``total``) across module dtype conversions and ``state_dict``
    loads, while ``compute()`` returns ``float32``. Backward recomputation
    under activation checkpointing skips persistent state accumulation so each
    example is counted once.
    """

    full_state_update = False
    higher_is_better = False
    is_differentiable = True
    sum_distance: Tensor
    total: Tensor
    # forward() calls that ranks must share under dist_sync_on_step=True. TorchMetrics
    # calls reset() inside forward(), so reset() must leave these alone. They are class
    # defaults so that metrics pickled by earlier releases have them.
    _forward_calls = 0
    _inside_forward = False
    _out_of_step = False

    def __init__(
        self,
        fs: int = 48_000,
        *,
        channel_dim: int | None = None,
        channel_reduction: str = "mean",
        backend: str = "auto",
        **kwargs: Any,
    ) -> None:
        with _outside_func_transforms():
            super().__init__(**kwargs)
        _check_fs(fs)
        _check_channel_dim_arg(channel_dim)
        _check_channel_reduction(channel_reduction)
        _check_backend(backend)
        self.fs = fs
        self.channel_dim = channel_dim
        self.channel_reduction = channel_reduction
        self.backend = backend
        # Keep full-precision accumulation even under reduced default or model dtypes,
        # and keep state tensors outside inference mode even if constructed inside it.
        with _exit_inference(), _outside_func_transforms():
            self.add_state(
                "sum_distance", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum"
            )
            self.add_state("total", default=torch.tensor(0, dtype=torch.int64), dist_reduce_fx="sum")
        self._scope_defaults()
        self._dtype = torch.float64

    @_keeps_state_unwrapped
    def _apply(self, fn: Callable, *args: Any, **kwargs: Any) -> Any:
        # Preserve float64 sum_distance, int64 total, and float32 cached outputs
        # across direct, parent, .half(), .bfloat16(), .float(), .to(dtype=...),
        # .type(...), and set_dtype(...) casts while still honoring device moves.
        def convert(tensor: Tensor) -> Tensor:
            converted = fn(tensor)
            if converted.dtype != tensor.dtype:
                return tensor if converted.device == tensor.device else tensor.to(device=converted.device)
            return converted

        out = super()._apply(convert, *args, **kwargs)
        out._dtype = out.sum_distance.dtype
        return out

    def _device_guard(self) -> AbstractContextManager[None]:
        state = getattr(self, "sum_distance", None)
        if isinstance(state, Tensor):
            return _cuda_device_guard(state.device)
        return nullcontext()

    def _scope_defaults(self) -> None:
        # Metrics pickled by old releases can lack some of these settings.
        settings = ("fs", "channel_dim", "channel_reduction", "backend", "sync_on_compute", "dist_sync_on_step")
        scope = (type(self), *(getattr(self, name, None) for name in settings))
        self._defaults = _ScopedDefaults(scope, self._defaults)

    # A subclass that builds its own state gets copies tied to an active grad or jvp.
    @_keeps_state_unwrapped
    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        # Releases through 0.9.3 pickled no channel settings, and 0.9.0 also no
        # backend and a float32 sum.
        for name, value in (("channel_dim", None), ("channel_reduction", "mean"), ("backend", "auto")):
            self.__dict__.setdefault(name, value)
        if self.sum_distance.dtype != torch.float64:
            with self._device_guard(), _exit_inference():
                self.sum_distance = self.sum_distance.double()
                self._defaults["sum_distance"] = self._defaults["sum_distance"].double()
            self._dtype = torch.float64
        # Metrics pickled by 0.9.5 or earlier have plain defaults.
        self._scope_defaults()

    # Compiled code must not trace either copy: before PyTorch 2.12 it can then lose a gradient.
    @_compiler_disable
    def __reduce_ex__(self, protocol: Any) -> Any:
        # clone(), copy.deepcopy() and a parent's copy all take the state from here.
        reduced = super().__reduce_ex__(protocol)
        if not (_transforms_active() and isinstance(reduced, tuple) and len(reduced) > 2):
            return reduced
        state = reduced[2]
        if isinstance(state, dict):
            state = _CopiedOutsideTransforms(state)
        elif type(state) is tuple:  # A class with __slots__ can return (__dict__, slots).
            state = tuple(_CopiedOutsideTransforms(part) if isinstance(part, dict) else part for part in state)
        return (*reduced[:2], state, *reduced[3:])

    @_compiler_disable
    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        with _outside_func_transforms():
            return super().state_dict(*args, **kwargs)

    def _copy_state_dict(self) -> dict[str, Any]:
        # A recomputation must copy the current totals, not receive the copies that
        # selective checkpointing saved in the forward pass.
        # PyTorch 2.4.0 to 2.9.0 cannot compile a load if the device guard comes first.
        with _outside_selective_checkpoint(), _exit_inference(), self._device_guard():
            return super()._copy_state_dict()

    def _detach_state(self) -> None:
        with _outside_selective_checkpoint(), self._device_guard(), _exit_inference():
            primal_sum = torch.autograd.forward_ad.unpack_dual(self.sum_distance).primal
            self.sum_distance = primal_sum.detach().clone()
            self.total = self.total.detach().clone()

    @_compiler_disable
    @_keeps_state_unwrapped
    def reset(self) -> None:
        # An interrupted reset must not leave a zero sum beside the old count.
        with self._device_guard(), _exit_inference(), self._restore_on_error():
            super().reset()

    def _check_metric_device(self, preds: Tensor, target: Tensor) -> None:
        # Leave non-tensors, mismatched pairs, and unsupported MPS inputs to the functional validator.
        if (
            isinstance(preds, Tensor)
            and isinstance(target, Tensor)
            and preds.device == target.device
            and preds.device.type != "mps"
            and preds.device != self.sum_distance.device
        ):
            raise RuntimeError(
                f"Zimtohrli is on {self.sum_distance.device}, but preds (estimate) and "
                f"target (reference) are on {preds.device}. Use metric.to(preds.device)"
            )

    @_compiler_disable
    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        """Reject invalid inputs before TorchMetrics resets the running totals."""
        # Count before any check can reject the batch, outside what an error restores.
        if self.dist_sync_on_step and _distributed_available(self):
            self._forward_calls += 1
        return self._forward_counted(preds, target)

    @_outside_functionalize
    @_keeps_state_unwrapped
    def _forward_counted(self, preds: Tensor, target: Tensor) -> Tensor:
        self._check_metric_device(preds, target)
        # TorchMetrics enables gradients for the batch even under no_grad().
        # A reshape that copies under inference mode loses requires_grad.
        # Validate all layouts under the same gradient budget.
        # The inference guard also puts back the grad mode if an interrupt skips
        # enable_grad's exit.
        with _exit_inference(), torch.enable_grad():
            _prepare_lanes(preds, target, self.fs, channel_dim=self.channel_dim)
        recomputing = _in_autograd_backward()
        guard = _RestoreOnError(self, always_restore=True) if recomputing else self._restore_on_error()
        with self._device_guard(), guard:
            try:
                self._inside_forward = True
                value = super().forward(preds, target)
            finally:
                self._inside_forward = False
            if not recomputing:
                # Skipped on recomputation, so selective checkpointing must not see it.
                with _outside_selective_checkpoint():
                    if isinstance(self._forward_cache, Tensor):
                        self._forward_cache = self._forward_cache.detach()
                    self._detach_state()
            return value

    @_compiler_disable
    @_keeps_state_unwrapped
    def sync(
        self,
        dist_sync_fn: Callable | None = None,
        process_group: Any = None,
        should_sync: bool = True,
        distributed_available: Callable | None = None,
    ) -> None:
        """Reject overflowing rank reductions and restore the local state on failure."""
        gather = gather_all_tensors if dist_sync_fn is None else dist_sync_fn
        counts = None

        # A custom dist_sync_fn brings its own transport, which we cannot use.
        unchecked = self.dist_sync_on_step and gather is gather_all_tensors

        def collect(value: Tensor, group: Any = None) -> list[Tensor]:
            nonlocal counts, unchecked
            if unchecked:  # TorchMetrics is about to synchronize the first state.
                unchecked = False
                self._check_ranks_in_step(value.device, group)
            gathered = gather(value, group=group)
            if value.dtype == torch.int64:
                counts = gathered
            return gathered

        with self._device_guard(), self._restore_on_error():
            super().sync(collect, process_group, should_sync, distributed_available)
            if counts is None:  # TorchMetrics skipped synchronization.
                return
            # Finish both collectives before checking. A wrapped sum can be
            # positive again with three ranks, so add the counts as Python ints.
            totals = torch.stack(counts).tolist()
            if any(count < 0 for count in totals):
                raise ValueError("Expected non-negative 'total' counts during sync")
            if sum(totals) > _INT64_MAX:
                raise OverflowError("Accumulated 'total' overflows int64 during sync")
            if not math.isfinite(_scalar_float(self.sum_distance)):
                raise OverflowError("Accumulated 'sum_distance' overflows float64 during sync")

    def _check_ranks_in_step(self, device: torch.device, group: Any) -> None:
        """Raise on every rank once their calls differ. This is a collective."""
        # The call count alone would miss a rank that rejected a batch and went on to
        # compute() while the others are still in that forward().
        call = 2 * self._forward_calls + self._inside_forward
        with _outside_func_transforms():
            extremes = torch.tensor([call, -call, self._out_of_step], device=device)
            torch.distributed.all_reduce(extremes, op=torch.distributed.ReduceOp.MAX, group=group)
            highest, negated_lowest, refused = extremes.tolist()
        # The calls can match again while still paired wrongly, so we keep refusing.
        self._out_of_step = bool(refused) or highest != -negated_lowest
        if self._out_of_step:
            raise RuntimeError(
                "Ranks are out of step: with dist_sync_on_step=True their forward() and compute() "
                "calls stopped matching. A rank probably rejected or skipped a batch, so we refuse "
                "to synchronize this metric again, even after reset(). Stop the run"
            )

    @_compiler_disable
    @_keeps_state_unwrapped
    def unsync(self, should_unsync: bool = True) -> None:
        """Return to the local totals, or stay synced if interrupted."""
        with self._device_guard(), self._restore_on_error():
            super().unsync(should_unsync)

    def _restore_on_error(self) -> _RestoreOnError:
        return _RestoreOnError(self)

    def _canonicalize_state_tensor(
        self,
        key: str,
        value: Any,
        *,
        allow_promotion: bool,
        allow_autograd: bool,
        assign: bool,
    ) -> Tensor:
        verb = "load" if allow_promotion else "merge"
        noun = "loaded" if allow_promotion else "incoming"
        if not isinstance(value, Tensor):
            raise TypeError(
                f"Expected {noun} {key!r} state to be a torch.Tensor, got {type(value).__name__}"
            )
        if _is_functorch_wrapped(value):
            raise RuntimeError(f"Cannot {verb} functorch-wrapped tensor into {key!r} state")
        if value.is_nested or value.layout != torch.strided:
            # A nested tensor can report the strided layout, so we name it.
            kind = "a nested tensor" if value.is_nested else value.layout
            raise TypeError(
                f"Expected {noun} {key!r} state to be a dense torch.strided tensor, got {kind}"
            )
        if not allow_autograd:
            if torch.autograd.forward_ad.unpack_dual(value).tangent is not None:
                raise RuntimeError(f"Cannot {verb} forward-AD dual tensor into {key!r} state")
            if value.requires_grad:
                raise RuntimeError(f"Cannot {verb} grad-tracking tensor into {key!r} state")
        if value.shape != ():
            raise ValueError(
                f"Expected {noun} {key!r} state to be a 0-D scalar tensor, got shape {tuple(value.shape)}"
            )

        if key == "sum_distance":
            if allow_promotion:
                if not value.is_floating_point():
                    raise TypeError(
                        f"Expected loaded 'sum_distance' state to have a floating-point dtype, got {value.dtype}"
                    )
            elif value.dtype != torch.float64:
                raise TypeError(
                    f"Expected incoming 'sum_distance' state to have dtype torch.float64, "
                    f"got {value.dtype}"
                )
            expected_dtype = torch.float64
        else:
            if allow_promotion:
                if value.dtype not in _INTEGER_STATE_DTYPES:
                    raise TypeError(
                        f"Expected loaded 'total' state to have an int64-compatible integer dtype, got {value.dtype}"
                    )
            elif value.dtype != torch.int64:
                raise TypeError(
                    f"Expected incoming 'total' state to have dtype torch.int64, "
                    f"got {value.dtype}"
                )
            expected_dtype = torch.int64

        current = getattr(self, key)
        if not assign and value.is_meta != current.is_meta:
            if allow_promotion:
                raise RuntimeError(
                    f"Cannot load {key!r} state across dataless meta device "
                    f"({current.device} <- {value.device}); pass assign=True to replace meta state"
                )
            raise RuntimeError(
                f"Cannot merge state {key!r} on {value.device} into Zimtohrli on "
                f"{current.device}: dataless meta tensors cannot be transferred "
                f"across devices"
            )
        target_device = value.device if assign else current.device

        with _cuda_device_guard(target_device), _exit_inference():
            if target_device.type == "meta":
                canonical = torch.empty((), dtype=expected_dtype, device="meta")
            else:
                primal = torch.autograd.forward_ad.unpack_dual(value).primal
                canonical = primal.detach().to(device=target_device, dtype=expected_dtype, copy=True)

        if not canonical.is_meta:
            if key == "sum_distance":
                val = _scalar_float(canonical)
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(
                        f"Expected finite non-negative {noun} 'sum_distance' state, got {val}"
                    )
            else:
                val_int = _scalar_int(canonical)
                if val_int < 0:
                    raise ValueError(
                        f"Expected non-negative {noun} 'total' state, got {val_int}"
                    )
        return canonical

    def _canonicalize_loaded_state(self, key: str, value: Any, *, assign: bool) -> Any:
        if key not in ("sum_distance", "total"):
            return value
        return self._canonicalize_state_tensor(
            key,
            value,
            allow_promotion=True,
            allow_autograd=True,
            assign=assign,
        )

    @_keeps_state_unwrapped
    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        """Atomically load metric state, restoring prior totals and cache on any error."""
        with self._device_guard(), self._restore_on_error():
            return super().load_state_dict(state_dict, strict=strict, assign=assign)

    # TorchMetrics 1.9 replaces state attributes directly with checkpoint tensors
    # without preserving float64/int64 dtypes, device placement, or invalidating
    # compute(). Nested modules also load through this hook.
    @_keeps_state_unwrapped
    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any] | None,
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        assign = bool((local_metadata or {}).get("assign_to_params_buffers", False))
        # Validate and promote all present metric states before mutating
        # state_dict or self so invalid checkpoints fail atomically.
        canonical: dict[str, Any] = {}
        for key in self._defaults:
            name = prefix + key
            if name in state_dict:
                canonical[name] = self._canonicalize_loaded_state(
                    key, state_dict[name], assign=assign
                )

        if canonical:
            _refuse_while_synced(self, "load_state_dict")
        next_sum = canonical.get(prefix + "sum_distance", self.sum_distance)
        next_total = canonical.get(prefix + "total", self.total)
        _validate_state_pair(next_sum, next_total, context="loaded")

        with self._restore_on_error():
            if canonical:
                self._computed = None
            state_dict.update(canonical)
            super()._load_from_state_dict(
                state_dict,
                prefix,
                local_metadata if local_metadata is not None else {},
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            )
            for key in self._defaults:
                name = prefix + key
                if name not in canonical and (self._persistent.get(key, False) or canonical):
                    missing_keys.append(name)
            target_device = self.sum_distance.device
            self._dtype = self.sum_distance.dtype
            self._device = target_device
            if (
                self._defaults["sum_distance"].device != target_device
                or self._defaults["total"].device != target_device
            ):
                with _cuda_device_guard(target_device), _exit_inference():
                    self._defaults["sum_distance"] = torch.zeros(
                        (), dtype=torch.float64, device=target_device
                    )
                    self._defaults["total"] = torch.zeros(
                        (), dtype=torch.int64, device=target_device
                    )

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

        missing = [key for key in self._defaults if key not in raw_state]
        if missing:
            raise ValueError(
                f"Expected state variable {missing[0]} to be present in incoming state {raw_state}"
            )

        normalized: dict[str, Any] = dict(raw_state)
        # A subclass's own states keep their dtypes for TorchMetrics to reduce.
        for key in ("sum_distance", "total"):
            normalized[key] = self._canonicalize_state_tensor(
                key,
                raw_state[key],
                allow_promotion=False,
                allow_autograd=False,
                assign=False,
            )
        _validate_state_pair(
            normalized["sum_distance"],
            normalized["total"],
            context="incoming",
        )
        return normalized

    def _reduce_states(self, incoming_state: dict[str, Any]) -> None:
        missing = [attr for attr in self._defaults if attr not in incoming_state]
        if missing:
            raise ValueError(
                f"Expected state variable {missing[0]} to be present in incoming state {incoming_state}"
            )
        inc_sum = incoming_state["sum_distance"]
        inc_total = incoming_state["total"]
        if not isinstance(inc_sum, Tensor):
            raise TypeError(
                f"Expected incoming 'sum_distance' state to be a torch.Tensor, got {type(inc_sum).__name__}"
            )
        if not isinstance(inc_total, Tensor):
            raise TypeError(
                f"Expected incoming 'total' state to be a torch.Tensor, got {type(inc_total).__name__}"
            )
        _check_state_addition(
            self.sum_distance,
            self.total,
            inc_sum,
            inc_total,
            operation="state reduction",
        )
        super()._reduce_states(incoming_state)

    @_compiler_disable
    @_keeps_state_unwrapped
    def merge_state(self, incoming_state: dict[str, Any] | Metric) -> None:
        """Merge incoming running totals onto this metric's device without mutating the source."""
        _refuse_while_synced(self, "merge_state")
        # TorchMetrics refuses these settings too. We refuse them before we copy
        # the incoming totals between devices or inspect them.
        if self.full_state_update or self.full_state_update is None or self.dist_sync_on_step:
            raise RuntimeError(
                "``merge_state`` is not supported for metrics with ``full_state_update=True`` or "
                "``dist_sync_on_step=True``. Please overwrite the merge_state method in the metric class."
            )
        # TorchMetrics adds one state at a time, and PyTorch promotes 0-D CPU + CUDA
        # sums onto CUDA. Validate and normalize incoming state tensors onto self's
        # device first, inside _restore_on_error so any invalid input, overflow,
        # missing state, meta error or interrupt rolls back atomically.
        with self._device_guard(), self._restore_on_error():
            normalized = self._normalize_merge_state(incoming_state)
            self._computed = None
            super().merge_state(normalized)
            self._detach_state()

    def _wrap_compute(self, compute: Callable) -> Callable:
        synced = super()._wrap_compute(compute)

        @wraps(compute)
        def checked(*args: Any, **kwargs: Any) -> Tensor:
            return _run_wrapped_compute(self, synced, args, kwargs)

        return checked

    def _wrap_update(self, update: Callable) -> Callable:
        # TorchMetrics 1.9 counts calls before executing update, including
        # rejected inputs. Our update validates and scores before accumulation.
        counted = super()._wrap_update(update)

        @wraps(update)
        def checked(*args: Any, **kwargs: Any) -> None:
            _run_wrapped_update(self, counted, args, kwargs)

        return checked

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Accumulate a sum and count without retaining the individual results."""
        self._check_metric_device(preds, target)
        with self._device_guard(), _autocast_disabled(self.sum_distance.device):
            values = zimtohrli(
                preds,
                target,
                self.fs,
                channel_dim=self.channel_dim,
                channel_reduction=self.channel_reduction,
                backend=self.backend,
            )
            batch_sum = values.sum(dtype=self.sum_distance.dtype)
            count = values.numel()
            _check_state_addition(
                self.sum_distance,
                self.total,
                batch_sum,
                count,
                operation="update",
            )
            if self._enable_grad:
                # Forward call: preserve reverse/forward AD for batch compute() only.
                new_sum = (self.sum_distance + batch_sum).to(self.sum_distance)
                self.sum_distance, self.total = new_sum, self.total + count
            else:
                # Strip reverse/forward AD and inference mode from persistent state.
                # Compute both replacements before changing either running total.
                with _exit_inference():
                    primal_batch = torch.autograd.forward_ad.unpack_dual(batch_sum).primal.detach()
                    new_sum = (self.sum_distance.detach() + primal_batch).to(self.sum_distance).clone()
                    new_total = (self.total.detach() + count).clone()
                self.sum_distance, self.total = new_sum, new_total

    @_outside_functionalize
    def compute(self) -> Tensor:
        """Return the global mean as float32, or NaN when no waveforms have been observed."""
        with self._device_guard(), _autocast_disabled(self.sum_distance.device):
            return (self.sum_distance / self.total).to(torch.float32)
