"""Validate waveforms before any scoring allocation or change of shape."""

from contextlib import AbstractContextManager, nullcontext
from functools import wraps
import sys

import torch
from torch import Tensor

# Development limits for the eager recurrence. See docs/api.md for the estimates.
_MAX_LANES = 64
# Ten seconds of one stereo pair. Only the hand-derived adjoints may use
# this limit. On CPU they retain about 4 KiB per sample, so a call takes about 3.5 GiB.
_MAX_GRAD_LANE_SAMPLES = 960_000
# Derivatives that PyTorch records operation by operation.
_MAX_RECORDED_LANE_SAMPLES = 16_384

# Private PyTorch helpers. If a release drops one, ordinary scoring must still run.
# The data-dependent checks on every input then make PyTorch itself refuse vmap.
_is_functorch_wrapped = getattr(torch._C._functorch, "is_functorch_wrapped_tensor", lambda _: False)
_is_batched = getattr(torch._C._functorch, "is_batchedtensor", lambda _: False)
_get_unwrapped = getattr(torch._C._functorch, "get_unwrapped", lambda _: None)
_transform_levels = getattr(torch._C._functorch, "get_interpreter_stack", lambda: None)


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


# PyTorch compiles the pullback of torch.func.vjp and jacrev on its own when our eager score splits
# the compiled function. Before 2.12 its captured tensors then lose their history, and the result
# is zero without an error.
_LOSES_PULLBACK = torch.torch_version.TorchVersion(torch.__version__) < "2.12"


def _refuse_compiled_pullback() -> None:
    """Raise if torch.compile surrounds an outermost torch.func.vjp or jacrev that reaches us."""
    from torch._dynamo import eval_frame

    # Inside a forward-mode transform PyTorch does not compile the pullback, as in hessian.
    # The jacfwd in hessian also runs under vmap, so we skip vmap levels to find it.
    kinds = [level.key() for level in torch._C._functorch.get_interpreter_stack()]
    vmap, reverse = torch._C._functorch.TransformType.Vmap, torch._C._functorch.TransformType.Grad
    if next((kind for kind in kinds if kind != vmap), None) != reverse:
        return
    pullback, compiled = False, None
    frame = sys._getframe(1)
    while frame.f_code.co_filename != eval_frame.__file__:
        frame = frame.f_back
    frame = frame.f_back  # Leave our own torch.compiler.disable, which called us.
    while frame is not None:
        # PyTorch renames the functions it splits, to torch_dynamo_resume_in_NAME_at_LINE.
        name = frame.f_code.co_name.removeprefix("torch_dynamo_resume_in_").split("_at_")[0]
        if name in ("_vjp_with_argnums", "grad_and_value_impl"):
            pullback, compiled = name == "_vjp_with_argnums", None  # jacrev calls the first too.
        elif compiled is None and name in ("_fn", "compile_wrapper"):
            # The nearest of torch.compile and torch.compiler.disable decides.
            if frame.f_code.co_filename == eval_frame.__file__:
                compiled = isinstance(frame.f_locals.get("self"), eval_frame.OptimizeContext)
        frame = frame.f_back
    if pullback and compiled:
        raise RuntimeError(
            f"PyTorch {torch.__version__} can return a zero gradient, without an error, from a compiled "
            "torch.func.jacrev or torch.func.vjp that reaches torchzimtohrli. Use PyTorch 2.12 or later, "
            "use loss.backward() or torch.func.grad, or keep both this call and the function that "
            "torch.func.vjp returns out of torch.compile. Disabling compilation for torch.func.vjp alone can "
            "still give zeros, without this error. Call torch._dynamo.reset() before "
            "any other compiled jacrev or vjp in this process, which can be zero too."
        )


def _compiler_disable(fn):
    """Disable TorchDynamo lazily so importing torchzimtohrli never imports torch._dynamo."""
    disabled = None

    # The check runs in here because PyTorch before 2.7 traces the wrapper below.
    @wraps(fn)
    def checked(*args, **kwargs):
        if _LOSES_PULLBACK and torch._C._functorch.peek_interpreter_stack() is not None:
            _refuse_compiled_pullback()
        return fn(*args, **kwargs)

    @wraps(fn)
    def wrapper(*args, **kwargs):
        nonlocal disabled
        if sys.modules.get("torch._dynamo") is not None:
            target = disabled
            if target is None:
                try:
                    target = torch.compiler.disable(checked, reason=_COMPILE_DISABLE_REASON)
                except TypeError:
                    target = torch.compiler.disable(checked)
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


def _inside_functionalize() -> bool:
    """Return True where ``torch.func.functionalize`` is one of the active transforms."""
    # The compiler cannot trace the next line. This answers True only in code that it traces, unlike
    # is_compiling(), which non-strict torch.export also sets while we run eagerly.
    if torch.compiler.is_dynamo_compiling():
        return False
    return any(level.key().name == "Functionalize" for level in _transform_levels() or ())


def _outside_functionalize(fn):
    """Give plain tensors inside torch.func.functionalize the same result as outside it.

    There, PyTorch wraps each tensor made from Python numbers, such as our filter
    taps. A kernel would read a wrapper as a null pointer, and PyTorch's own
    operations fail later. We change no input, so nothing needs functionalizing,
    and no transform follows a plain tensor. We refuse wrapped ones.
    """

    @wraps(fn)
    def outside(*args, **kwargs):
        if not _inside_functionalize():
            return fn(*args, **kwargs)
        values = (*args, *kwargs.values())
        # Once we suspend the transforms, any operation on a mapped tensor fails inside PyTorch.
        # A backward pass supports mapped cotangents, so only the error below fits it.
        if fn.__name__ != "backward":
            _check_vmap(*values)
        for value in values:
            if isinstance(value, Tensor) and _is_functorch_wrapped(value):
                raise RuntimeError(
                    "torchzimtohrli cannot use a tensor that torch.func.functionalize, or a transform "
                    "with it, wraps; score, and call backward, outside functionalize, or use the original "
                    "waveforms inside it instead of passing them as its arguments"
                )
        from torch._functorch.pyfunctorch import temporarily_clear_interpreter_stack

        with temporarily_clear_interpreter_stack():
            return fn(*args, **kwargs)

    return outside


def _cuda_device_guard(device: torch.device) -> AbstractContextManager[None]:
    """Activate CUDA device context when targeting CUDA and CUDA is available."""
    if device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.device(device)
    return nullcontext()


def _autocast_disabled(device: torch.device) -> AbstractContextManager[None]:
    """Disable caller autocast only when active so non-autocast calls avoid extra guards."""
    if device.type in ("cpu", "cuda") and torch.is_autocast_enabled(device.type):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def check_extent(lanes: int, samples: int) -> None:
    # A full ODAQ trial can span 782,947 samples. Keep the maximum input
    # allocation below the existing 64 x 384,000 bound for long calls.
    if lanes > _MAX_LANES:
        raise ValueError(f"at most {_MAX_LANES} channel pairs are supported")
    limit = 816_000 if lanes <= 28 else 384_000
    if samples > limit:
        raise ValueError(f"at most {limit} samples per channel for {lanes} channel pairs")


def _layout(name: str, signal: Tensor, batched: bool) -> None:
    if not isinstance(signal, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if signal.is_nested or signal.layout != torch.strided:
        raise TypeError(f"{name} must be a dense strided tensor")
    if signal.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32")
    if batched:
        if signal.ndim != 3:
            raise ValueError(f"{name} must have shape [B, C, T] for distance_batch")
    elif signal.ndim not in (1, 2):
        raise ValueError(f"{name} must have shape [T] or [C, T] for distance")
    if signal.numel() == 0:
        raise ValueError(f"{name} must have nonempty axes")
    if signal.ndim > 1 and signal.shape[-2] not in (1, 2):
        raise ValueError(f"{name} must have 1 or 2 channels")


def _check_samples(name: str, signal: Tensor) -> None:
    # aminmax propagates NaNs. Read two extrema per waveform tensor, even on
    # strided views. This validation is separate from the differentiable path.
    lo, hi = torch.aminmax(signal.detach())
    if not (torch.isfinite(lo) & torch.isfinite(hi)):
        raise ValueError(f"{name} must contain only finite samples")
    if not ((lo >= -1) & (hi <= 1)):
        raise ValueError(f"{name} samples must lie in [-1, 1]")


def _is_vmap_tensor(signal: Tensor) -> bool:
    cur = signal
    while cur is not None and _is_functorch_wrapped(cur):
        if _is_batched(cur):
            return True
        cur = _get_unwrapped(cur)
    return False


def _check_vmap(*values: object) -> None:
    if any(isinstance(value, Tensor) and _is_vmap_tensor(value) for value in values):
        raise ValueError(
            "torch.func.vmap is not supported because zimtohrli uses data-dependent "
            "validation and alignment routes; pass batched tensors directly to "
            "zimtohrli or zimtohrli_details for per-example gradients"
        )


def _needs_grad(signal: Tensor) -> bool:
    return (torch.is_grad_enabled() and signal.requires_grad) or (
        torch.autograd.forward_ad.unpack_dual(signal).tangent is not None
    )


def _records_operations(*signals: Tensor) -> bool:
    """Whether hooks, transforms or tangents rule out the hand-derived adjoints."""
    from ._resonator import _context_allows_adjoint

    return not _context_allows_adjoint() or any(
        torch.autograd.forward_ad.unpack_dual(signal).tangent is not None for signal in signals
    )


def check_recorded(lane_samples: int) -> None:
    """Refuse a long derivative before PyTorch records every operation of it."""
    if lane_samples > _MAX_RECORDED_LANE_SAMPLES:
        raise ValueError(
            f"autograd requires B*C*T <= {_MAX_RECORDED_LANE_SAMPLES} when PyTorch records every "
            "operation: create_graph=True, batched cotangents, torch.func, forward mode, saved-tensor hooks "
            "(save_on_cpu, some checkpoints), backend='torch' on CUDA or unavailable CUDA kernels"
        )


def _check_pair(reference: Tensor, estimate: Tensor) -> tuple[int, int]:
    """Validate vmap, dtype, device, extent, grad budget and sample bounds without reshaping."""
    # A trace keeps tensor operations only. It would check the example audio
    # once and then score NaN, Inf or out-of-range audio without an error.
    if torch.jit.is_tracing():
        raise RuntimeError(
            "torch.jit.trace is not supported because a traced program skips the "
            "input range and finiteness checks; call the scorer eagerly"
        )
    _check_vmap(reference, estimate)
    for name, signal in (("reference", reference), ("estimate", estimate)):
        if signal.dtype != torch.float32:
            raise TypeError(f"{name} must have dtype torch.float32")
    if reference.device != estimate.device:
        raise ValueError("reference and estimate must be on the same device")
    if reference.device.type == "mps":
        raise ValueError(
            "waveforms must be on CPU or CUDA; Apple Silicon MPS is currently "
            "unsupported because zimtohrli requires float64 alignment arithmetic "
            "— move waveforms with .cpu() before scoring"
        )
    if reference.device.type not in ("cpu", "cuda"):
        raise ValueError(
            f"waveforms must be on CPU or CUDA, got {reference.device.type!r}; "
            "move waveforms with .cpu() before scoring"
        )

    samples = reference.shape[-1]
    lanes = reference.numel() // samples
    check_extent(lanes, samples)
    if _needs_grad(reference) or _needs_grad(estimate):
        if reference.numel() > _MAX_GRAD_LANE_SAMPLES:
            raise ValueError(f"autograd requires B*C*T <= {_MAX_GRAD_LANE_SAMPLES}")
        # Refuse here what the inputs already show. _score checks the backend that it selects.
        if _records_operations(reference, estimate):
            check_recorded(reference.numel())

    with _cuda_device_guard(reference.device):
        if reference.device.type == "cuda" and torch.cuda.is_available():
            from ._cuda_fused import _check_not_capturing

            _check_not_capturing(reference.device)

        _check_samples("reference", reference)
        _check_samples("estimate", estimate)
    return lanes, samples


def prepare_pair(
    reference: Tensor,
    estimate: Tensor,
    *,
    batched: bool,
    sample_rate: int,
    reduction: str,
) -> tuple[Tensor, Tensor]:
    """Return matching [B,C,T] views, preserving values and gradient ownership."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise TypeError("sample_rate must be an integer")
    if sample_rate != 48_000:
        raise ValueError("sample_rate must be 48000 Hz")
    if not isinstance(reduction, str):
        raise TypeError("reduction must be a string")
    if reduction not in ("mean", "rms", "none"):
        raise ValueError("reduction must be 'mean', 'rms' or 'none'")
    _check_vmap(reference, estimate)

    _layout("reference", reference, batched)
    _layout("estimate", estimate, batched)
    if reference.shape != estimate.shape:
        raise ValueError("reference and estimate must have identical shapes")
    lanes, samples = _check_pair(reference, estimate)
    if batched:
        return reference, estimate
    return reference.view(1, lanes, samples), estimate.view(1, lanes, samples)
