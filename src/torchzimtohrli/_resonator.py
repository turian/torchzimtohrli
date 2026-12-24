# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from google/zimtohrli bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94
# cpp/zimt/zimtohrli.{h,cc}. We translate Resonator::Update and the two
# ChunkedAnalyzer kernels to batched PyTorch and add optional state traces.
"""Build the scalar drive for each independent lane of the rotator bank."""

import inspect
import re
import weakref
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from functools import cache
from itertools import chain
from typing import NamedTuple

import torch
from torch import Tensor

_MUL0 = 0.97018703367139569
_MUL1 = -0.02209312182872265

_RESONATOR = (
    -0.0076247065632976318,  0.0039104155534537069,
    0.0006684663662401936,   0.0071559704794996589,
    -0.0027931528839390098,  0.0001368658992949717,
    -0.0065802540559526824,  -0.006574266432654235,
    0.0034740030608061525,   0.0030263702264320012,
    -0.0029378401470635364,  0.0034368516858611412,
    0.0020915727560313845,   -0.001541122014895714,
    0.0033152434154573407,   0.0015489639154823477,
    -0.012691890416423556,   -0.00027840484849307723,
    -0.0010427818083574192,  -0.0087889956707155811,
    -0.0066266333272295289,  -0.00080043637110705163,
    -0.0072998536521213225,  0.0036816757141278035,
    -0.00031555808271841742, 0.00099264355318687508,
    -0.0012897138783731826,  0.0013771982014390573,
    0.0070121198631592861,   -0.0016488166452599629,
    -0.00727301918260589,    0.010964231292090421,
)

_LINEAR = (
    -0.19947158175459692,   0.020092596724127186,    -0.065549345816240306,
    0.059315467827374985,   0.24679907672434401,     -0.14582584331716622,
    -0.083626881941168935,  0.31874018187263292,     0.22397287387339976,
    0.036279108994617872,   -0.13919343535956649,    0.04950990842192754,
    -0.027271514202057801,  -0.00099846257278084238, -0.10798654028268029,
    -0.10489917207275569,   -0.095906755569884164,   -0.21168952706515187,
    0.83249555081867532,    0.58484205043268755,     -0.21828800943250842,
    0.080106893472851701,   0.93016317182367492,     -0.49663918345960828,
    -1.6197347842868257,    -0.18383066061195377,    0.6236802270978099,
    1.1976849288800944,     -0.70212522492743401,    0.90598962344860279,
    -0.0018858573753579057, -0.41452533138089309,
)

_LOOKAHEAD = 31
_DEFAULT_CHUNK = 2048

# Private PyTorch helpers. If a release drops either one, assume that a transform
# is active. _plain_reverse then always selects the slower recorded graph.
_transforms_active = getattr(torch._C, "_are_functorch_transforms_active", lambda: True)
_is_functorch_wrapped = getattr(torch._C._functorch, "is_functorch_wrapped_tensor", lambda _: True)
_unwrap = getattr(torch._C._functorch, "get_unwrapped", None)
_top_hooks = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", lambda _: None)


def _same(tensor: Tensor) -> Tensor:
    return tensor


def _has_nesting_fix(version: str) -> bool:
    """Whether this PyTorch has 2.12's fix for nested checkpoints.

    Before 2.12, forward mode recomputes some of them with the wrong saved
    tensors, in PyTorch alone too. Most such calls raise by chance. Hiding our
    tensors turned one of those errors into a wrong gradient. Later releases
    still get other nested checkpoints wrong under forward mode. Early 2.12
    pre-releases lack the fix, so we accept only releases of 2.12, and reject
    versions we cannot read.
    """
    match = re.match(r"(\d+)\.(\d+)\.\d+(.*)", version, re.DOTALL)
    if match is None:
        return False
    minor = int(match[1]), int(match[2])
    released = re.fullmatch(r"(\.post\d+)?(\+[\w.]+)?", match[3]) is not None
    return minor > (2, 12) or (minor == (2, 12) and released)


def _frame_of(pack: Callable) -> tuple[object | None, bool]:
    """The checkpoint that owns a pack hook, and whether this is its forward pass."""
    pack = inspect.unwrap(pack)
    if getattr(pack, "__module__", None) != "torch.utils.checkpoint":
        return None, False
    names = getattr(getattr(pack, "__code__", None), "co_freevars", ())
    cells = dict(zip(names, getattr(pack, "__closure__", None) or ()))
    if "frame" in cells:
        return cells["frame"].cell_contents, True
    if "target_frame_ref" in cells:
        return cells["target_frame_ref"].cell_contents(), False
    return None, False


@cache
def _reads_frames() -> bool:
    """Whether this PyTorch lets both passes of a checkpoint find the same object.

    We ask only inside a checkpoint, which has already loaded this module and
    PyTorch's compiler. Importing this package must stay fast.
    """
    from torch.utils import checkpoint

    try:
        frame = checkpoint._CheckpointFrame(None, True, None, None)
        first = checkpoint._checkpoint_hook(frame).pack_hook
        second = checkpoint._recomputation_hook(weakref.ref(frame), 0).pack_hook
        # _stands_alone needs all of these.
        torch._C._len_torch_dispatch_stack()
        torch._C._autograd._push_saved_tensors_default_hooks
        torch._C._autograd._pop_saved_tensors_default_hooks
        torch.autograd.forward_ad._current_level
        return _frame_of(first) == (frame, True) and _frame_of(second) == (frame, False)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


# Otherwise calls under hooks keep the recorded graph and the hooks see it.
_HIDES_SAVES = (
    _has_nesting_fix(torch.__version__)
    and hasattr(torch._C._functorch, "is_functorch_wrapped_tensor")
    and _unwrap is not None
)


def _top_pack() -> Callable | None:
    hooks = _top_hooks(False)
    return hooks and hooks[0]


def _stands_alone() -> bool:
    """Whether nothing surrounds the innermost checkpoint's forward pass.

    Inside another hook, forward mode can recompute a gradient penalty that the
    adjoint in the forward pass cannot match. A selective checkpoint matches
    operations by position too, and it runs under a dispatch mode. In all such
    cases both passes keep the recorded graph.
    """
    if (
        _transforms_active()
        or torch._C._len_torch_dispatch_stack()
        or torch.autograd.forward_ad._current_level >= 0
    ):
        return False
    hooks = _top_hooks(False)
    torch._C._autograd._pop_saved_tensors_default_hooks()
    try:
        return _top_hooks(False) is None
    finally:
        torch._C._autograd._push_saved_tensors_default_hooks(*hooks)


def _checkpoint_hides_saves() -> bool:
    """Whether the innermost hook is a checkpoint that uses our adjoint.

    The forward pass decides and we store its choice on the checkpoint, so the
    recomputation cannot decide differently. For example, a checkpoint inside a
    selective one sees the outer dispatch mode in its forward pass only. All
    other saved-tensor hooks, such as save_on_cpu, see the recorded graph.
    """
    frame, forward = _frame_of(_top_pack())
    if frame is None or not _reads_frames():
        return False
    if forward and not hasattr(frame, "_torchzimtohrli_hides"):
        frame._torchzimtohrli_hides = _stands_alone()
    return getattr(frame, "_torchzimtohrli_hides", False)


class DriveTrace(NamedTuple):
    """[lane, physical sample] values, with accumulators after each update."""

    resonator_fir: Tensor
    linear_fir: Tensor
    acc0: Tensor
    acc1: Tensor
    drive: Tensor


def _dot32(windows: Tensor, taps: Tensor) -> Tensor:
    # Fix the reduction tree across batch sizes and chunk boundaries. The
    # Highway implementation can use a different SIMD width or fused multiply-add.
    products = windows * taps
    lanes = products[..., :8] + products[..., 8:16]
    lanes = lanes + products[..., 16:24]
    lanes = lanes + products[..., 24:32]
    lanes = lanes[..., :4] + lanes[..., 4:8]
    lanes = lanes[..., :2] + lanes[..., 2:4]
    return lanes[..., 0] + lanes[..., 1]


def _saved_tensors_hooks_active() -> bool:
    """Whether a saved-tensor hook, such as a checkpoint's, is on PyTorch's stack.

    PyTorch refuses to disable hooks while one is active, and restores the
    caller's setting either way. Any other refusal also counts as active.
    """
    try:
        with torch.autograd.graph.disable_saved_tensors_hooks("checking for active hooks"):
            return False
    except RuntimeError:
        return True


def _follow_checkpoint(plain: bool, tensor: Tensor) -> Callable[[Tensor], Tensor] | None:
    """Match a call in the recomputation with the same call in the forward pass.

    We match by order among the calls made with gradients, the only calls that
    save tensors. We return the unpack hook for the tensor that our node saves, or None if the
    forward pass did not use the adjoint. The checkpoint recomputes what follows
    the score, so our adjoint must read the recomputed tensor too. It can differ
    if a random draw, a parameter or an operation's rounding changed in between,
    and a gradient that mixes both passes matches neither. The checkpoint
    recomputes before our adjoint runs, because the rest of the score saves
    tensors.
    """
    pack = _top_pack()
    frame, forward = _frame_of(pack)
    calls = vars(frame).setdefault("_torchzimtohrli_calls", [])
    if forward:
        call = [tensor.detach() if plain else None]
        calls.append(call)
        return (lambda _: call[0]) if plain else None
    # Each recomputation has its own hook, and repeats the calls in order.
    index = getattr(pack, "_torchzimtohrli_index", 0)
    pack._torchzimtohrli_index = index + 1
    first = calls[index][0] if index < len(calls) else None
    if first is None and not plain:
        return None
    if index < len(calls):
        # Forward mode wraps the output of every operation, so it can wrap our
        # input in this pass only. The adjoint needs just the value.
        with torch.no_grad():
            while _is_functorch_wrapped(tensor):
                tensor = _unwrap(tensor)
            tensor = torch.autograd.forward_ad.unpack_dual(tensor).primal.detach()
        if first is None or first.shape != tensor.shape:
            # For example, only the forward pass made an earlier score of
            # another size. We do not rely on the checkpoint to notice.
            raise RuntimeError(
                "a checkpoint recomputed a score in another way than its forward pass; "
                "make the same scores in the same order in both passes"
            )
        calls[index][0] = tensor
    return _same


@contextmanager
def _private_saves(*tensors: Tensor) -> Iterator[Callable[[Tensor], Tensor] | None]:
    """Keep what our adjoints save away from an ordinary checkpoint.

    A non-reentrant checkpoint matches saved tensors by position. If its forward
    and its recomputation save different tensors, it can return a wrong gradient
    silently, even for work after the score. Inside this context it sees none of
    ours, for example when only the recomputation runs under forward mode.

    We yield None if we hide nothing. Otherwise we yield an unpack hook for the
    first tensor that reads its recomputed value. Calls that the adjoints cannot
    serve in the forward pass, and all CUDA calls, stay visible to the checkpoint
    in both passes.
    """
    if (
        _HIDES_SAVES
        and tensors[0].device.type == "cpu"
        and _saved_tensors_hooks_active()
        # A call without gradients saves nothing, so we do not match it. The
        # recomputation can skip such a call, as our metric does with its totals.
        and torch.is_grad_enabled()
        and _checkpoint_hides_saves()
    ):
        latest = _follow_checkpoint(_only_reverse(*tensors), tensors[0])
        if latest is not None:
            with torch.autograd.graph.saved_tensors_hooks(_same, _same):
                yield latest
            return
    yield None


def _refuse_inner_graph(recorded: Tensor) -> None:
    """Refuse create_graph=True through a recomputation that cannot use the adjoint.

    An inner backward that records its own graph shows the checkpoint what it
    saves. The adjoint in the forward pass saved other tensors, so we raise
    instead of trusting the checkpoint to notice.
    """
    if recorded.requires_grad:
        recorded.register_hook(_check_inner_graph)


def _check_inner_graph(grad: Tensor) -> None:
    if torch.is_grad_enabled() and _saved_tensors_hooks_active():
        raise RuntimeError(
            "create_graph=True inside a checkpoint does not support a torch.func transform "
            "of the score; move one of them outside"
        )


def _top_is_ours() -> bool:
    return _HIDES_SAVES and _top_pack() is _same


def _only_reverse(*tensors: Tensor) -> bool:
    """Whether these are CPU tensors that no transform wraps and that need a gradient."""
    return (
        torch.is_grad_enabled()
        and any(t.requires_grad for t in tensors)
        and all(
            t.device.type == "cpu"
            and not _is_functorch_wrapped(t)
            and torch.autograd.forward_ad.unpack_dual(t).tangent is None
            for t in tensors
        )
    )


def _plain_reverse(*tensors: Tensor) -> bool:
    """Whether only CPU reverse mode can differentiate this call.

    Forward-mode duals and torch.func transforms keep the recorded operations.
    An active transform matters even when it wraps none of these tensors.

    Where we hide our saves, we ignore a transform that wraps none of them. A
    checkpoint can run its forward normally and its recomputation inside
    torch.func.vmap. If the region itself calls backward with create_graph=True,
    that inner backward saves tensors too, and they match only if both passes use
    the same node. Under any other hook, both passes use the recorded graph.
    """
    return (
        (_top_is_ours() if _saved_tensors_hooks_active() else not _transforms_active())
        and _only_reverse(*tensors)
    )


def _replay(excitation: Tensor, x: Tensor, y: Tensor) -> Iterator[tuple[Tensor, Tensor]]:
    """Update both accumulators once per sample with ordinary PyTorch operations."""
    for u in excitation.unbind(dim=1):
        x = _MUL0 * x + _MUL1 * y + u
        y = y + x
        yield x, y


def _replay_stacked(excitation: Tensor, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    xs, ys = zip(*_replay(excitation, x, y))
    return torch.stack(xs, dim=1), torch.stack(ys, dim=1)


class _Resonate(torch.autograd.Function):
    """Run _replay as one graph node with a hand-derived adjoint.

    The recurrence is linear, so its adjoint reads no intermediate state. We
    save the inputs only to rebuild the graph for create_graph=True.
    """

    @staticmethod
    def forward(excitation, x, y):
        return _replay_stacked(excitation, x, y)

    @staticmethod
    def setup_context(ctx, inputs, outputs):
        ctx.save_for_backward(*inputs)

    @staticmethod
    def vmap(info, in_dims, *operands):
        # PyTorch skips this rule when vmap wraps none of the operands.
        raise RuntimeError("a mapped excitation must use the recorded graph")

    @staticmethod
    def backward(ctx, grad_x, grad_y):
        if torch.is_grad_enabled():
            # create_graph=True: differentiate the recorded operations instead.
            inputs = ctx.saved_tensors
            wanted = [t for t, need in zip(inputs, ctx.needs_input_grad) if need]
            grads = iter(torch.autograd.grad(
                _replay_stacked(*inputs), wanted, (grad_x, grad_y), create_graph=True
            ))
            return tuple(next(grads) if need else None for need in ctx.needs_input_grad)
        # Accumulate in autograd's order so that rounding agrees as well.
        rows_x, rows_y = grad_x.unbind(dim=1), grad_y.unbind(dim=1)
        carry_x = carry_y = torch.zeros_like(rows_x[0])
        drives = []
        for row_x, row_y in zip(reversed(rows_x), reversed(rows_y)):
            adjoint_y = row_y + carry_y
            adjoint_x = row_x + carry_x + adjoint_y
            drives.append(adjoint_x)
            carry_x = _MUL0 * adjoint_x
            carry_y = adjoint_y + _MUL1 * adjoint_x
        return torch.stack(drives[::-1], dim=1), carry_x, carry_y


class _CheckpointedResonate(_Resonate):
    """Keep torch.compile from tracing the loop that create_graph=True records.

    Tracing it took up to 77 seconds. This wrapper loads the compiler, which a
    checkpoint has already done, so ordinary calls do not use it.
    """

    backward = staticmethod(torch._disable_dynamo(_Resonate.backward))


def _resonate(excitation: Tensor, x: Tensor, y: Tensor) -> Iterable[tuple[Tensor, Tensor]]:
    """Replay a supplied resonator FIR output, returning each post-update state."""
    with _private_saves(excitation, x, y) as hidden:
        if not _plain_reverse(excitation, x, y):
            # This only multiplies by constants and adds, so it saves nothing.
            return _replay(excitation, x, y)
        node = _CheckpointedResonate if hidden else _Resonate
        xs, ys = node.apply(excitation, x, y)
    return zip(xs.unbind(dim=1), ys.unbind(dim=1))


def _run(
    chunks: Iterable[Tensor],
    template: Tensor,
    traces: list[DriveTrace] | None,
) -> Tensor:
    """Consume [lanes, time] chunks in order, with exactly one final flush."""
    kernels = torch.tensor((_RESONATOR, _LINEAR), dtype=template.dtype, device=template.device)
    lanes = template.shape[0]
    x = template.new_zeros((lanes,))
    y = template.new_zeros((lanes,))
    pending = template[:, :0]
    outputs = []
    for part in chain(chunks, (template.new_zeros((lanes, _LOOKAHEAD)),)):
        samples = torch.cat((pending, part), dim=1)
        if samples.shape[1] <= _LOOKAHEAD:
            pending = samples
            continue
        windows = samples.unfold(1, _LOOKAHEAD + 1, 1)
        pending = samples[:, -_LOOKAHEAD:]
        excitation = _dot32(windows, kernels[0])
        linear = _dot32(windows, kernels[1])

        resonated = []
        second = []
        for x, y in _resonate(excitation, x, y):
            resonated.append(x)
            if traces is not None:
                second.append(y)
        acc0 = torch.stack(resonated, dim=1)
        combined = acc0 + linear
        outputs.append(combined)
        if traces is not None:
            traces.append(
                DriveTrace(excitation, linear, acc0, torch.stack(second, 1), combined)
            )
    return torch.cat(outputs, dim=1)


def _chunks(waveforms: Tensor, chunk_size: int | None) -> Iterable[Tensor]:
    if chunk_size is None:
        chunk_size = _DEFAULT_CHUNK
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if waveforms.ndim != 2 or waveforms.numel() == 0:
        raise ValueError("drive requires nonempty [lanes, samples] waveforms")
    if waveforms.dtype != torch.float32:
        raise TypeError("drive requires float32 waveforms")
    return (
        waveforms[:, start : start + chunk_size]
        for start in range(0, waveforms.shape[1], chunk_size)
    )


def drive(waveforms: Tensor, *, chunk_size: int | None = None) -> Tensor:
    """Return one combined drive sample per physical input sample in each lane."""
    return _run(_chunks(waveforms, chunk_size), waveforms, None)


def trace_drive(waveforms: Tensor, *, chunk_size: int | None = None) -> DriveTrace:
    """Retain both FIRs and both states for diagnostic replay on short fixtures."""
    blocks: list[DriveTrace] = []
    combined = _run(_chunks(waveforms, chunk_size), waveforms, blocks)
    trace = DriveTrace(
        *(torch.cat([block[i] for block in blocks], dim=1) for i in range(4)),
        combined,
    )
    # Time first, then operation, then lane. Keep this synchronization out of
    # ordinary scoring, where inputs have already passed domain validation.
    finite = torch.stack([torch.isfinite(field).T for field in trace], dim=1)
    if not finite.all():
        sample, stage, lane = (~finite).nonzero()[0].tolist()
        raise FloatingPointError(
            f"nonfinite {trace._fields[stage]} at sample {sample}, lane {lane}"
        )
    return trace
