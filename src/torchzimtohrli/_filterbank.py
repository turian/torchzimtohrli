# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from google/zimtohrli bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94,
# cpp/zimt/zimtohrli.{h,cc}. We replace the Highway loop with batched
# differentiable PyTorch updates and expose state for independent replay.
"""Rotate the combined FIR and resonator drive into overlapping energy frames."""

import math
from itertools import chain
from typing import NamedTuple

import torch
from torch import Tensor

from ._cpu_loops import loops_for
from ._inputs import _compiler_disable, check_recorded
from ._nsim import _sqrt_f32
from ._resonator import _choose_path, _saved_tensors_hooks_active

_BLOCK = 564
# Samples per group in the adjoint. Whole frames made temporaries large enough
# to slow wide batches below the recorded graph.
_ADJOINT_STEP = 16
# Freq(i) uses entry i+1. The outside entries define the two edge bandwidths.
FREQUENCIES_HZ = (
    17.858,  24.349,  33.199,  42.359,  51.839,  61.651,  71.805,  82.315,
    93.192,  104.449, 116.099, 128.157, 140.636, 153.552, 166.919, 180.754,
    195.072, 209.890, 225.227, 241.099, 257.527, 274.528, 292.124, 310.336,
    329.183, 348.690, 368.879, 389.773, 411.398, 433.778, 456.941, 480.914,
    505.725, 531.403, 557.979, 585.484, 613.950, 643.411, 673.902, 705.459,
    738.119, 771.921, 806.905, 843.111, 880.584, 919.366, 959.503, 1001.04,
    1044.03, 1088.53, 1134.58, 1182.24, 1231.57, 1282.62, 1335.46, 1390.14,
    1446.73, 1505.31, 1565.93, 1628.67, 1693.60, 1760.80, 1830.35, 1902.34,
    1976.84, 2053.94, 2133.74, 2216.33, 2301.81, 2390.27, 2481.83, 2576.58,
    2674.65, 2776.15, 2881.19, 2989.91, 3102.43, 3218.88, 3339.40, 3464.14,
    3593.23, 3726.84, 3865.12, 4008.23, 4156.35, 4309.64, 4468.30, 4632.49,
    4802.43, 4978.31, 5160.34, 5348.72, 5543.70, 5745.49, 5954.34, 6170.48,
    6394.18, 6625.70, 6865.32, 7113.31, 7369.97, 7635.61, 7910.53, 8195.06,
    8489.53, 8794.30, 9109.73, 9436.18, 9774.04, 10123.7, 10485.6, 10860.1,
    11247.8, 11648.9, 12064.2, 12493.9, 12938.7, 13399.0, 13875.3, 14368.4,
    14878.7, 15406.8, 15953.4, 16519.1, 17104.5, 17710.4, 18337.6, 18986.6,
    19658.3, 20352.7,
)


class _Coefficients(NamedTuple):
    decay: Tensor
    gain: Tensor
    cosine: Tensor
    negative_sine: Tensor
    weight: Tensor
    complement: Tensor


def _exp_f32(value: Tensor) -> Tensor:
    # CPU SLEEF and CUDA expf can miss the binary32 exp by up to two steps,
    # which cancellation in 1 - weight magnifies to 128 steps. Keep the input
    # arithmetic in float32 and round back before the next op. This gives the
    # bits of C++ ChunkedAnalyzer's std::exp(float) at the 564 window offsets,
    # not at every binary32 input (see docs/filterbank.md).
    return value.double().exp().float()


def _coefficients(device: torch.device) -> _Coefficients:
    hz = torch.tensor(FREQUENCIES_HZ, device=device, dtype=torch.float32)
    boundaries = _sqrt_f32(hz[1:] * hz[:-1])
    bandwidth = boundaries[1:] - boundaries[:-1]
    center = hz[1:-1]
    # The original pow and scale square root use double precision. The
    # bandwidth, decay, angular step and intermediate gain products are float.
    decay = torch.pow(0.9996073584827937, bandwidth.double() * 0.73227703638356523).float()
    delta = 1.0 - decay
    gain = math.sqrt(931912404783.44507 / _BLOCK) * (delta * delta * delta) * center / bandwidth
    # A one-ulp rotation difference can change the selected path after
    # thousands of updates. Keep the original binary32 angle, then evaluate
    # the 128 rotations in binary64 before rounding the coefficients once.
    angle = (center * (math.tau / 48000)).double()
    position = torch.arange(_BLOCK, device=device, dtype=torch.float32) + 0.5
    exponent = 8.0246040186567118 * ((2.0 / _BLOCK) * position - 1.0)
    weight = (1.0 + _exp_f32(exponent)).reciprocal()
    return _Coefficients(decay, gain, angle.cos().float(), -angle.sin().float(), weight, 1.0 - weight)


class _State(NamedTuple):
    # The phase is common to all lanes because it depends only on time.
    phase: Tensor  # [real/imaginary, 1, band]
    first: Tensor  # [real/imaginary, lane, band]
    second: Tensor
    third: Tensor
    current: Tensor  # [lane, band]
    pending: Tensor
    offset: int


def _initial_state(drive: Tensor, coeff: _Coefficients) -> _State:
    phase = torch.stack((coeff.gain, torch.zeros_like(coeff.gain))).unsqueeze(1)
    # An empty sum gives a connected zero even for a one-sample input, where
    # the injected signal never reaches the last accumulator.
    zero = drive[:, :0].sum(dim=1, keepdim=True).expand(-1, 128)
    pair = zero.expand(2, -1, -1)
    return _State(phase, pair, pair, pair, zero, zero, 0)


def _process(
    chunk: Tensor,
    state: _State,
    coeff: _Coefficients,
    tape: list[tuple[Tensor, Tensor]] | None = None,
) -> tuple[list[Tensor], _State]:
    """Consume [lane, sample] drive values without flushing a partial frame.

    A tape receives the phase that injects each sample and the updated third
    accumulator, the only per-sample values that the adjoint reads.
    """
    phase, first, second, third, current, pending, offset = state
    decay, gain, cosine, negative_sine, weight, complement = coeff
    # The phase rotates once per sample. Swapping its two rows gives both
    # cross terms in one product: [sine * imag, negative_sine * real]. The
    # signs and window weights are fixed, so prepare them once per chunk.
    cross = torch.stack((-negative_sine, negative_sine)).unsqueeze(1)
    weights, complements = weight.unbind(), complement.unbind()
    frames = []
    for sample in chunk.unsqueeze(-1).unbind(dim=1):
        # Only the *decayed* old first accumulator feeds the second. Inject
        # the current drive after both downstream accumulators have advanced.
        decayed = first * decay
        second = torch.addcmul(decayed, second, decay)
        third = torch.addcmul(second, third, decay)
        first = torch.addcmul(decayed, phase, sample)
        if tape is not None:
            tape.append((phase, third))

        # Match SSE2 rounding throughout the shared phase recurrence, including
        # its norm. Contracting a product with the add can break a peak tie.
        phase = cosine * phase + cross * phase.flip(0)

        x, y = third.unbind()
        energy = torch.addcmul(y * y, x, x)
        current = torch.addcmul(current, weights[offset], energy)
        pending = torch.addcmul(pending, complements[offset], energy)
        offset += 1
        if offset == _BLOCK:
            frames.append(current)
            current, pending = pending, torch.zeros_like(pending)
            offset = 0
            real, imag = phase.unbind()
            norm = _sqrt_f32(real.square() + imag.square())
            phase = phase * (gain / norm)

    return frames, _State(phase, first, second, third, current, pending, offset)


def _flush(state: _State) -> list[Tensor]:
    """Fold the pending overlap into a partial frame only."""
    return [state.current + state.pending] if state.offset else []


def _run(
    drive: Tensor,
    coeff: _Coefficients,
    chunk_size: int,
    tape: list[tuple[Tensor, Tensor]] | None = None,
) -> Tensor:
    state = _initial_state(drive, coeff)
    frames = []
    for chunk in drive.split(chunk_size, dim=1):
        if tape is None:
            completed, state = _process(chunk, state, coeff)
        else:
            completed, state = _process(chunk, state, coeff, tape)
        frames.extend(completed)
    frames.extend(_flush(state))
    return torch.stack(frames, dim=1)


def _adjoint(
    grad: Tensor, phases: tuple[Tensor, ...], thirds: tuple[Tensor, ...], coeff: _Coefficients
) -> Tensor:
    """Map [lane, frame, band] energy cotangents to [lane, sample] drive cotangents.

    We run the transposed recurrence backward in time, in autograd's order of
    operations, so that rounding agrees with the recorded graph as well. One probe
    still found a difference, of 4.8e-35.
    """
    samples = len(thirds)
    decay = coeff.decay
    # Each sample's complement goes to the next frame. A final partial frame
    # absorbs its own, and a final complete frame drops it.
    last = grad[:, -1:] if samples % _BLOCK else torch.zeros_like(grad[:, -1:])
    following = torch.cat((grad[:, 1:], last), dim=1)
    # Cotangents of the decayed first and second accumulators and of the third,
    # each already multiplied by the decay that carries it one sample back. The empty
    # sum keeps a one-sample gradient connected for create_graph=True, as in _initial_state.
    first = second = third = grad[:, :0].sum(dim=1).expand(2, -1, -1)
    blocks = []
    for base in reversed(range(0, samples, _BLOCK)):
        end, frame = min(base + _BLOCK, samples), base // _BLOCK
        for start in reversed(range(base, end, _ADJOINT_STEP)):
            stop = min(start + _ADJOINT_STEP, end)
            offsets = slice(start - base, stop - base)
            weight, complement = (w[offsets, None, None] for w in (coeff.weight, coeff.complement))
            energy = weight * grad[:, frame] + complement * following[:, frame]
            # Energy is the squared magnitude of the third accumulator.
            injected = 2 * torch.stack(thirds[start:stop]) * energy[:, None]
            firsts = []
            for row in reversed(injected.unbind()):
                third = row + third
                second = third + second
                firsts.append(first)
                first = (second + first) * decay
                second = second * decay
                third = third * decay
            # Both stacks are [sample, real/imaginary, lane or 1, band].
            products = torch.stack(firsts[::-1]) * torch.stack(phases[start:stop])
            blocks.append(products.sum(dim=(1, 3)).T)
    return torch.cat(blocks[::-1], dim=1)


class _FrameEnergy(torch.autograd.Function):
    """Run the recurrence as one graph node with a hand-derived adjoint."""

    @staticmethod
    def forward(ctx, drive, coeff, chunk_size):
        tape: list[tuple[Tensor, Tensor]] = []
        energy = _run(drive, coeff, chunk_size, tape)
        phases, thirds = zip(*tape)
        ctx.coeff, ctx.chunk_size = coeff, chunk_size
        ctx.save_for_backward(drive, *phases, *thirds)
        return energy

    @staticmethod
    @_compiler_disable
    def backward(ctx, grad):
        drive, *tape = ctx.saved_tensors
        if torch.is_grad_enabled():
            # create_graph=True: PyTorch differentiates the adjoint's own operations,
            # so rebuild the tape as a function of the drive. A nested
            # torch.autograd.grad would find no graph under torch.func.jvp, and
            # would make a checkpoint recompute its region once more.
            check_recorded(drive.numel() // 2)  # The drive holds both inputs.
            tape = []
        if not tape:
            pairs: list[tuple[Tensor, Tensor]] = []
            _run(drive, ctx.coeff, ctx.chunk_size, pairs)
            tape = [*chain(*zip(*pairs))]
        samples = drive.shape[1]
        return _adjoint(grad, tape[:samples], tape[samples:], ctx.coeff), None, None


class _UntapedFrameEnergy(_FrameEnergy):
    """Save only the drive, and run the recurrence again during backward.

    A checkpoint exists to save memory, so inside one we do not keep the tape.
    """

    # See _CheckpointedResonate.
    backward = staticmethod(torch._disable_dynamo(_FrameEnergy.backward))

    @staticmethod
    def forward(drive, coeff, chunk_size):
        return _run(drive, coeff, chunk_size)

    @staticmethod
    def setup_context(ctx, inputs, output):
        drive, ctx.coeff, ctx.chunk_size = inputs
        ctx.save_for_backward(drive)

    @staticmethod
    def vmap(info, in_dims, *operands):
        # PyTorch skips this rule when vmap wraps none of the operands.
        raise RuntimeError("a mapped drive must use the recorded graph")


def frame_energy(drive: Tensor, *, chunk_size: int | None = None, compiled: bool = False) -> Tensor:
    """Map a float32 [lane, sample] drive to [lane, emitted step, 128] energies.

    With compiled=True we run the recurrence in C where loops_for allows it.
    """
    if drive.ndim != 2 or not all(drive.shape) or drive.dtype != torch.float32:
        raise ValueError("expected a nonempty float32 drive of shape [lanes, samples]")
    if chunk_size is None:
        chunk_size = _BLOCK
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    coeff = _coefficients(drive.device)
    loops = loops_for(drive) if compiled else None
    if loops is not None and all(type(c) is Tensor and not c.requires_grad for c in coeff):
        return loops.bank(drive, _BLOCK, coeff)
    operands = _choose_path(drive)
    # The adjoint holds the coefficients constant.
    if operands is None or any(c.requires_grad for c in coeff):
        return _run(drive, coeff, chunk_size)
    node = _UntapedFrameEnergy if _saved_tensors_hooks_active() else _FrameEnergy
    return node.apply(*operands, coeff, chunk_size)
