# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for torchzimtohrli. We port the constants and operations from
# google/zimtohrli bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94
# cpp/zimt/zimtohrli.{h,cc} to functional, batched PyTorch operations.
"""Convert emitted frame energies to perceptual bins, then scale each pair."""

import math
import struct
from typing import NamedTuple

import torch
from torch import Tensor


def _f32(value: float) -> float:
    """Round a shape expression or constant to the source's float precision."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


_BLOCK = 564
_FRAME_RATE = _f32(48_000 / _BLOCK)
_DOWN = _f32(0.5828284197882053)
_UP = _f32(0.6310239126768997)

# LoudnessDb uses a separate gain per band and changes slope every four bands.
_GAIN = (
    0.69111, 0.68478, 0.68763, 0.68845, 0.68595, 0.68576, 0.68883, 0.68932,
    0.68713, 0.69239, 0.68762, 0.68928, 0.68449, 0.69143, 0.69494, 0.69796,
    0.69697, 0.70122, 0.72878, 0.79911, 0.85713, 0.88063, 0.88563, 0.87561,
    0.81948, 0.70435, 0.63479, 0.58382, 0.52065, 0.48390, 0.46452, 0.47952,
    0.52686, 0.63677, 0.75972, 0.89449, 0.97411, 1.01874, 1.01105, 0.99306,
    0.93613, 0.92825, 0.93149, 0.98687, 1.05782, 1.16461, 1.25028, 1.30768,
    1.31484, 1.28574, 1.23002, 1.15336, 1.08800, 1.01472, 0.94610, 0.91856,
    0.87797, 0.85825, 0.82836, 0.82198, 0.81394, 0.82724, 0.84235, 0.86009,
    0.88276, 0.89349, 0.92543, 0.94822, 0.98526, 0.99730, 1.00532, 1.02506,
    1.03689, 1.04897, 1.05307, 1.05817, 1.05174, 1.04766, 1.03553, 1.03437,
    1.03238, 1.05164, 1.08115, 1.13753, 1.21037, 1.31175, 1.44154, 1.52549,
    1.60840, 1.67304, 1.71593, 1.72853, 1.76630, 1.70865, 1.68923, 1.65506,
    1.57241, 1.51275, 1.37840, 1.28644, 1.23809, 1.21714, 1.30432, 1.30430,
    1.33396, 1.34255, 1.33987, 1.35309, 1.35169, 1.35219, 1.35385, 1.35851,
    1.34995, 1.20201, 1.17218, 1.19284, 1.23571, 1.34281, 1.16209, 0.89999,
    0.89264, 1.08696, 0.78787, 0.78445, 1.12917, 0.65317, 1.02086, 1.11196,
)
_SLOPE = (
    -427.1872751241109, -370.2893289163535, -357.01506023770378,
    -301.28879097655118, -216.78500670398833, -168.07806679629724,
    -168.71805754864141, -159.53956835871321, -268.72445005379404,
    -311.16419962879075, -277.03504398276948, -288.39213525341091,
    -305.32237068568082, -258.6335011904703, -254.78634459132866,
    -181.46038594163568, -93.950223670617163, -88.818104801961908,
    -26.156023442931389, -38.752447643769138, -47.906764099227942,
    -21.676071849485375, 10.884646488419072, 21.595865980708961,
    -52.559415237056015, -57.62886752507012, -80.132855392693315,
    -84.248190048411175, -87.193989053900296, -134.86546270102167,
    -146.23587896776439, -211.30970199319108,
)


def _noise_floor() -> tuple[float, ...]:
    # Repeated float additions differ from a double-precision prefix sum.
    noise = _f32(766068.03396368888)
    floor = []
    for slope in _SLOPE:
        for _ in range(4):
            floor.append(noise)
            noise = _f32(noise + _f32(slope))
    return tuple(floor)


_NOISE = _noise_floor()


def spectrogram_steps(num_samples: int) -> int:
    """Reproduce the allocation in Zimtohrli::SpectrogramSteps."""
    if num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    product = _f32(_f32(num_samples) * _FRAME_RATE)
    return math.ceil(_f32(product / 48_000))


def perceptual(energy: Tensor, num_samples: int) -> Tensor:
    """Map [lanes, emitted frames, 128] to the allocated spectrogram."""
    if num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    emitted = (num_samples + _BLOCK - 1) // _BLOCK
    if energy.ndim != 3 or energy.shape[1:] != (emitted, 128):
        raise ValueError(f"expected {emitted} emitted frames with 128 bands")
    allocated = spectrogram_steps(num_samples)
    # A one-step error in the CUDA float32 log can break a peak tie.
    # Keep the floor addition and gain multiplication in float32.
    power = energy[:, :allocated] + torch.tensor(_NOISE, dtype=energy.dtype, device=energy.device)
    bins = power.double().log().float() * torch.tensor(
        _GAIN, dtype=energy.dtype, device=energy.device
    )
    # Analyze copies emitted, mapped frames and fills any excess rows with
    # literal zeros. An unfilled row differs from the loudness of silence.
    if allocated > emitted:
        bins = torch.nn.functional.pad(bins, (0, 0, 0, allocated - emitted))
    return bins


def _maxima(reference: Tensor, estimate: Tensor) -> tuple[Tensor, Tensor]:
    """Return per-lane absolute maxima and first frame-major winners."""
    values, indices = [], []
    for tensor in (reference, estimate):
        flat = tensor.flatten(1).abs()
        if flat.size(1) == 0:
            values.append(flat.new_zeros((flat.size(0),)))
            indices.append(
                torch.zeros((flat.size(0),), dtype=torch.long, device=flat.device)
            )
        else:
            peak = flat.max(dim=1)
            values.append(peak.values)
            indices.append(peak.indices)
    return torch.stack(values, 1), torch.stack(indices, 1)


def _factors(maxima: Tensor) -> Tensor:
    a, b = maxima.unbind(dim=1)
    active = (a > 0) & (b > 0)
    # Make both operands valid *before* division so a zero in an inactive
    # branch cannot contaminate backpropagation. Keep equal positive peaks
    # connected with the midpoint exponent so forward stays 1.0 while backward
    # stays inside the Clarke generalized Jacobian. C++ evaluates pow in double
    # precision, then converts each factor to float for RescaleSpectrogram.
    own = torch.where(active[:, None], maxima, 1.0).double()
    other = own.flip(1)
    mid = 0.5 * (_DOWN + _UP)
    powers = torch.where(
        own > other,
        own.new_full((), _DOWN),
        torch.where(own < other, own.new_full((), _UP), own.new_full((), mid)),
    )
    return torch.pow(other / own, powers).float()


def scale_pair(reference: Tensor, estimate: Tensor) -> tuple[Tensor, Tensor]:
    """Scale the two [lanes, frames, bands] tensors without modifying either."""
    maxima, _ = _maxima(reference, estimate)
    a, b = _factors(maxima).unbind(dim=1)
    return reference * a[:, None, None], estimate * b[:, None, None]


class ScaleFingerprint(NamedTuple):
    """Columns are reference then estimate. The branch is one code per lane."""

    maxima: Tensor
    indices: Tensor
    margins: Tensor
    factors: Tensor
    branch: Tensor


def _runner_up(values: Tensor) -> Tensor:
    flat = values.flatten(1).abs()
    if flat.size(1) < 2:
        return flat.new_zeros((flat.size(0),))
    return flat.topk(2).values[:, 1]


@torch.no_grad()
def scale_fingerprint(reference: Tensor, estimate: Tensor) -> ScaleFingerprint:
    """Inspect the scaling decisions on unscaled spectrograms."""
    maxima, indices = _maxima(reference, estimate)
    a, b = maxima.unbind(dim=1)
    active = (a > 0) & (b > 0)
    branch = torch.where(active, torch.sign(a - b), 0).to(torch.int8)
    runners_up = torch.stack([_runner_up(x) for x in (reference, estimate)], 1)
    return ScaleFingerprint(maxima, indices, maxima - runners_up, _factors(maxima), branch)
