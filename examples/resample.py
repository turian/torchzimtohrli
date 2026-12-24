"""Resample an aligned 44.1 kHz pair to 48 kHz once, then score it.

``fs`` states the rate of the samples we pass. Passing ``fs=48_000`` with
44.1 kHz samples would change their time scale, and a bare tensor cannot reveal
that mistake. We use a short windowed-sinc filter written in Torch for this
example. Another resampler gives slightly different samples and scores.
"""

import math

import torch
from torch import Tensor

from torchzimtohrli import zimtohrli

_UP, _DOWN = 160, 147  # 48_000 / 44_100
_TAPS = 32  # input samples on each side of an output sample


def _resample_44100(x: Tensor) -> Tensor:
    """Resample [N, time] rows, keeping sample 0 at time 0."""
    # Output n = m * 160 + p sits at input time m * 147 + p * 147 / 160.
    phase = torch.arange(_UP, dtype=torch.float64, device=x.device) * _DOWN / _UP
    offset = torch.arange(-_TAPS, _DOWN + _TAPS + 1, dtype=torch.float64, device=x.device)
    distance = phase[:, None] - offset
    window = torch.cos(0.5 * math.pi * (distance / _TAPS).clamp(-1, 1)).square()
    kernel = torch.sinc(0.95 * distance) * window
    kernel = (kernel / kernel.sum(-1, keepdim=True)).to(x.dtype)

    length = (x.shape[-1] * _UP + _DOWN - 1) // _DOWN
    blocks = (length + _UP - 1) // _UP
    # Treat the signal as zero outside the clip.
    right = blocks * _DOWN + _TAPS + 1 - x.shape[-1]
    padded = torch.nn.functional.pad(x, (_TAPS, right))
    out = torch.nn.functional.conv1d(padded[:, None], kernel[:, None], stride=_DOWN)
    return out.transpose(1, 2).flatten(1)[:, :length]


def to_48k(preds: Tensor, target: Tensor, fs: int) -> tuple[Tensor, Tensor]:
    """Return the aligned pair at 48 kHz with every leading axis kept."""
    if preds.shape != target.shape:
        raise ValueError("preds and target must be aligned and have the same shape")
    # An integer filter kernel is all zeros, which would score PCM as silence.
    if not (preds.is_floating_point() and target.is_floating_point()):
        raise TypeError("preds and target must be floating-point waveforms in [-1, 1]")
    if fs == 48_000:
        return preds, target
    if fs != 44_100:
        raise ValueError("this example converts 44100 Hz only")
    pair = torch.stack((preds, target))  # one filter and time origin for both
    out = _resample_44100(pair.reshape(-1, pair.shape[-1]))
    out = out.reshape(*pair.shape[:-1], out.shape[-1])
    # The filter can overshoot. We refuse rather than clip or rescale silently.
    if not torch.isfinite(out).all() or out.abs().max() > 1:
        raise ValueError("resampled audio must be finite and lie in [-1, 1]")
    preds, target = out.unbind()
    return preds, target


def main() -> None:
    t = torch.arange(4_410, dtype=torch.float32) / 44_100
    target = 0.5 * torch.sin(2 * torch.pi * 440 * t).repeat(3, 2, 1)  # [batch, channel, time]
    preds = target * torch.tensor([1.0, 0.8, 0.6]).view(3, 1, 1)

    preds_48k, target_48k = to_48k(preds, target, fs=44_100)
    scores = zimtohrli(preds_48k, target_48k, fs=48_000, channel_dim=-2)
    print("Distances", scores.tolist())


if __name__ == "__main__":
    main()
