"""Experimental segment average over overlapping Hann-weighted segments.

This is not the whole-clip Zimtohrli score. Each segment restarts the
auditory filters, the pair scaling and the alignment, and we have not
compared this average with whole-clip scores on real recordings. It lets
us differentiate a recording longer than the gradient limit, one segment
at a time.

    uv run --locked python examples/long_clips.py

See docs/streaming.md for the weighting rule.
"""

from __future__ import annotations

import torch
from torch import Tensor

from torchzimtohrli import zimtohrli


def segment_plan(samples: int, segment: int, hop: int) -> tuple[list[int], Tensor]:
    """Return segment starts and their normalized float64 weights.

    Segments start every hop samples. We move the last one back to end at
    the last sample, so only a recording shorter than one segment gives a
    short segment. Each sample splits one unit of weight between the
    segments that cover it, in proportion to their periodic Hann windows.
    A segment's weight is the sum of its shares. The window is zero at its
    first sample, so the recording's first sample adds no weight.
    """
    if any(type(n) is not int for n in (samples, segment, hop)):
        raise TypeError("samples, segment and hop must be integers")
    if samples < 1 or segment < 2 or not 0 < hop < segment:
        raise ValueError("require samples >= 1, segment >= 2 and 0 < hop < segment")
    if samples <= segment:
        return [0], torch.ones(1, dtype=torch.float64)
    starts = list(range(0, samples - segment, hop)) + [samples - segment]
    window = torch.hann_window(segment, periodic=True, dtype=torch.float64)
    coverage = torch.zeros(samples, dtype=torch.float64)
    for start in starts:
        coverage[start : start + segment] += window
    coverage[coverage == 0] = 1  # Only sample zero. Its window share is zero.
    weights = torch.stack(
        [(window / coverage[start : start + segment]).sum() for start in starts]
    )
    return starts, weights / weights.sum()


def segment_average(
    preds: Tensor, target: Tensor, *, segment: int = 16_384, hop: int | None = None
) -> Tensor:
    """Return the weighted average of segment distances for (..., time) inputs.

    Every leading index is an independent waveform, as in zimtohrli. When
    preds requires gradients, we also run backward for the mean over those
    waveforms, holding one segment's scorer graph at a time. The returned
    scores are detached. One segment times the number of waveforms must fit
    the 960,000-sample gradient limit. We support first derivatives only.
    """
    if preds.shape != target.shape or preds.ndim == 0:
        raise ValueError("preds and target must have the same (..., time) shape")
    tracked = torch.is_grad_enabled() and preds.requires_grad
    if target.requires_grad and torch.is_grad_enabled():
        raise ValueError("only predictions may require gradients")
    samples = preds.shape[-1]
    starts, weights = segment_plan(samples, segment, segment // 2 if hop is None else hop)
    total = preds.new_zeros(preds.shape[:-1], dtype=torch.float64)
    gradient = torch.zeros_like(preds) if tracked else None
    for start, weight in zip(starts, weights.tolist(), strict=True):
        part = slice(start, start + segment)
        local = preds[..., part].detach().requires_grad_(tracked)
        values = zimtohrli(local, target[..., part], fs=48_000)
        if tracked:
            (grad,) = torch.autograd.grad(weight * values.sum() / values.numel(), local)
            gradient[..., part] += grad
        total += weight * values.detach().double()
    if tracked:
        preds.backward(gradient)
    return total.to(preds.dtype)


def main() -> None:
    generator = torch.Generator().manual_seed(0)
    target = 0.5 * (torch.rand(12_000, generator=generator) - 0.5)
    preds = (target + 0.05 * (torch.rand(12_000, generator=generator) - 0.5)).requires_grad_()
    score = segment_average(preds, target, segment=4_096)
    print(
        f"Segment average (experimental): {score.item():.6f}, "
        f"gradient norm {preds.grad.norm().item():.6f}"
    )


if __name__ == "__main__":
    main()
