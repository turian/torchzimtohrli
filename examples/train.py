"""Differentiable short-window waveform optimization recipe using torchzimtohrli.

Demonstrates experimental, alignment-conditioned local waveform gradients
through ``zimtohrli(preds, target, fs=48_000)`` within the 16,384-sample
autograd budget. Lower dissimilarity indicates closer perceptual match.

The default ``samples=512`` (10.67 ms at 48 kHz) emits only
``ceil(512 / 564) = 1`` frame, so it exercises autograd execution with zero
DTW alignment decisions. Multi-frame temporal DTW alignment requires
``samples > 564`` (and axial warping choices require ``samples >= 1,129``,
i.e., at least 3 frames); see ``docs/streaming.md`` for the stereo-batch vs.
emitted-frames table and ``README.md`` for training gradient caveats before
combining torchzimtohrli with complementary losses.
"""

from __future__ import annotations

import torch
import torchzimtohrli as tz

FS = 48_000


def run_training_demo(steps: int = 6, samples: int = 512) -> dict[str, float]:
    """Optimize a residual-interference suppression weight on a short 48 kHz tone.

    Note: ``samples=512`` fits in one 564-sample frame (0 DTW decisions) to keep
    the offline smoke recipe fast; pass ``samples >= 1129`` (within
    ``B * C * T <= 16_384``) to exercise multi-frame temporal DTW alignment.
    """
    t = torch.arange(samples, dtype=torch.float32) / FS
    target = 0.4 * torch.sin(2.0 * torch.pi * 440.0 * t)
    interference = 0.4 * torch.sin(2.0 * torch.pi * 2200.0 * t)
    # Parameterize residual out-of-band interference; reducing alpha toward 0 lowers dissimilarity.
    alpha = torch.nn.Parameter(torch.tensor(0.4, dtype=torch.float32))
    optimizer = torch.optim.Adam([alpha], lr=0.05)

    with torch.no_grad():
        initial_distance = tz.zimtohrli(
            (target + alpha * interference).clamp(-1.0, 1.0),
            target,
            fs=FS,
        ).item()

    for _ in range(steps):
        optimizer.zero_grad()
        preds = (target + alpha * interference).clamp(-1.0, 1.0)
        loss = tz.zimtohrli(preds, target, fs=FS)
        loss.backward()
        if alpha.grad is None or not torch.isfinite(alpha.grad).all():
            raise RuntimeError("Expected finite gradient with respect to alpha")
        optimizer.step()

    with torch.no_grad():
        final_distance = tz.zimtohrli(
            (target + alpha * interference).clamp(-1.0, 1.0),
            target,
            fs=FS,
        ).item()

    return {
        "initial_distance": initial_distance,
        "final_distance": final_distance,
        "initial_mos": tz.zimtohrli_to_mos(initial_distance),
        "final_mos": tz.zimtohrli_to_mos(final_distance),
        "final_alpha": alpha.detach().item(),
    }


def main() -> None:
    result = run_training_demo()
    print(
        f"Initial Zimtohrli dissimilarity: {result['initial_distance']:.6f} "
        f"(MOS ~{result['initial_mos']:.3f}) -> "
        f"Final: {result['final_distance']:.6f} "
        f"(MOS ~{result['final_mos']:.3f}, alpha={result['final_alpha']:.4f})"
    )


if __name__ == "__main__":
    main()
