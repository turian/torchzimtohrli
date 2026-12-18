"""Evaluate aligned 48 kHz stereo batches with the unified torchzimtohrli API.

Demonstrates PyTorch/TorchMetrics ``(preds, target)`` scoring
(``zimtohrli(..., channel_dim=-2)``), the strictly keyword-only diagnostic
helper (``zimtohrli_details(reference=..., degraded=...)``), approximate MOS
mapping (``zimtohrli_to_mos``), and optional ``Zimtohrli`` state accumulation.
"""

from __future__ import annotations

import importlib.util

import torch
import torchzimtohrli as tz

FS = 48_000


def make_synthetic_batch(samples: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a [B, 2, T] float32 stereo batch of clean, mild, and strong degradations."""
    t = torch.arange(samples, dtype=torch.float32) / FS
    left = 0.35 * torch.sin(2.0 * torch.pi * 440.0 * t)
    right = 0.30 * torch.sin(2.0 * torch.pi * 660.0 * t)
    clean = torch.stack((left, right))
    mild = torch.stack((
        left + 0.04 * torch.sin(2.0 * torch.pi * 1760.0 * t),
        right * 0.85,
    )).clamp(-1.0, 1.0)
    strong = torch.stack((
        left.roll(23) * 0.5 + 0.15 * torch.sin(2.0 * torch.pi * 2400.0 * t),
        torch.zeros_like(right),
    )).clamp(-1.0, 1.0)

    preds = torch.stack((clean, mild, strong))
    target = torch.stack((clean, clean, clean))
    return preds, target


@torch.no_grad()
def evaluate_batch(preds: torch.Tensor, target: torch.Tensor) -> dict[str, object]:
    """Score a stereo [B, 2, T] batch and return mean/RMS dissimilarities and MOS."""
    mean_scores = tz.zimtohrli(preds, target, fs=FS, channel_dim=-2)
    details_mean = tz.zimtohrli_details(
        reference=target, degraded=preds, fs=FS, channel_dim=-2, channel_reduction="mean"
    )
    details_rms = tz.zimtohrli_details(
        reference=target, degraded=preds, fs=FS, channel_dim=-2, channel_reduction="rms"
    )
    assert torch.equal(mean_scores, details_mean.distance)
    assert torch.equal(details_mean.mos, tz.zimtohrli_to_mos(mean_scores))
    assert details_mean.sample_rate == FS

    metric_mean = None
    if importlib.util.find_spec("torchmetrics") is not None:
        metric = tz.Zimtohrli(fs=FS, channel_dim=-2).to(preds.device)
        metric.update(preds[:1], target[:1])
        metric.update(preds[1:], target[1:])
        metric_mean = metric.compute().item()

    return {
        "distance_mean": details_mean.distance.tolist(),
        "distance_rms": details_rms.distance.tolist(),
        "channel_distances": details_mean.channel_distances.tolist(),
        "mos_mean": details_mean.mos.tolist(),
        "batch_mean": mean_scores.mean().item(),
        "metric_mean": metric_mean,
    }


def main() -> None:
    preds, target = make_synthetic_batch()
    summary = evaluate_batch(preds, target)
    print("Stereo mean dissimilarity (preds, target):", [round(v, 6) for v in summary["distance_mean"]])
    print("Stereo RMS dissimilarity (CLI/ODAQ):     ", [round(v, 6) for v in summary["distance_rms"]])
    print("Approximate MOS (1-5):                   ", [round(v, 3) for v in summary["mos_mean"]])
    print(f"Batch mean dissimilarity:                 {summary['batch_mean']:.6f}")
    if summary["metric_mean"] is not None:
        print(f"Zimtohrli metric mean:                    {summary['metric_mean']:.6f}")


if __name__ == "__main__":
    main()
