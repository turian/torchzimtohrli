"""Backpropagate one mean per complete batch of 16 or 32 stereo pairs.

Save each batch with numpy.savez(path, preds=preds, target=target). Both
arrays have shape [B, 2, T], with signed float32 samples at 48 kHz.

    uv run --locked python examples/batched_backward.py first.npz second.npz

Each line gives the batch index, pair count, mean distance and L2 norm
of the gradient with respect to the predicted samples.

We split only B. One stereo pair must fit the 16,384-sample gradient
limit, so the eight-second forward workload cannot use this example.
"""

import argparse

import torch
from torch import Tensor

from torchzimtohrli.functional import zimtohrli


def backward_batch(preds: Tensor, target: Tensor, *, max_pairs: int = 32) -> Tensor:
    """Accumulate the complete batch mean's gradient and return detached [B, 2] scores.

    We keep targets fixed. With model outputs, clear parameter gradients
    before calling and update the model once afterwards. The original
    model graph stays live until the final backward call. Each scorer
    graph lasts for just one group. This computes first derivatives only.
    """
    if preds.ndim != 3 or preds.shape != target.shape or preds.shape[:2] not in ((16, 2), (32, 2)):
        raise ValueError("expected matching complete stereo batches [16 or 32, 2, T]")
    batch, channels, samples = preds.shape
    if samples == 0 or type(max_pairs) is not int or max_pairs < 1:
        raise ValueError("samples and max_pairs must be positive")
    group = min(max_pairs, 16_384 // (channels * samples))
    if not group:
        raise ValueError("one stereo pair exceeds the gradient limit of 8192 samples per channel")
    if not torch.is_grad_enabled():
        raise RuntimeError("backward_batch requires gradients to be enabled")
    if not preds.requires_grad or target.requires_grad:
        raise ValueError("only predictions must require gradients")

    scores = preds.new_empty((batch, channels))
    gradient = torch.empty_like(preds)
    for start in range(0, batch, group):
        part = slice(start, start + group)
        local = preds[part].detach().requires_grad_()
        values = zimtohrli(local, target[part], fs=48_000)
        # Even a short final group uses the denominator of the entire batch.
        (grad,) = torch.autograd.grad(values.sum() / scores.numel(), local)
        gradient[part] = grad
        scores[part] = values.detach()
        del values

    # Apply the chain rule once, including when predictions share a model.
    preds.backward(gradient)
    return scores


def main(paths, device="cpu"):
    import numpy as np

    for index, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as batch:
            preds = torch.from_numpy(batch["preds"]).to(device).requires_grad_()
            target = torch.from_numpy(batch["target"]).to(device)
        scores = backward_batch(preds, target)
        print(index, len(scores), scores.mean().item(), preds.grad.norm().item())
        del preds, target, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    main(args.paths, args.device)
