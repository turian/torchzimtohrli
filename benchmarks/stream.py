"""Time complete batches through an installed scorer. See docs/streaming.md."""

import argparse
import hashlib
import json
import runpy
import time
from pathlib import Path


def summarize(seconds, batch, samples):
    """Count a stereo pair once, including when the last group is short."""
    import math

    if len(seconds) != 3 or not all(math.isfinite(t) and t > 0 for t in seconds):
        raise ValueError("expected three positive finite batch times")
    rate = batch * len(seconds) / sum(seconds)
    return dict(pairs_per_second=rate, audio_seconds_per_second=rate * samples / 48_000)


def measure(batch, samples, training):
    import torch
    from torchzimtohrli.functional import zimtohrli

    generate = runpy.run_path(str(Path(__file__).with_name("measure.py")))["inputs"]
    target, preds, hashes = generate(4 * batch, 2, samples)
    target, preds = map(torch.from_numpy, (target, preds))
    group = min(batch, 16_384 // (2 * samples)) if training else batch
    if training:
        # Check the actual public refusal before attempting any long graph.
        long = torch.zeros(1).expand(batch, 2, 384_000)
        try:
            zimtohrli(long.requires_grad_(), long.detach())
        except ValueError as exc:
            if "autograd requires" not in str(exc):
                raise
        else:
            raise AssertionError("revisit the training limit")

    def run(index):
        rows = slice(index * batch, (index + 1) * batch)
        scores, grads = [], []
        forward = backward = 0.0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.set_grad_enabled(training):
            for p, t in zip(preds[rows].split(group), target[rows].split(group), strict=True):
                before = time.perf_counter()
                x = p.cuda().requires_grad_(training)
                score = zimtohrli(x, t.cuda(), fs=48_000)
                scores.append(score.detach().cpu())
                torch.cuda.synchronize()
                middle = time.perf_counter()
                forward += middle - before
                if training:
                    (score.sum() / (2 * batch)).backward()
                    grads.append(x.grad.cpu())
                    torch.cuda.synchronize()
                    backward += time.perf_counter() - middle
                del x, score
        values = torch.cat(scores)
        derivative = torch.cat(grads) if training else None
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if values.shape != (batch, 2) or not values.isfinite().all():
            raise ValueError("invalid scores")
        record = dict(
            seconds=elapsed, forward=forward, backward=backward if training else None,
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            scores_sha256=hashlib.sha256(values.numpy()).hexdigest(),
            inputs_sha256=hashlib.sha256(json.dumps(hashes[rows]).encode()).hexdigest(),
        )
        if training:
            if (derivative.shape != preds[rows].shape or not derivative.isfinite().all()
                    or not derivative.ne(0).any(dim=-1).all()):
                raise ValueError("invalid or missing waveform derivative")
            record["gradient_sha256"] = hashlib.sha256(derivative.numpy()).hexdigest()
        return record

    first, warm = run(0), run(0)
    for key in ("scores_sha256", "gradient_sha256"):
        if first.get(key) != warm.get(key):
            raise ValueError(f"changed {key} on replay")
    trials = [run(i) for i in range(1, 4)]
    if len({row["inputs_sha256"] for row in [warm, *trials]}) != 4:
        raise ValueError("reused batch")
    return dict(
        batch=batch, channels=2, samples=samples, training=training, group=group,
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        first=first, warm=warm, trials=trials,
        **summarize([row["seconds"] for row in trials], batch, samples),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, required=True, choices=(16, 32))
    parser.add_argument("--samples", type=int, required=True, choices=(256, 1137, 384000))
    args = parser.parse_args()
    print(json.dumps(measure(args.batch, args.samples, args.samples != 384000), allow_nan=False))
