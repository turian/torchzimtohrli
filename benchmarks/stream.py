"""Time complete batches through an installed scorer. See docs/streaming.md."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import sys
import time
from pathlib import Path

if __package__:
    from . import measure as _measure
else:
    # Python -I excludes even the script directory. Only load our sibling here.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import measure as _measure

    sys.path.pop(0)

OBSERVATION_ORIGINS = (
    "executed_public_call",
    "diagnostic_replay",
    "independent_reconstruction",
    "predicted_dispatch",
)


class Unavailable(RuntimeError):
    """The requested device cannot run this measurement."""


def summarize(seconds, batch, samples):
    """Count a stereo pair once, including when the last group is short."""
    if len(seconds) != 3 or not all(math.isfinite(t) and t > 0 for t in seconds):
        raise ValueError("expected three positive finite batch times")
    rate = batch * len(seconds) / sum(seconds)
    return dict(pairs_per_second=rate, audio_seconds_per_second=rate * samples / 48_000)


def _observe_explicit_backend(stack, backend):
    """Observe executed frontend calls when an explicit backend bypasses auto dispatch."""
    observed = []
    if backend == "torch":
        from torchzimtohrli import _api

        orig_drive = _api.drive

        def record_drive(*args, **kwargs):
            observed.append("torch")
            return orig_drive(*args, **kwargs)

        stack.callback(setattr, _api, "drive", orig_drive)
        _api.drive = record_drive
        return observed
    if backend == "cuda_fused":
        from torchzimtohrli import _cuda_fused

        orig_frontend = _cuda_fused.frontend

        def record_frontend(*args, **kwargs):
            observed.append("cuda_fused")
            return orig_frontend(*args, **kwargs)

        stack.callback(setattr, _cuda_fused, "frontend", orig_frontend)
        _cuda_fused.frontend = record_frontend
        return observed
    raise ValueError("backend must be 'auto', 'torch' or 'cuda_fused'")


def measure(batch, samples, training, device="cuda", backend="auto"):
    import torch

    if backend not in ("auto", "torch", "cuda_fused"):
        raise ValueError("backend must be 'auto', 'torch' or 'cuda_fused'")
    cuda = device == "cuda"
    if backend == "cuda_fused" and (training or not cuda):
        raise ValueError("cuda_fused requires CUDA forward scoring")
    if cuda and not torch.cuda.is_available():
        raise Unavailable("CUDA unavailable")
    if training and (torch.is_inference_mode_enabled() or not torch.is_grad_enabled()):
        raise ValueError("training requires gradients enabled before the long-input check")
    from torchzimtohrli.functional import zimtohrli

    target, preds, hashes = _measure.inputs(4 * batch, 2, samples)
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

    with ExitStack() as stack:
        decisions = _measure.observe_dispatch(stack)
        explicit = None if backend == "auto" else _observe_explicit_backend(stack, backend)
        observed_backend = None

        def run(index):
            nonlocal observed_backend
            rows = slice(index * batch, (index + 1) * batch)
            pred_groups = preds[rows].split(group)
            target_groups = target[rows].split(group)
            expected_calls = len(pred_groups)
            decisions.clear()
            if explicit is not None:
                explicit.clear()
            scores, grads = [], []
            forward = backward = 0.0
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.set_grad_enabled(training):
                for p, t in zip(pred_groups, target_groups, strict=True):
                    before = time.perf_counter()
                    x = (p.cuda() if cuda else p).requires_grad_(training)
                    score = zimtohrli(x, t.cuda() if cuda else t, fs=48_000, backend=backend)
                    scores.append(score.detach().cpu())
                    if cuda:
                        torch.cuda.synchronize()
                    middle = time.perf_counter()
                    forward += middle - before
                    if training:
                        (score.sum() / (2 * batch)).backward()
                        grads.append(x.grad.cpu())
                        if cuda:
                            torch.cuda.synchronize()
                        backward += time.perf_counter() - middle
                    del x, score
            values = torch.cat(scores)
            derivative = torch.cat(grads) if training else None
            if cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if backend == "auto":
                if len(decisions) != expected_calls:
                    raise _measure.InvalidMeasurement("missing or extra forward dispatch")
                step_backend = decisions[0]
                if step_backend not in ("torch", "cuda_fused") or any(
                    entry != step_backend for entry in decisions
                ):
                    raise _measure.InvalidMeasurement("unknown or changed forward backend")
                decisions.clear()
            else:
                if decisions:
                    raise _measure.InvalidMeasurement("unexpected auto forward dispatch")
                if len(explicit) != expected_calls:
                    raise _measure.InvalidMeasurement("missing or extra forward dispatch")
                step_backend = explicit[0]
                if step_backend != backend or any(entry != backend for entry in explicit):
                    raise _measure.InvalidMeasurement("unknown or changed forward backend")
                explicit.clear()
            if observed_backend is None:
                observed_backend = step_backend
            elif step_backend != observed_backend:
                raise _measure.InvalidMeasurement("unknown or changed forward backend")
            times = (elapsed, forward, backward) if training else (elapsed, forward)
            if not all(math.isfinite(t) and t > 0 for t in times):
                raise ValueError("invalid stream timing")
            if values.shape != (batch, 2) or not values.isfinite().all():
                raise ValueError("invalid scores")
            record = dict(
                seconds=elapsed, forward=forward, backward=backward if training else None,
                allocated=torch.cuda.max_memory_allocated() if cuda else None,
                reserved=torch.cuda.max_memory_reserved() if cuda else None,
                scores_sha256=hashlib.sha256(values.numpy()).hexdigest(),
                inputs_sha256=hashlib.sha256(json.dumps(hashes[rows]).encode()).hexdigest(),
            )
            if training:
                if (derivative.shape != preds[rows].shape or not derivative.isfinite().all()
                        or not derivative.ne(0).any(dim=-1).all()):
                    raise ValueError("invalid or missing waveform derivative")
                record["gradient_sha256"] = hashlib.sha256(derivative.numpy()).hexdigest()
            return record, values

        first, initial = run(0)
        warm, replay = run(0)
        if first["inputs_sha256"] != warm["inputs_sha256"]:
            raise ValueError("changed inputs on replay")
        torch.testing.assert_close(initial, replay, atol=1e-6, rtol=1e-5)
        if training and first["gradient_sha256"] != warm["gradient_sha256"]:
            raise ValueError("changed gradient_sha256 on replay")
        trials = [run(i)[0] for i in range(1, 4)]
        if len({row["inputs_sha256"] for row in [warm, *trials]}) != 4:
            raise ValueError("reused batch")
    if observed_backend not in ("torch", "cuda_fused"):
        raise _measure.InvalidMeasurement("missing observed forward backend")
    return dict(
        status="MEASURED", observation_origin="executed_public_call",
        device=device, backend=backend, resolved_backend=observed_backend,
        batch=batch, channels=2, samples=samples, training=training, group=group,
        torch=torch.__version__, cuda=torch.version.cuda if cuda else None,
        gpu=torch.cuda.get_device_name() if cuda else None,
        first=first, warm=warm, trials=trials,
        # Score bytes can differ even when the numerical replay check passes.
        score_replay_exact=first["scores_sha256"] == warm["scores_sha256"],
        score_replay_max_abs=(initial.double() - replay.double()).abs().max().item(),
        **summarize([row["seconds"] for row in trials], batch, samples),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, required=True, choices=(16, 32))
    parser.add_argument("--samples", type=int, required=True, choices=(256, 1137, 384000))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--backend", choices=("auto", "torch", "cuda_fused"), default="auto")
    args = parser.parse_args(argv)
    request = dict(vars(args), training=args.samples != 384000)
    try:
        result = measure(**request)
        output = json.dumps(result, allow_nan=False)
    except (Unavailable, ImportError) as exc:
        print(json.dumps(dict(request, status="BLOCKED", reason=str(exc))))
        return 2
    except Exception as exc:
        print(json.dumps(dict(request, status="FAIL", reason=str(exc) or type(exc).__name__)))
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
