"""Observe the installed ODAQ forward and its actual NSIM operands."""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

from torchzimtohrli import _api, functional


@contextmanager
def guard(device, pairs):
    if device not in ("cpu", "cuda"):
        raise ValueError("invalid ODAQ device")
    if len(pairs) != 210 or any(p["channels"] != 2 for p in pairs):
        raise ValueError("expected 210 stereo trials")

    # The pinned ODAQ scorer groups equal durations in first-seen order.
    counts = Counter(p["samples_per_channel"] for p in pairs)
    batches = [
        (min(14, count - start), 2, samples)
        for samples, count in counts.items() for start in range(0, count, 14)
    ]
    forward, nsim = functional.zimtohrli, _api.nsim
    calls = channels = 0

    def checked_forward(preds, target, *args, **kwargs):
        nonlocal calls, channels
        if preds.device.type != device or target.device != preds.device:
            raise ValueError("wrong ODAQ input device")
        if calls >= len(batches) or preds.shape != batches[calls] or target.shape != preds.shape:
            raise ValueError("unexpected ODAQ batch")
        lanes = preds.shape[0] * 2
        observations = 0

        def checked_nsim(reference, estimate, paths, lengths, **options):
            nonlocal observations
            # A CPU forward copied back to CUDA still exposes CPU operands here.
            for operand in (reference, estimate, paths, lengths):
                if operand.device != preds.device or operand.shape[0] != lanes:
                    raise ValueError("wrong NSIM operand device or channel count")
            result = nsim(reference, estimate, paths, lengths, **options)
            if result.device != preds.device or result.shape != (lanes,):
                raise ValueError("wrong NSIM result device or channel count")
            observations += 1
            return result

        # _score looks up the imported alias in _api, not in _nsim.
        with patch.object(_api, "nsim", checked_nsim):
            values = forward(preds, target, *args, **kwargs)
        if observations != 1:
            raise ValueError("expected one NSIM call per ODAQ forward")
        if values.device != preds.device or values.shape != preds.shape[:-1]:
            raise ValueError("wrong ODAQ output device or channel count")
        calls += 1
        channels += values.numel()
        return values

    with patch.object(functional, "zimtohrli", checked_forward):
        yield
    if calls != len(batches) or channels != 420:
        raise ValueError("incomplete ODAQ forward coverage")
