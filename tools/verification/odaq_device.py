"""Observe the installed ODAQ forward and its actual NSIM operands."""

from collections import Counter
from contextlib import contextmanager
import ctypes
import hashlib
import inspect
import os
from unittest.mock import patch

import torch
from torchzimtohrli import _api, functional


def _stereo_hashes(batch):
    """Hash each logical [channel, sample] row as contiguous little-endian binary32."""
    if batch.dtype != torch.float32:
        raise ValueError("expected binary32 ODAQ samples")
    # The installed distribution check has no NumPy. The scorer requires a little-endian host.
    rows = batch.detach().cpu().contiguous()
    return [hashlib.sha256(ctypes.string_at(row.data_ptr(), row.nbytes)).hexdigest() for row in rows]


@contextmanager
def guard(device, pairs, selected=None):
    """Observe the whole plan, or only the selected batches of it, numbered from one."""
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
    if selected is not None:
        if (not selected or selected != sorted(set(selected))
                or selected[0] < 1 or selected[-1] > len(batches)):
            raise ValueError("invalid ODAQ batch numbers")
        batches = [batches[number - 1] for number in selected]
    lanes_expected = 2 * sum(rows for rows, _, _ in batches)
    forward, nsim = functional.zimtohrli, _api.nsim
    calls = channels = 0
    records = [] if os.environ.get("ZIMT_OBSERVE_CALLS") == "1" else None

    def checked_forward(preds, target, *args, **kwargs):
        nonlocal calls, channels
        if preds.device.type != device or target.device != preds.device:
            raise ValueError("wrong ODAQ input device")
        if calls >= len(batches) or preds.shape != batches[calls] or target.shape != preds.shape:
            raise ValueError("unexpected ODAQ batch")
        if records is not None:
            fs = args[0] if args else kwargs.get("fs")
            if not args and "fs" not in kwargs:
                fs = inspect.signature(forward).parameters["fs"].default
            record = {
                "fs": fs, "dtype": str(preds.dtype),
                "preds": _stereo_hashes(preds), "target": _stereo_hashes(target),
            }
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
        if records is not None:
            record["distances"] = values.tolist()
            records.append(record)
        calls += 1
        channels += values.numel()
        return values

    with patch.object(functional, "zimtohrli", checked_forward):
        yield records
    if calls != len(batches) or channels != lanes_expected:
        raise ValueError("incomplete ODAQ forward coverage")
