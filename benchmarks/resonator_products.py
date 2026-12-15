# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from google/zimtohrli bca3c9c, cpp/zimt/zimtohrli.h, Resonator::Update.
"""Group only the two independent products in the installed resonator.

We time resident, eager state traces, including both output stacks. A single
foreach call need not launch a single kernel. This private Torch operation is
experimental. We make no claim about FIR, filterbank or scoring throughput.
"""

import argparse
import json
import math
import time

import torch

from torchzimtohrli._resonator import _MUL0, _MUL1, _resonate


def paired(excitation, x, y):
    multipliers = (_MUL0, _MUL1)
    for u in excitation.unbind(1):
        ax, by = torch._foreach_mul((x, y), multipliers)
        x = ax + by + u
        y = y + x
        yield x, y


def trace(step, excitation, cut=None):
    """Post-update [sample, accumulator, lane] words. Each row feeds the next."""
    x, y = (excitation.new_zeros((excitation.size(0),)) for _ in range(2))
    chunks = (excitation,) if cut is None else (excitation[:, :cut], excitation[:, cut:])
    xs, ys = [], []
    for chunk in chunks:
        for x, y in step(chunk, x, y):
            xs.append(x)
            ys.append(y)
    return torch.stack((torch.stack(xs), torch.stack(ys)), dim=1)


def check_states(expected, actual):
    if (expected.shape != actual.shape or expected.device != actual.device
            or expected.dtype != torch.float32 or actual.dtype != torch.float32):
        raise ValueError("resonator trace layout changed")
    changed = expected.view(torch.int32) != actual.view(torch.int32)
    bad = (changed | ~expected.isfinite()).nonzero()
    if len(bad):
        sample, field, lane = bad[0].tolist()
        raise ValueError(f"invalid acc{field} at sample {sample}, lane {lane}")


@torch.inference_mode()
def trial(device):
    # One default chunk of FIR operands at the combined width of 16 stereo pairs.
    # Values are exact dyadic fractions. No waveforms are scored.
    codes = torch.arange(64 * 2048, device=device).reshape(64, 2048)
    excitation = (codes % 257 - 128).float() / 4096
    expected = trace(_resonate, excitation)
    check_states(expected, trace(paired, excitation, cut=563))
    methods = (("direct", _resonate), ("paired", paired))
    records = {name: [] for name, _ in methods}
    for index in range(5):  # First pair is warmup, then balance order.
        order = reversed(methods) if index % 2 else methods
        for name, step in order:
            if excitation.is_cuda:
                torch.cuda.synchronize()
                baseline = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = trace(step, excitation)
            if excitation.is_cuda:
                torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() - baseline if excitation.is_cuda else None
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("invalid resonator timing")
            check_states(expected, result)
            records[name].append(dict(seconds=seconds, extra_peak_allocated_bytes=peak))
            del result
    return dict(
        device=device, torch=torch.__version__, threads=torch.get_num_threads(),
        gpu=torch.cuda.get_device_name() if excitation.is_cuda else None,
        shape=list(excitation.shape), state_words=expected.numel(), agreement="EXACT",
        warmup={name: rows.pop(0) for name, rows in records.items()}, trials=records,
        status="MEASURED", speedup="BLOCKED",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.exit(2, "BLOCKED: CUDA unavailable\n")
    try:
        print(json.dumps(trial(args.device), allow_nan=False))
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f"FAIL: {exc}\n")
