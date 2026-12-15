# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from google/zimtohrli bca3c9c, cpp/zimt/zimtohrli.cc.
# We reformulate the three accumulator updates as bounded prefix sums.
"""Compare filterbank loops on an aligned excerpt of a staged ODAQ pair."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

from benchmarks import measure, odaq
from torchzimtohrli import _filterbank as bank
from torchzimtohrli._resonator import drive


def original(chunk, state, coeff):
    """Frozen _process from 28d4adf, before moving work out of the sample loop."""
    phase, first, second, third, current, pending, offset = state
    decay, gain, cosine, negative_sine, weight, complement = coeff
    frames = []
    for sample in chunk.unbind(dim=1):
        # Only the *decayed* old first accumulator feeds the second. Inject
        # the current drive after both downstream accumulators have advanced.
        decayed = first * decay
        second = torch.addcmul(decayed, second, decay)
        third = torch.addcmul(second, third, decay)
        first = torch.addcmul(decayed, phase, sample[:, None])

        real, imag = phase.unbind()
        new_real = torch.addcmul(-negative_sine * imag, cosine, real)
        new_imag = torch.addcmul(negative_sine * real, cosine, imag)
        phase = torch.stack((new_real, new_imag))

        x, y = third.unbind()
        energy = torch.addcmul(y * y, x, x)
        current = torch.addcmul(current, weight[offset], energy)
        pending = torch.addcmul(pending, complement[offset], energy)
        offset += 1
        if offset == 564:
            frames.append(current)
            current, pending = pending, torch.zeros_like(pending)
            offset = 0
            norm = torch.addcmul(new_imag * new_imag, new_real, new_real).sqrt()
            phase = phase * (gain / norm)

    return frames, bank._State(phase, first, second, third, current, pending, offset)


def blocked(samples, state, coeff, *, inject_early=False):
    """Carry an unflushed state across blocks of at most 16 drive samples."""
    frames = []
    rotation = torch.complex(coeff.cosine, coeff.negative_sine)
    phase, first, second, third, current, pending, offset = state
    start = 0
    while start < samples.size(1):
        n = min(16, 564 - offset, samples.size(1) - start)
        steps = torch.cat((torch.complex(*phase.unbind()), rotation.expand(n, -1)))
        # Position zero is the incoming phasor. Position n is the next carry.
        phases = torch.view_as_real(steps.cumprod(0)).movedim(-1, 1).unsqueeze(2)
        phase = phases[-1]
        powers = coeff.decay.expand(n, -1).cumprod(0)[:, None, None, :]
        x = samples[:, start : start + n].T[:, None, :, None]
        injections = phases[:-1] * x / powers
        # Divide the state at step j by w**j to remove the decay. Only the
        # previous first accumulator contributes to the next second one.
        a = torch.cat((first[None], injections)).cumsum(0)
        b = second + (a[1:] if inject_early else a[:-1]).cumsum(0)
        c = third + b.cumsum(0)
        first, second, third = (v[-1] * powers[-1] for v in (a, b, c))

        energy = (c * powers).square().sum(1)
        end = offset + n
        current = current + (energy * coeff.weight[offset:end, None, None]).sum(0)
        pending = pending + (energy * coeff.complement[offset:end, None, None]).sum(0)
        start += n
        offset = end
        if offset == 564:
            frames.append(current)
            current, pending = pending, torch.zeros_like(pending)
            phase = phase * (coeff.gain / phase.square().sum(0).sqrt())
            offset = 0
    return frames, bank._State(phase, first, second, third, current, pending, offset)


def replay(process, samples, coeff, cuts=(), *, carries=None):
    """Return frame-major energies and the state just before the one final flush."""
    state = bank._initial_state(samples, coeff)
    frames, start = [], 0
    for stop in (*cuts, samples.size(1)):
        if not start < stop <= samples.size(1):
            raise ValueError("cuts must be strictly increasing interior sample indices")
        emitted, state = process(samples[:, start:stop], state, coeff)
        frames.extend(emitted)
        if len(frames) != stop // 564 or state.offset != stop % 564:
            raise ValueError("incorrect frame count or phase of the overlap window")
        if carries is not None:
            carries.append(state)
        start = stop
    return torch.stack(frames + bank._flush(state)), state


def difference(left, right):
    if left.shape != right.shape or left.dtype != torch.float32 or right.dtype != left.dtype:
        raise ValueError("mismatched binary32 operands")
    a, b = left.cpu().contiguous(), right.cpu().contiguous()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise FloatingPointError("nonfinite recurrence operand")
    indices = (a.view(torch.int32) != b.view(torch.int32)).nonzero()
    first = None
    if len(indices):
        i = tuple(indices[0].tolist())
        first = {"index": i, "words": [
            f"{v.view(torch.int32)[i].item() & 0xffffffff:08x}" for v in (a, b)
        ]}
    return {"changed": len(indices), "count": a.numel(), "first": first,
            "max_abs": (a.double() - b.double()).abs().amax().item()}


def _carry_drift(state, carry):
    if state.offset != carry.offset:
        raise ValueError("carry offset mismatch")
    return {key: difference(getattr(state, key), getattr(carry, key)) for key in state._fields[:-1]}


def compare(left, right):
    frames, state = left
    other, carry = right
    return {"frames": difference(frames, other), **_carry_drift(state, carry)}


def _hash(tensor):
    return hashlib.sha256(tensor.cpu().numpy().astype("<f4", copy=False).tobytes()).hexdigest()


def _require_exact(exact, label):
    for field, drift in exact.items():
        if drift["changed"]:
            raise measure.InvalidMeasurement(f"{label} changed {field}: {drift['first']}")
    return exact


def check_direct(baseline, current):
    """Require every binary32 output and carry word to survive the loop change."""
    return _require_exact(compare(baseline, current), "direct recurrence")


def checkpoint_drift(samples, coeff, direct, candidate):
    """Observe existing block ends without changing any prefix-sum grouping."""
    # A 564-sample window ends in a four-sample block. The next group of
    # sixteen starts at the new window, even if the input is contiguous.
    cuts = tuple(n for n in (16, 560, 564, 580, 1124, 1128) if n < samples.size(1))
    before, after, prototype = [], [], []
    frozen = replay(original, samples, coeff, cuts, carries=before)
    current = replay(bank._process, samples, coeff, cuts, carries=after)
    grouped = replay(blocked, samples, coeff, cuts, carries=prototype)
    report = []
    for stop, ref, actual, trial_state in zip(
        (*cuts, samples.size(1)), before, after, prototype, strict=True
    ):
        _require_exact(_carry_drift(ref, actual), f"after {stop} samples direct recurrence")
        report.append({
            "samples": stop, "offset": actual.offset,
            "direct_vs_blocked": _carry_drift(actual, trial_state),
        })
    # Also require every emitted frame and final carry to survive observation.
    _require_exact(compare(direct, frozen), "observed original")
    _require_exact(compare(direct, current), "observed direct")
    _require_exact(compare(candidate, grouped), "observed blocked")
    return report


@torch.inference_mode()
def trial(samples, coeff):
    """One warmup and three resident forward calls per implementation."""
    timings, outputs = {}, {}
    device = samples.device.type
    chunks = tuple(range(564, samples.size(1), 564))
    for name, process in (("direct", bank._process), ("original", original), ("blocked", blocked)):
        elapsed = []
        for _ in range(4):
            measure.synchronize(device)
            if samples.is_cuda:
                baseline = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = replay(process, samples, coeff, chunks)
            measure.synchronize(device)
            elapsed.append(time.perf_counter() - start)
            if len(elapsed) == 1:
                initial = result
            elif any(r["changed"] for r in compare(initial, result).values()):
                raise measure.InvalidMeasurement(f"{name} recurrence changed on repeat")
            del result
        timings[name] = {"warmup_s": elapsed[0], "samples_s": elapsed[1:]}
        if samples.is_cuda:
            timings[name]["last_extra_peak_bytes"] = torch.cuda.max_memory_allocated() - baseline
        outputs[name] = initial
    exact = check_direct(outputs["original"], outputs["direct"])
    cuts = (1, 31, 563, 565, 1127)
    split = replay(blocked, samples, coeff, cuts)
    return {
        "timings": timings, "cuts": cuts, "timed_cuts": chunks, "original_vs_direct": exact,
        "checkpoints": checkpoint_drift(samples, coeff, outputs["direct"], outputs["blocked"]),
        "direct_vs_blocked": compare(outputs["direct"], outputs["blocked"]),
        "blocked_vs_split": compare(outputs["blocked"], split), "drive_sha256": _hash(samples),
        "coefficient_sha256": {name: _hash(t) for name, t in coeff._asdict().items()},
    }


def excerpt(stage, manifest_sha256):
    pair = odaq.inventory(stage, manifest_sha256)[0]
    if sys.byteorder != "little" or pair["samples_per_channel"] < 48_000 + 1160:
        raise ValueError("unsupported PCM or excerpt length")
    parts = []
    for role in ("reference", "estimate"):
        raw = odaq._pcm(stage, pair, role, 1, "recurrence")
        pcm = torch.frombuffer(bytearray(raw), dtype=torch.float32).view(2, -1)
        if not (pcm.abs() <= 1).all():
            raise odaq._Blocked(f"invalid {role} PCM")
        parts.append(pcm[:, 48_000 : 48_000 + 1160])
    # Preserve all 31 real lookahead samples for the last tested drive word.
    return drive(torch.cat(parts))[:, :1129].contiguous()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("manifest_sha256")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.exit(2, "BLOCKED: CUDA unavailable\n")
    try:
        samples = excerpt(args.stage, args.manifest_sha256).to(args.device)
    except odaq._Blocked as error:
        parser.exit(2, f"BLOCKED: {error}\n")
    except (OSError, ValueError):
        parser.exit(2, "BLOCKED: could not verify the staged ODAQ excerpt\n")
    try:
        report = trial(samples, bank._coefficients(samples.device))
    except (ValueError, FloatingPointError) as error:
        parser.exit(1, f"FAIL: {error}\n")
    report.update(
        schema="recurrence-v1", manifest_sha256=args.manifest_sha256, row=1,
        start_sample=48_000, shape=list(samples.shape), torch=torch.__version__,
        device=torch.cuda.get_device_name() if samples.is_cuda else "cpu",
        cpu_dispatch=torch.backends.cpu.get_cpu_capability(), threads=torch.get_num_threads(),
        scorer_sha256=measure.scorer_digest(Path(bank.__file__).parent),
        probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        speedup="UNMEASURED", native_agreement="UNMEASURED",
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
