"""Waveform descent for the real-audio gradient protocols.

https://github.com/turian/torchzimtohrli/issues/426#issuecomment-8001067130
"""

import contextlib
import itertools
import json
import math
import sys
import time

import torch
import torch2fmodel
from stage import CONTEXT, HALF, SAMPLES

import torchzimtohrli
from torchzimtohrli import _api

RATE, STEPS = 48000, 50
# The 2f package rejects its own nonfinite arithmetic with the first, Zimtohrli with the second.
REJECTED = (ValueError, FloatingPointError)
LEARNING_RATES = (1e-5, 3e-5, 1e-4, 3e-4)
SCORERS = ("2f released", "2f straight-through", "zimtohrli")
SYNTHETIC = ("attenuation 6 dB", "noise 20 dB", "clipping 30%")
ARMS = ("spectral", *SCORERS, *(f"{name} + spectral" for name in SCORERS))


@contextlib.contextmanager
def straight_through(enabled):
    """Pass gradients through the level truncation without changing any value."""
    original = torch.trunc
    if enabled:
        def surrogate(v):
            return v + (original(v) - v).detach()
        torch.trunc = surrogate
    try:
        yield
    finally:
        torch.trunc = original


@contextlib.contextmanager
def recorded_paths():
    """Collect the path of every clip from each Zimtohrli alignment that the scorer runs."""
    original, paths = _api.align, []

    def align(*args, **kwargs):
        path, lengths = original(*args, **kwargs)
        paths.append([lane[:n].clone() for lane, n in zip(path, lengths.tolist(), strict=True)])
        return path, lengths
    _api.align = align
    try:
        yield paths
    finally:
        _api.align = original


def spectral_loss(x, y):
    total = x.new_zeros(x.shape[:-1])
    for size in (256, 512, 1024, 2048):
        window = torch.hann_window(size, dtype=x.dtype, device=x.device)
        a, b = (torch.stft(v, size, size // 4, window=window, return_complex=True).abs() for v in (x, y))
        total = total + (a - b).norm(dim=(-2, -1)) / b.norm(dim=(-2, -1)) + ((a + 1e-5).log() - (b + 1e-5).log()).abs().mean((-2, -1))
    return total / 4


def two_f(x, y, context):
    """Score the excerpts after the same original context, so that modulation can count."""
    return torch2fmodel.two_f_model_details(reference=torch.cat((context, y), -1), degraded=torch.cat((context, x), -1)).raw


def zimt(x, y):
    return torchzimtohrli.zimtohrli(x.float(), y.float())


def scorer_loss(name, x, y, context):
    """Lower is better for every arm. The waveform arm is a control, because its loss is the error that SNR measures."""
    if name == "waveform":
        return (x - y).square().sum(-1)
    if name == "spectral":
        return spectral_loss(x, y)
    if name == "zimtohrli":
        return zimt(x, y)
    with straight_through(name.endswith("straight-through")):
        return -two_f(x, y, context)


def snr(x, y):
    return (10 * torch.log10(y.square().sum() / (x - y).square().sum())).item()


def band_error(x, y):
    """Mean absolute log power difference over 40 ERB-spaced bands, in dB."""
    def erb(f):
        return 21.4 * torch.log10(1 + 0.00437 * f)
    size = 1024
    hz = torch.fft.rfftfreq(size, 1 / RATE).double()
    edges = torch.linspace(0, erb(torch.tensor(20000.0)).item(), 41, dtype=torch.float64)
    index = torch.bucketize(erb(hz), edges[1:-1])
    keep = (hz > 0) & (hz <= 20000)
    window = torch.hann_window(size, dtype=torch.float64)
    levels = []
    for v in (x, y):
        power = torch.stft(v, size, size // 4, window=window, return_complex=True).abs().square()
        bands = power.new_zeros(40, power.shape[1]).index_add_(0, index[keep], power[keep])
        levels.append(10 * torch.log10(bands[torch.bincount(index[keep], minlength=40) > 0] + 1e-8))
    return (levels[0] - levels[1]).abs().mean().item()


def descend(arm, start, target, context, rate, steps=STEPS, sign=1.0):
    """Take Adam steps inside [-1, 1]. Stop at the last good audio if a score or gradient is not finite.

    In a [clips, samples] batch each clip takes its own steps, and we return one record per clip.
    """
    if start.ndim == 1:
        x, (faults,) = descend(arm, start[None], target[None], context[None], rate, steps, sign)
        return x[0], faults
    name = arm.removesuffix(" + spectral")
    combined = arm.endswith(" + spectral")
    x = start.clone().requires_grad_()
    good = start
    optimizer = torch.optim.Adam([x], lr=rate)
    weight, bad, zero, trace = None, 0, 0, []
    with recorded_paths() as paths:
        for _ in range(steps):
            try:
                loss = scorer_loss(name, x, target, context)
                parts = [torch.autograd.grad(loss.sum(), x)[0]]
            except REJECTED:
                # The input is finite and in range, so the scorer rejected its own arithmetic.
                bad = 1
                break
            if combined:
                parts.append(torch.autograd.grad(spectral_loss(x, target).sum(), x)[0])
                if weight is None:
                    own, other = (p.norm(dim=-1, keepdim=True) for p in parts)
                    weight = torch.where(own > 0, other / own, 0.0)
            gradient = weight * parts[0] + parts[1] if combined else parts[0]
            if not gradient.isfinite().all():
                bad = 1
                break
            zero = zero + ~parts[0].any(-1)
            good = x.detach().clone()
            trace.append((loss.detach(), (good - target).square().sum(-1)))
            x.grad = sign * gradient
            optimizer.step()
            with torch.no_grad():
                x.clamp_(-1, 1)
        else:
            good = x.detach()
    if bad and len(start) > 1:
        # One clip failed. Run each alone, so that the others are not cut short.
        alone = [descend(arm, *clip, rate, steps, sign) for clip in zip(start, target, context, strict=True)]
        return torch.stack([x for x, _ in alone]), [faults for _, faults in alone]
    if name == "zimtohrli" and not bad and len(paths) != steps:
        raise RuntimeError("missed an alignment")
    # A step goes wrong when the arm's own score improves while the waveform error grows.
    wrong = sum((b[0] < a[0]) & (b[1] > a[1]) for a, b in itertools.pairwise(trace)) if len(trace) > 1 else torch.zeros(len(start))
    zero = zero.tolist() if trace else [0] * len(start)
    return good, [{"zero": zero[i], "nonfinite": bad, "wrong steps": int(wrong[i]), "steps compared": max(len(trace) - 1, 0),
                   "path changes": sum(not torch.equal(a[i], b[i]) for a, b in itertools.pairwise(paths))}
                  for i in range(len(start))]


def outcome(x, start, y, context):
    """Score one clip, or each clip of a [clips, samples] batch."""
    if x.ndim == 1:
        return outcome(x[None], start[None], y[None], context[None])[0]

    def change(score, *clips):
        try:
            a, b, *rest = clips
            return (score(a, *rest) - score(b, *rest)).tolist()
        except REJECTED:
            if len(clips[0]) == 1:
                return [math.nan]
            return [change(score, *(c[i : i + 1] for c in clips))[0] for i in range(len(clips[0]))]
    with torch.no_grad():
        moves = change(two_f, x, start, y, context), change(zimt, x, start, y)
    # The two measures always run on the CPU, whatever ran the descent.
    return [{"snr gain dB": snr(a, c) - snr(b, c), "band error change dB": band_error(a, c) - band_error(b, c),
             "2f change": two, "zimtohrli change": zi}
            for a, b, c, two, zi in zip(x.cpu(), start.cpu(), y.cpu(), *moves, strict=True)]


def damage(y, seed):
    noise = torch.randn(y.shape, generator=torch.Generator().manual_seed(seed), dtype=y.dtype)
    peak = y.abs().max()
    return dict(zip(SYNTHETIC, (
        y * 10 ** (-6 / 20),
        (y + noise * y.norm() / noise.norm() * 0.1).clamp(-1, 1),
        y.clamp(-0.3 * peak, 0.3 * peak),
    ), strict=True))


def moved(source, cents, level):
    """Return the middle SAMPLES of source, played faster by cents and louder by level dB.

    This shifts pitch and tempo together. Zero cents returns the original samples.
    """
    ratio = 2 ** (cents / 1200)
    steps = torch.arange(SAMPLES, dtype=torch.float64) - SAMPLES // 2
    position = len(source) // 2 + steps * ratio
    index = position.detach().floor().long()[:, None] + torch.arange(-31, 33)
    offset = position[:, None] - index
    cutoff = (1 / ratio).clamp(max=1)
    window = torch.cos(math.pi * offset / 66).square()
    return (source[index] * cutoff * torch.sinc(cutoff * offset) * window).sum(-1) * 10 ** (level / 20)


def orientation(name, source, context, cents, level, loss=scorer_loss):
    """Does the scorer point from a shifted excerpt back toward the original?

    Return 1 for right, -1 for wrong, 0 for a tie and None for a rejected score. We raise the level only if no
    shifted excerpt would leave [-1, 1], and otherwise lower it. Any rest is clipped.
    """
    zero = torch.tensor(0.0, dtype=torch.float64)
    target = moved(source, zero, 0.0)
    with torch.no_grad():
        def peak(c, db):
            return moved(source, zero + c, db).abs().max().item()
        fits = max(peak(cents, level + 10), *(peak(cents + math.copysign(c, cents), level) for c in (30, 600))) <= 1
    level = level if fits else -level

    def score(c, db):
        return loss(name, moved(source, c, db).clamp(-1, 1), target, context)

    at = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (cents, level)]

    def sign(value):
        return int(torch.sign(value)) if value.isfinite() else None

    try:
        near = score(*at)
        slopes = torch.autograd.grad(near, at)
    except REJECTED:
        return {"raised": fits, "right": dict.fromkeys(("pitch", "level", "pitch 30", "pitch 600", "level 2", "level 10"))}
    out = {key: sign(slope * value) for key, slope, value in zip(("pitch", "level"), slopes, (cents, level), strict=True)}
    with torch.no_grad():
        for axis, sizes in (("pitch", (30, 600)), ("level", (2, 10))):
            for size in sizes:
                step = [v.detach().clone() for v in at]
                step[axis == "level"] += math.copysign(size, cents if axis == "pitch" else level)
                try:
                    out[f"{axis} {size}"] = sign(score(*step) - near)
                except REJECTED:
                    out[f"{axis} {size}"] = None
    return {"raised": fits, "right": out}


def synthetic(seed, samples=SAMPLES):
    noise = torch.randn(samples + 7, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    t = torch.arange(samples, dtype=torch.float64) / RATE
    x = noise.unfold(0, 8, 1).mean(-1) * (0.6 + 0.4 * torch.sin(2 * math.pi * 4 * t))
    return (x / x.abs().max() * 0.25 * 32768).round() / 32768


def controls():
    y, source, context = synthetic(1), synthetic(2, 2 * HALF), synthetic(3, CONTEXT)
    zero = torch.tensor(0.0, dtype=torch.float64)
    middle = slice(HALF - SAMPLES // 2, HALF + SAMPLES // 2)
    assert torch.allclose(moved(source, zero, 0.0), source[middle], rtol=0, atol=1e-12)
    tone = torch.cos(2 * math.pi * 1000 * (torch.arange(2 * HALF, dtype=torch.float64) - HALF) / RATE)
    octave_up = torch.cos(2 * math.pi * 2000 * (torch.arange(SAMPLES, dtype=torch.float64) - SAMPLES // 2) / RATE)
    assert (moved(tone, zero + 1200, 0.0) - octave_up).abs().max() < 1e-2
    x = damage(y, 101)["noise 20 dB"]
    assert snr(y, y) == math.inf and band_error(y, y) == 0 and band_error(x, y) > 0

    # Modulation must count, and only with the context.
    wave = [torch.cat((context, v)) for v in (y, x)]
    long, short = (torch2fmodel.two_f_model_details(reference=a, degraded=b) for a, b in (wave, (y, x)))
    assert float(long.avg_mod_diff_1b) > 0 and float(short.avg_mod_diff_1b) == 0 and int(long.active_frames) > 24

    # The training aid must change the gradient and leave the score alone.
    grads = {}
    for name in SCORERS[:2]:
        v = x.clone().requires_grad_()
        value = scorer_loss(name, v, y, context)
        grads[name] = value.detach(), torch.autograd.grad(value, v)[0]
    released, aid = grads.values()
    assert torch.equal(released[0], aid[0]) and not torch.equal(released[1], aid[1])

    # A reversed gradient must lose SNR. Small steps must improve each arm's own score.
    toward, away = (outcome(descend("spectral", x, y, context, 3e-5, sign=sign)[0], x, y, context)["snr gain dB"] for sign in (1.0, -1.0))
    assert toward > 0 > away, (toward, away)
    for name, steps, better in (("2f straight-through", 5, lambda r: r["2f change"] > 0), ("zimtohrli", 3, lambda r: r["zimtohrli change"] < 0)):
        for sign in (1.0, -1.0):
            moves = outcome(descend(name, x, y, context, 1e-5, steps=steps, sign=sign)[0], x, y, context)
            assert better(moves) == (sign > 0), (name, sign, moves)

    # Audio at full scale stays in range, and a rejected score counts as a failure.
    loud = (y / y.abs().max()).clamp(-1, 1)
    assert descend("spectral", damage(loud, 5)["noise 20 dB"], loud, context, 3e-4, steps=5)[0].abs().max() <= 1
    original = globals()["zimt"]

    def reject(*_):
        raise FloatingPointError("nonfinite")
    globals()["zimt"] = reject
    try:
        kept, faults = descend("zimtohrli", x, y, context, 1e-5)
        assert faults["nonfinite"] == 1 and torch.equal(kept, x)
        assert math.isnan(outcome(x, x, y, context)["zimtohrli change"])
        assert set(orientation("zimtohrli", source, context, 100.0, 6.0)["right"].values()) == {None}
    finally:
        globals()["zimt"] = original

    # Measures that know pitch or level must point the right way, and their negatives the wrong way.
    def height(v):
        power = torch.fft.rfft(v * torch.hann_window(SAMPLES, dtype=v.dtype)).abs().square()
        return (power * torch.arange(len(power))).sum() / power.sum()
    ideal = {"pitch": lambda a, b: (height(a) / height(b)).log().abs(), "level": lambda a, b: (a.norm() / b.norm()).log().abs()}
    for axis, measure in ideal.items():
        for sign in (1, -1):
            for cents in (100.0, -100.0):
                for gain, raised in ((0.05, True), (0.5, False)):
                    got = orientation("ideal", gain * tone, context, cents, 6.0, loss=lambda _n, a, b, _c, m=measure, s=sign: s * m(a, b))
                    assert got["raised"] == raised
                    assert {v for k, v in got["right"].items() if k.startswith(axis)} == {sign}, (axis, sign, got)
    print("controls pass", json.dumps({"toward dB": toward, "away dB": away}), flush=True)


def timing(arm, steps=10):
    y, context = synthetic(1), synthetic(3, CONTEXT)
    x = damage(y, 101)["attenuation 6 dB"]
    descend(arm, x, y, context, 1e-4, steps=1)
    begin = time.perf_counter()
    _, faults = descend(arm, x, y, context, 1e-4, steps=steps)
    record = {"arm": arm, "seconds per step": (time.perf_counter() - begin) / steps, **faults}
    if arm in SCORERS:
        begin = time.perf_counter()
        orientation(arm, synthetic(2, 2 * HALF), context, 100.0, 6.0)
        record["seconds per orientation"] = time.perf_counter() - begin
    print("timing", json.dumps(record), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    controls() if sys.argv[1] == "controls" else timing(ARMS[int(sys.argv[2])])
