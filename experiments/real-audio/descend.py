"""Waveform descent for the real-audio gradient protocol.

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

import torchzimtohrli
from torchzimtohrli import _api

RATE, SAMPLES, STEPS = 48000, 16384, 50
LEARNING_RATES = (1e-5, 3e-5, 1e-4, 3e-4)
SCORERS = ("2f released", "2f straight-through", "zimtohrli")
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
    """Collect the path from every Zimtohrli alignment that the scorer runs."""
    original, paths = _api.align, []

    def align(*args, **kwargs):
        path, lengths = original(*args, **kwargs)
        paths.append(path[0, : int(lengths[0])].clone())
        return path, lengths
    _api.align = align
    try:
        yield paths
    finally:
        _api.align = original


def spectral_loss(x, y):
    total = x.new_zeros(())
    for size in (256, 512, 1024, 2048):
        window = torch.hann_window(size, dtype=x.dtype)
        a, b = (torch.stft(v, size, size // 4, window=window, return_complex=True).abs() for v in (x, y))
        total = total + (a - b).norm() / b.norm() + ((a + 1e-5).log() - (b + 1e-5).log()).abs().mean()
    return total / 4


def two_f(x, y):
    return torch2fmodel.two_f_model_details(reference=y, degraded=x).raw


def zimt(x, y):
    return torchzimtohrli.zimtohrli(x.float(), y.float())


def scorer_loss(name, x, y):
    """Lower is better for every arm."""
    if name == "zimtohrli":
        return zimt(x, y)
    with straight_through(name.endswith("straight-through")):
        return -two_f(x, y)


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


def descend(arm, start, target, rate, steps=STEPS, sign=1.0):
    name = arm.removesuffix(" + spectral")
    combined = arm.endswith(" + spectral")
    x = start.clone().requires_grad_()
    optimizer = torch.optim.Adam([x], lr=rate)
    weight, zero, bad = None, 0, 0
    with recorded_paths() as paths:
        for _ in range(steps):
            parts = []
            if name != "spectral":
                parts.append(torch.autograd.grad(scorer_loss(name, x, target), x)[0])
            if combined or name == "spectral":
                parts.append(torch.autograd.grad(spectral_loss(x, target), x)[0])
            if combined and weight is None:
                weight = (parts[1].norm() / parts[0].norm()).item() if parts[0].any() else 0.0
            gradient = weight * parts[0] + parts[1] if combined else parts[0]
            if not gradient.isfinite().all():
                bad = 1
                break
            zero += not bool(gradient.any())
            x.grad = sign * gradient
            optimizer.step()
    changes = sum(not torch.equal(a, b) for a, b in itertools.pairwise(paths))
    if name == "zimtohrli" and not bad and len(paths) != steps:
        raise RuntimeError("missed an alignment")
    return x.detach(), {"zero": zero, "nonfinite": bad, "path changes": changes}


def outcome(x, start, y):
    with torch.no_grad():
        return {
            "snr gain dB": snr(x, y) - snr(start, y),
            "band error change dB": band_error(x, y) - band_error(start, y),
            "2f change": (two_f(x, y) - two_f(start, y)).item(),
            "zimtohrli change": (zimt(x, y) - zimt(start, y)).item(),
        }


def damage(y, seed):
    noise = torch.randn(y.shape, generator=torch.Generator().manual_seed(seed), dtype=y.dtype)
    peak = y.abs().max()
    return {
        "attenuation 6 dB": y * 10 ** (-6 / 20),
        "noise 20 dB": y + noise * y.norm() / noise.norm() * 0.1,
        "clipping 30%": y.clamp(-0.3 * peak, 0.3 * peak),
    }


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


def orientation(name, source, cents, level):
    """Does the scorer point from a shifted excerpt back toward the original?"""
    target = moved(source, torch.tensor(0.0, dtype=torch.float64), 0.0)
    at = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (cents, level)]
    near = scorer_loss(name, moved(source, *at), target)
    slopes = torch.autograd.grad(near, at)
    out = {key: bool(slope * value > 0) for key, slope, value in zip(("pitch", "level"), slopes, (cents, level), strict=True)}
    with torch.no_grad():
        for axis, sizes in (("pitch", (30, 600)), ("level", (2, 10))):
            for size in sizes:
                step = [v.detach().clone() for v in at]
                step[axis == "level"] += math.copysign(size, cents if axis == "pitch" else level)
                out[f"{axis} {size}"] = bool(near < scorer_loss(name, moved(source, *step), target))
    return out


def synthetic(seed, samples=SAMPLES):
    noise = torch.randn(samples + 7, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    t = torch.arange(samples, dtype=torch.float64) / RATE
    x = noise.unfold(0, 8, 1).mean(-1) * (0.6 + 0.4 * torch.sin(2 * math.pi * 4 * t))
    return (x / x.abs().max() * 0.25 * 32768).round() / 32768


def controls():
    y = synthetic(1)
    source = synthetic(2, 3 * SAMPLES)
    zero = torch.tensor(0.0, dtype=torch.float64)
    assert torch.allclose(moved(source, zero, 0.0), source[SAMPLES : 2 * SAMPLES], rtol=0, atol=1e-12)
    tone = torch.cos(2 * math.pi * 1000 * (torch.arange(3 * SAMPLES, dtype=torch.float64) - 3 * SAMPLES // 2) / RATE)
    octave_up = torch.cos(2 * math.pi * 2000 * (torch.arange(SAMPLES, dtype=torch.float64) - SAMPLES // 2) / RATE)
    assert (moved(tone, zero + 1200, 0.0) - octave_up).abs().max() < 1e-2
    assert snr(y, y) == math.inf and band_error(y, y) == 0 and band_error(damage(y, 101)["noise 20 dB"], y) > 0
    x = damage(y, 101)["noise 20 dB"]
    with torch.no_grad(), straight_through(True):
        surrogate = two_f(x, y)
    assert torch.equal(surrogate, two_f(x, y)), "the surrogate changed the score"
    toward, away = (outcome(descend("spectral", x, y, 3e-5, sign=sign)[0], x, y)["snr gain dB"] for sign in (1.0, -1.0))
    assert toward > 0 > away, (toward, away)
    print("controls pass", json.dumps({"toward dB": toward, "away dB": away}), flush=True)


def timing(arm, steps=10):
    y = synthetic(1)
    x = damage(y, 101)["attenuation 6 dB"]
    descend(arm, x, y, 1e-4, steps=1)
    begin = time.perf_counter()
    _, faults = descend(arm, x, y, 1e-4, steps=steps)
    each = (time.perf_counter() - begin) / steps
    record = {"arm": arm, "seconds per step": each, **faults}
    if arm in SCORERS:
        begin = time.perf_counter()
        orientation(arm, synthetic(2, 3 * SAMPLES), 100.0, -6.0)
        record["seconds per orientation"] = time.perf_counter() - begin
    print("timing", json.dumps(record), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    controls() if sys.argv[1] == "controls" else timing(ARMS[int(sys.argv[2])])
