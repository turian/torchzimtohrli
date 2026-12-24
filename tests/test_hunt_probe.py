"""Temporary probe, not for merging: installed scorer against pinned Google on wide inputs."""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/pyohrli_fuzz"))
import fuzz_driver as fd  # noqa: E402
import modal_fuzz as build  # noqa: E402
import torchzimtohrli  # noqa: E402
from torchzimtohrli._perceptual import spectrogram_steps  # noqa: E402

G = ROOT / "tools/hunt_vendor/zimtohrli"
HOP = 564
FAR = 2.0**-21


def compile_worker(out):
    flags = ["g++", "-std=c++17", *build.PYOHRLI_CXXFLAGS.split(), f"-I{G}/cpp", f"-I{G}/third_party/highway"]
    sources = [G / s for s in build.GOOGLE_CPP_SOURCES] + [ROOT / "tools/pyohrli_fuzz/worker.cc"]
    jobs = [(s, out / f"{s.stem}.o") for s in sources]
    running = [subprocess.Popen([*flags, "-c", str(s), "-o", str(o)]) for s, o in jobs]
    assert all(p.wait() == 0 for p in running)
    subprocess.run([*flags, *(str(o) for _, o in jobs), "-o", str(out / "worker")], check=True)
    return out / "worker"


def signal(kind, n, rng):
    t = np.arange(n)
    noise = rng.uniform(-1, 1, n)
    if kind == 0:
        return noise
    if kind == 1:
        return np.sin(t * rng.uniform(0.001, 3.14)) * 2.0 ** -rng.integers(0, 16)
    if kind == 2:
        return np.sin(t * t * rng.uniform(0.2, 3) / (2 * max(n, 1)))
    if kind == 3:  # sparse loud bursts in silence or near silence
        x = noise * rng.choice([0.0, 2.0**-30, 2.0**-12])
        for _ in range(int(rng.integers(1, 6))):
            i = int(rng.integers(n))
            x[i : i + int(rng.integers(1, 2000))] = noise[i : i + 1] if rng.random() < 0.3 else 1.0
        return x
    if kind == 4:  # a few repeated blocks, for ties
        width = int(rng.choice([HOP, HOP * 2, HOP // 2]))
        bank = np.stack((noise[:width] if n >= width else rng.uniform(-1, 1, width), np.zeros(width)))
        return bank[rng.integers(2, size=n // width + 1)].ravel()[:n]
    if kind == 5:  # DC, alternating, or square
        c = int(rng.integers(3))
        return [np.full(n, rng.uniform(-1, 1)), np.where(t % 2, 1.0, -1.0), np.sign(np.sin(t * rng.uniform(0.01, 1)))][c]
    if kind == 6:  # decaying level across the clip
        return noise * np.exp(-t / max(n, 1) * rng.uniform(2, 60))
    return noise * 2.0 ** -int(rng.choice([1, 6, 12, 20, 40, 126, 149]))


def pair(n, rng):
    a = signal(int(rng.integers(8)), n, rng)
    c = int(rng.integers(7))
    if c == 0:
        b = signal(int(rng.integers(8)), n, rng)
    elif c == 1:  # shift, so the path warps
        b = np.roll(a, int(rng.integers(1, max(2, n))))
    elif c == 2:  # stretch
        b = np.interp(np.arange(n) * rng.uniform(0.5, 1.5), np.arange(n), a)
    elif c == 3:
        b = a + rng.normal(0, 2.0 ** -rng.integers(2, 24), n)
    elif c == 4:
        b = a * 2.0 ** -int(rng.integers(1, 40))
    elif c == 5:
        b = a[::-1].copy()
    else:  # tied clicks then loud clicks
        a, b = np.zeros(n), np.zeros(n)
        for x in (a, b):
            for i in range(0, n, HOP):
                if rng.random() < 0.5:
                    x[i] = 2.0**-10 if i < n // 2 else 1.0
    return [np.ascontiguousarray(np.clip(x, -1, 1), dtype=np.float32) for x in (a, b)]


class Tally:
    def __init__(self):
        self.count = self.inexact = 0
        self.worst = 0.0
        self.case = None
        self.far = []

    def add(self, got, want, case):
        self.count += 1
        self.inexact += got != want
        difference = abs(got - want)
        if not difference <= self.worst:
            self.worst, self.case = difference, case
        if not difference <= FAR:
            self.far.append((case, got, want))

    def line(self, name):
        print(f"HUNT {name}: {self.count} channels, {self.inexact} inexact, worst {self.worst * 2**24:.1f}"
              f" x 2^-24 at {self.case}, far {len(self.far)} {self.far[:5]}", flush=True)


def test_hunt(tmp_path):
    worker_bin = compile_worker(tmp_path)
    with fd.PersistentPyohrliWorker([str(worker_bin)], eval_timeout_s=600) as worker:

        def google(a, b):
            return fd._eval_cpp_channel(worker, tmp_path, a, b).distance

        def batch(name, n, lanes, seed, tally, threads=1):
            rng = np.random.default_rng([seed, n])
            pairs = [pair(n, rng) for _ in range(lanes)]
            channels = 2 if lanes % 2 == 0 else 1
            a, b = (torch.from_numpy(np.stack([p[i] for p in pairs])).view(lanes // channels, channels, n)
                    for i in (0, 1))
            torch.set_num_threads(threads)
            got = torchzimtohrli.zimtohrli(b, a).flatten().tolist()
            for lane, value in enumerate(got):
                tally.add(value, google(*pairs[lane]), (name, n, lane, seed))
            return a, b, got

        rng = np.random.default_rng(421)
        start = time.monotonic()

        short = Tally()
        for n in [*range(1, 70), *(HOP * k + d for k in range(1, 9) for d in (-1, 0, 1)),
                  *rng.integers(70, 8 * HOP, 150).tolist()]:
            batch("short", int(n), 64, 1, short)
        short.line("under 9 frames")

        medium = Tally()
        for n in rng.integers(8 * HOP, 40_000, 60).tolist():
            batch("medium", int(n), 28, 2, medium, threads=int(rng.choice([1, 3, 8])))
        medium.line("medium")

        # Single calls, odd memory layouts, both reductions and thread counts.
        layout = Tally()
        differences = []
        for n in (1, 31, 563, 565, 4511, 4513, 33_333, 96_001):
            a, b, got = batch("layout", n, 4, 3, layout)
            x, y = a[0], b[0]
            want = torchzimtohrli.zimtohrli(y, x)
            views = {
                "interleaved": (x.T.contiguous().T, y.T.contiguous().T),
                "strided": (x.repeat_interleave(3, 1)[:, ::3], y.repeat_interleave(3, 1)[:, ::3]),
                "offset": (torch.cat((x[:, :1], x), 1)[:, 1:], torch.cat((y[:, :1], y), 1)[:, 1:]),
                "negative": (torch._neg_view(-x), torch._neg_view(-y)),
                "swapped": (x.flip(0), y.flip(0)),
            }
            for name, (p, q) in views.items():
                value = torchzimtohrli.zimtohrli(q, p)
                value = value.flip(0) if name == "swapped" else value
                if not torch.equal(value, want):
                    differences.append((n, name, value.tolist(), want.tolist()))
            for c in range(2):
                one = torchzimtohrli.zimtohrli(y[c], x[c]).item()
                if one != want[c].item():
                    differences.append((n, "alone", one, want[c].item()))
            torch.set_num_threads(8)
            if not torch.equal(torchzimtohrli.zimtohrli(y, x), want):
                differences.append((n, "threads"))
            torch.set_num_threads(1)
            mean = torchzimtohrli.zimtohrli(y, x, channel_dim=0).item()
            rms = torchzimtohrli.zimtohrli(y, x, channel_dim=0, channel_reduction="rms").item()
            g = np.array([google(x[c].numpy(), y[c].numpy()) for c in range(2)], dtype=np.float32)
            assert abs(mean - g.mean()) <= 1e-6 and abs(rms - np.sqrt((g * g).mean())) <= 1e-6
        layout.line("stereo")
        print("HUNT layout differences", differences[:10], flush=True)

        # Long clips. Prefer lengths whose allocated frame count differs from the emitted one.
        odd = [n for n in range(1, 816_001, 1) if spectrogram_steps(n) != (n + HOP - 1) // HOP]
        print("HUNT lengths with allocated != emitted:", len(odd), odd[:5], odd[-5:], flush=True)
        long = Tally()
        lengths = [816_000, 815_999, 564_000, 384_001, 240_000, 120_000]
        if odd:
            lengths = [odd[-1], odd[len(odd) // 2], *lengths]
        for index, n in enumerate(lengths * 3):
            if time.monotonic() - start > 3600:
                break
            batch("long", n, 28, 10 + index // len(lengths), long, threads=1)
            long.line(f"long through {n}")

    for name, tally in (("short", short), ("medium", medium), ("layout", layout), ("long", long)):
        assert not tally.far, (name, tally.far[:5])
    assert not differences
