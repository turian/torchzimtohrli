"""One-off probe for torchzimtohrli#531: main's NSIM clamp against the fix, CPU and CUDA.

_nsim_main.py is origin/main's _nsim.py. Not for merging.
"""

import json
import math

import torch

from torchzimtohrli import _api, _nsim, _nsim_main
from torchzimtohrli._api import distance

# Frozen before the run: relative L2 gap of the fixed CUDA gradient from the CPU one.
CPU_CUDA_REL_L2 = 1e-2


def clips(n):
    g = torch.Generator().manual_seed(1)
    ramp = torch.linspace(0, 1, n // 4)
    noise = torch.randn(n, generator=g) * 0.3
    noise[: n // 4] *= ramp
    noise[-(n // 4):] *= ramp.flip(0)
    t = torch.arange(n, dtype=torch.float64) / 48_000
    tones = sum(torch.sin(2 * math.pi * f * t + p) for f, p in
                ((173.0, 0.3), (911.0, 1.1), (2203.0, 2.0), (3989.0, 4.2))) / 8
    chirp = 0.4 * torch.sin(2 * math.pi * (300 * t + (5000 - 300) * t * t / (2 * n / 48_000)))
    return {"noise": noise.clamp(-1, 1), "tones": tones.float(), "chirp": chirp.float()}


def degrade(x, family):
    if family.startswith("att"):
        return x * 10 ** (-float(family[3:]) / 20)
    noise = torch.randn(x.numel(), generator=torch.Generator().manual_seed(1001))
    return (x + noise * x.norm() / noise.norm() * 10 ** (-float(family[3:]) / 20)).clamp(-1, 1)


def bits(value):
    return value.detach().cpu().numpy().tobytes().hex()


def measure(monkeypatch, module, reference, estimate, device):
    backends = []
    choose = _api._forward_backend
    with monkeypatch.context() as patch:
        patch.setattr(_api, "nsim", module.nsim)
        patch.setattr(_api, "_forward_backend",
                      lambda *a: backends.append(choose(*a)) or backends[-1])
        reference, x = reference.to(device), estimate.to(device).clone().requires_grad_()
        value = distance(reference, x)
        (g,) = torch.autograd.grad(value, x)
        with torch.no_grad():
            forward = distance(reference, x)
    return bits(value), bits(forward), g.cpu().double(), backends


def test_probe(monkeypatch):
    assert torch.cuda.is_available()
    assert _nsim_main.nsim is not _nsim.nsim
    rows, failures = [], []
    cases = [(4096, c, f) for c in ("noise", "tones", "chirp")
             for f in ("att0.1", "att0.2", "att0.3", "snr60", "att3")]
    cases += [(16384, "noise", f) for f in ("att0.1", "att0.2", "att0.3", "snr60", "att3")]
    for n, clip, family in cases:
        reference = clips(n)[clip]
        estimate = degrade(reference, family)
        r = {(name, d): measure(monkeypatch, module, reference, estimate, d)
             for name, module in (("main", _nsim_main), ("fix", _nsim))
             for d in ("cpu", "cuda")}
        row = {"n": n, "clip": clip, "degradation": family,
               "cuda_backend": sorted(set(r["main", "cuda"][3] + r["fix", "cuda"][3]))}
        for (name, d), (score, forward, g, _) in r.items():
            row[f"{name}_{d}_nonzero"] = int(g.count_nonzero())
            row[f"{name}_{d}_maxabs"] = float(g.abs().max())
            row[f"{name}_{d}_norm"] = float(g.norm())
            row[f"{name}_{d}_finite"] = bool(torch.isfinite(g).all())
        for d in ("cpu", "cuda"):
            row[f"{d}_score_bits_main_eq_fix"] = r["main", d][:2] == r["fix", d][:2]
        row["score_cpu"], row["score_cuda"] = r["fix", "cpu"][0], r["fix", "cuda"][0]
        row["score_bits_cpu_eq_cuda"] = row["score_cpu"] == row["score_cuda"]
        a, b = r["fix", "cpu"][2], r["fix", "cuda"][2]
        row["fix_rel_l2"] = float((b - a).norm() / a.norm().clamp_min(1e-30))
        row["fix_cosine"] = float(a @ b / (a.norm() * b.norm()).clamp_min(1e-30))
        rows.append(row)
        print("AZG_ROW " + json.dumps(row), flush=True)
        tag = f"{n}/{clip}/{family}"
        if row["cuda_backend"] != ["cuda_fused"]:
            failures.append(tag + " not fused")
        if not (row["cpu_score_bits_main_eq_fix"] and row["cuda_score_bits_main_eq_fix"]):
            failures.append(tag + " score changed")
        if not (row["fix_cuda_nonzero"] and row["fix_cuda_finite"]):
            failures.append(tag + " fixed CUDA gradient zero or nonfinite")
        if not row["fix_rel_l2"] < CPU_CUDA_REL_L2:
            failures.append(tag + " CPU/CUDA gap")
    zero = [f"{r['n']}/{r['clip']}/{r['degradation']}" for r in rows if r["main_cuda_nonzero"] == 0]
    print("AZG_MAIN_CUDA_ALL_ZERO " + json.dumps(zero), flush=True)
    if not zero:
        failures.append("main never gave an all-zero CUDA gradient")
    if any(r["main_cuda_nonzero"] == 0 for r in rows if r["degradation"] == "att3"):
        failures.append("positive control: main zero at 3 dB")
    print("AZG_FAILURES " + json.dumps(failures), flush=True)
    assert not failures, failures
