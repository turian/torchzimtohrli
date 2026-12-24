"""Temporary measurement, not for merging."""
import json, os, resource, subprocess, sys, time
import pytest

CODE = r'''
import json, resource, sys, time, torch
from torchzimtohrli import _inputs, zimtohrli, zimtohrli_details
from tests.test_long_backward import signals, check_long_gradient
_inputs._MAX_GRAD_LANE_SAMPLES = 10**9
mode, samples, lanes = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
ref, est = signals(samples, lanes)
base = rss()
t = time.time()
if mode == "fd":
    rows, g = check_long_gradient(samples, lanes)
    extra = {"rows": rows, "rel": [abs(m-p)/abs(p) for m, p in rows]}
else:
    x = est.clone().requires_grad_(mode == "grad")
    d, align = zimtohrli_details(reference=ref, degraded=x, return_alignment=True)
    extra = {"distance": d.distance.flatten()[:4].tolist(), "forward_s": time.time() - t}
    g = None
    if mode == "grad":
        d.distance.sum().backward()
        g = x.grad
        last = (align.last_frames[..., 1] + 1) * 564
        extra["last_estimate_sample"] = last.flatten()[:4].tolist()
if g is not None:
    nz = [row.nonzero() for row in g]
    extra.update(finite=bool(torch.isfinite(g).all()), zero_fraction=float((g == 0).float().mean()),
                 linf=float(g.abs().max()), first_nonzero=[int(n.min()) if n.numel() else None for n in nz][:4],
                 last_nonzero=[int(n.max()) if n.numel() else None for n in nz][:4],
                 tenths_linf=[float(c.abs().max()) for c in g[0].chunk(10)])
print("MEASURE " + json.dumps(dict(mode=mode, samples=samples, lanes=lanes, seconds=round(time.time()-t, 2),
      base_mib=round(base), peak_mib=round(rss()), **extra)), flush=True)
'''

CASES = [(16_384, 1)] + [(n * 48_000, l) for n in (1, 5, 10) for l in (1, 2, 8)]

def test_measure():
    env = dict(os.environ, PYTHONPATH="src:.")
    subprocess.run("nproc; free -g", shell=True)
    for mode in ("forward", "grad", "fd"):
        for samples, lanes in CASES:
            if mode == "fd" and lanes == 8:
                continue
            r = subprocess.run([sys.executable, "-c", CODE, mode, str(samples), str(lanes)],
                               env=env, capture_output=True, text=True, timeout=900)
            print(r.stdout.strip() or f"FAILED {mode} {samples} {lanes} rc={r.returncode} {r.stderr[-1500:]}", flush=True)
