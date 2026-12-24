"""Exercise the input-only observer and exact-word transport outside the checkout."""

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import torch


OBSERVER = Path(__file__).resolve().parents[1] / "tools" / "autograd_edges.py"


def observe(tmp_path, cases):
    raw = json.dumps({"schema": "autograd-edges-recipe-v1", "cases": cases}).encode() + b"\n"
    child = subprocess.run(
        [sys.executable, "-IB", OBSERVER], cwd=tmp_path, input=raw,
        env={**os.environ, "ZIMT_WHEEL_SHA256": "a" * 64},
        stdout=subprocess.PIPE, check=True,
    )
    report = json.loads(child.stdout)
    assert report["recipe_sha256"] == hashlib.sha256(raw).hexdigest()
    assert report["observer_sha256"] == hashlib.sha256(OBSERVER.read_bytes()).hexdigest()
    assert report["wheel_sha256"] == "a" * 64
    assert report["torch"] == str(torch.__version__)
    assert [row["id"] for row in report["results"]] == [case["id"] for case in cases]
    return report["results"]


def test_final_clamp_observation(tmp_path):
    words = ["80000001", "00000000", "00000001", "3f7fffff", "3f800000", "3f800001"]
    rows = observe(tmp_path, [dict(kind="nsim_final_clamp", id=w, word=w) for w in words])
    for w, row in zip(words, rows):
        x = torch.tensor(struct.unpack(">f", bytes.fromhex(w))[0], dtype=torch.float32)
        x.requires_grad_()
        y = x.clamp(0, 1)
        (slope,) = torch.autograd.grad(y, x)
        assert row["forward"]["value"] == y.item()
        for name in ("grad1", "jvp", "jacfwd"):
            assert row[name]["bits"] == struct.pack(">d", slope.item()).hex()


def test_observe_installed_operations(tmp_path):
    route = dict(kind="dtw_local_cost", diff=[0, 0], v_radial=[1, 0], v_tangent=[0, 1])
    cases = [
        dict(route, id="route", mode="detached_route"),
        dict(route, id="smooth", mode="eps_smoothed", eps=1e-6),
        dict(kind="nsim_sqrt_edge", id="root", mode="intensity", a=0, b=2, tangent=[1, 1]),
        dict(kind="nsim_masked_root", id="subnormal", x=5e-324),
        dict(kind="nsim_clamp_kink", id="floor", region="right", s=0.7),
        dict(kind="trailing_sum_second_order", id="windows", width=2, x=[1, 2, 3],
             v=[1, -1, 0], g_out=[1, 1, 1], poison_index=2, prefix_len=1),
        dict(kind="rescale_energy_peaks", id="peaks", mode="tie", a=1, b=1,
             tangent=[1, -1], rest_sum=5.6),
        dict(kind="zimtohrli_to_mos_edge", id="tail", d=1.37),
        dict(kind="zimtohrli_to_mos_edge", id="negative", d=-1),
    ]
    results = {row["id"]: row for row in observe(tmp_path, cases)}
    assert results["root"]["forward"]["kind"] == "finite"
    assert len(results["root"]["grad1"]) == 2
    assert results["route"]["cost_requires_grad"] is False
    assert results["peaks"]["tie_grad_peak"]["kind"] == "finite"
    assert results["windows"]["isolated_vjp_prefix"][0]["kind"] == "finite"
    for order in ("squares_jvp_of_grad", "squares_jvp_of_jvp"):
        assert results["windows"][order]["value"] == 8
    assert results["tail"]["grad1"]["value"] != 0
    assert results["negative"]["error_type"] == "ValueError"
