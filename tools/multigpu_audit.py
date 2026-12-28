# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Modal L4:2 multi-GPU correctness audit harness for torchzimtohrli (P0.1-P0.6).

Runs outside the installed torchzimtohrli package. Without ``--run``, host mode
only stages the requested commit archive and prints the plan without allocating
any GPU. Inside a >=2-GPU CUDA environment, ``--worker`` executes cells P0.1-P0.6
with subprocess isolation, strict timeouts, and planted negative controls.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

if __package__:
    from . import cuda_audit, modal_cuda
else:
    sys.path.append(str(Path(__file__).resolve().parent))
    import cuda_audit
    import modal_cuda

# pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime, Python 3.12, CUDA 13.0.3.
IMAGE = "pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44"
PACKAGES = (
    "torchmetrics==1.9.0",
    "pytest==9.2.0",
    "packaging==26.4",
    "numpy==2.5.5",
    "scipy==1.18.1",
    "uv-build==0.13.13",
)
ALL_CELLS = ("p0_1", "p0_2", "p0_3", "p0_4", "p0_5", "p0_6")
DEFAULT_SANDBOX_TIMEOUT = 480
# Spend bounds for one Modal allocation.
GPUS = ("L4:2",)
MAX_TIMEOUT = cuda_audit.MAX_TIMEOUT


def worktree_dirty() -> bool:
    """Report whether the launch checkout differs from its commit. We never upload the difference."""
    return bool(subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True, text=True,
    ).stdout.strip())


def modal_run(args: argparse.Namespace, archive: Path, source: str) -> int:
    import modal

    image = (
        modal.Image.from_registry(IMAGE)
        .env({"PIP_BREAK_SYSTEM_PACKAGES": "1"})
        .pip_install(*PACKAGES)
        .add_local_file(archive, remote_path="/inputs/source.tar.gz")
    )
    worker_args = ["--worker", "--cells", args.cells]
    if args.run_pytest:
        worker_args.extend(["--run-pytest", args.run_pytest])
    if args.check_dist:
        worker_args.append("--check-dist")
    # The audit script comes from the archive, so the commit names all the code that ran.
    script = (
        "set -eu; exec 2>&1; mkdir -p /tmp/repo; cd /tmp/repo; "
        "tar xzf /inputs/source.tar.gz; "
        "nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv,noheader; "
        "python -m pip install -q --no-deps --no-build-isolation --no-index -e .; "
        'exec python -u tools/multigpu_audit.py "$@"'
    )
    t0 = time.monotonic()
    rc = modal_cuda.run_in_sandbox(
        modal, "torchzimtohrli-multigpu-audit", image, gpu=args.gpu, cpus=4, seconds=args.timeout,
        banner=lambda ids: f"MULTIGPU_MODAL_META {ids} modal={modal.__version__} gpu={args.gpu} "
                           f"image={IMAGE} {source} timeout={args.timeout}",
        command=("sh", "-c", script, "worker", *worker_args),
    )
    print(f"MULTIGPU_MODAL_DONE rc={rc} wall_s={time.monotonic() - t0:.2f}", flush=True)
    return rc


# ---------------------------------------------------------------------------
# Worker helpers (executed inside CUDA host)
# ---------------------------------------------------------------------------


def _gpu_uuids() -> list[str]:
    import torch

    uuids: list[str] = []
    count = torch.cuda.device_count()
    for idx in range(count):
        raw = getattr(torch.cuda.get_device_properties(idx), "uuid", None)
        uuids.append(str(raw) if raw else "")
    if len(uuids) < 2 or not uuids[0] or not uuids[1]:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            text=True,
            timeout=15,
        )
        uuids = [line.strip() for line in out.splitlines() if line.strip()]
    return uuids


def _verify_two_distinct_gpus() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; L4:2 audit requires >= 2 CUDA devices")
    count = torch.cuda.device_count()
    if count < 2:
        raise RuntimeError(f"Expected >= 2 CUDA devices, found {count}")
    uuids = _gpu_uuids()
    if len(uuids) < 2 or not uuids[0] or not uuids[1] or uuids[0] == uuids[1]:
        raise RuntimeError(f"Expected >= 2 distinct non-empty GPU UUIDs, got {uuids!r}")
    info = {
        "device_count": count,
        "devices": [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "capability": list(torch.cuda.get_device_capability(i)),
                "uuid": uuids[i],
            }
            for i in range(2)
        ],
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "nccl": list(torch.cuda.nccl.version()) if hasattr(torch.cuda, "nccl") else None,
    }
    return info


def _audio_pair_cpu(
    seed: int, *, batch: int = 2, samples: int = 4513, severe: bool = False
) -> tuple[Any, Any]:
    import torch

    g = torch.Generator().manual_seed(seed)
    t = torch.arange(samples, dtype=torch.float32) / 48_000.0
    freq_a = 330.0 + 110.0 * (seed % 5)
    freq_b = 1_200.0 + 180.0 * (seed % 4)
    base = 0.45 * torch.sin(2.0 * torch.pi * freq_a * t) + 0.30 * torch.sin(
        2.0 * torch.pi * freq_b * t
    )
    target = (base[None, :] + 0.15 * (torch.rand((batch, samples), generator=g) - 0.5)).clamp(
        -0.95, 0.95
    )
    if severe:
        high = 0.65 * torch.sin(2.0 * torch.pi * 6_400.0 * t)
        preds = (high[None, :] + 0.10 * (torch.rand((batch, samples), generator=g) - 0.5)).clamp(
            -0.95, 0.95
        )
        preds[:, samples // 2 :] = 0.0
    else:
        shift = 19 + 13 * (seed % 3)
        preds = (
            target.roll(shifts=shift, dims=-1)
            + 0.12 * (torch.rand((batch, samples), generator=g) - 0.5)
        ).clamp(-0.95, 0.95)
    return preds.contiguous(), target.contiguous()


def _bit_equal(a: Any, b: Any) -> bool:
    import torch

    a_c = a.detach().cpu().contiguous()
    b_c = b.detach().cpu().contiguous()
    if a_c.shape != b_c.shape or a_c.dtype != b_c.dtype:
        return False
    if a_c.numel() == 0:
        return True
    if a_c.dtype == torch.float32:
        return bool(torch.equal(a_c.view(torch.int32), b_c.view(torch.int32)))
    if a_c.dtype == torch.float64:
        return bool(torch.equal(a_c.view(torch.int64), b_c.view(torch.int64)))
    if a_c.dtype in (torch.float16, torch.bfloat16):
        return bool(torch.equal(a_c.view(torch.int16), b_c.view(torch.int16)))
    return bool(torch.equal(a_c, b_c))


def _assert_bit_equal(actual: Any, expected: Any, label: str) -> None:
    if not _bit_equal(actual, expected):
        diff = (actual.detach().cpu().double() - expected.detach().cpu().double()).abs().max().item()
        raise AssertionError(
            f"0-ULP mismatch for {label}: max_abs_diff={diff:.3e}, "
            f"actual={actual.detach().cpu().tolist()[:4]!r}, "
            f"expected={expected.detach().cpu().tolist()[:4]!r}"
        )


def _pointer_device_ordinal(ptr: int) -> int | None:
    """Query CUDA driver for the device ordinal owning a device pointer."""
    try:
        from cuda.bindings import driver

        attr = driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL
        buf = ctypes.c_int(-1)
        status = driver.cuPointerGetAttribute(ctypes.addressof(buf), attr, int(ptr))
        if isinstance(status, tuple):
            status = status[0]
        if int(status) == 0:
            return int(buf.value)
    except Exception:
        pass
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        buf = ctypes.c_int(-1)
        # CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL = 9
        status = lib.cuPointerGetAttribute(ctypes.byref(buf), ctypes.c_int(9), ctypes.c_uint64(ptr))
        if status == 0:
            return int(buf.value)
    except Exception:
        pass
    return None


def _cupti_kernel_events(fn) -> list[tuple[str, int, int]]:
    import torch
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
    with tempfile.TemporaryDirectory() as tmpdir:
        trace_path = Path(tmpdir) / "trace.json"
        prof.export_chrome_trace(str(trace_path))
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
    events: list[tuple[str, int, int]] = []
    for ev in trace.get("traceEvents", ()):
        if ev.get("cat") == "kernel":
            name = ev.get("name")
            args = ev.get("args", {})
            dev_id = args.get("device")
            sid = args.get("stream")
            if isinstance(name, str) and isinstance(dev_id, int) and isinstance(sid, int):
                events.append((name, dev_id, sid))
    return events


def _run_subcell(subcell: str, *, timeout: int, extra_env: dict[str, str] | None = None) -> dict[str, Any]:
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--subcell", subcell]
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    elapsed = time.monotonic() - t0
    marker = f"SUBCELL_JSON {subcell} "
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith(marker):
            payload = json.loads(line[len(marker) :])
    return {
        "subcell": subcell,
        "returncode": proc.returncode,
        "elapsed_s": round(elapsed, 3),
        "payload": payload,
        "stdout_tail": proc.stdout[-2000:],
        "stderr_tail": proc.stderr[-2000:],
    }


def _emit_subcell(name: str, payload: dict[str, Any]) -> None:
    print(f"SUBCELL_JSON {name} {json.dumps(payload, sort_keys=True)}", flush=True)


# ---------------------------------------------------------------------------
# Subcell P0.1: D0-D4 Differential Sweep + VJP + Memory + CUPTI + Ambient
# ---------------------------------------------------------------------------


def _subcell_p0_1() -> dict[str, Any]:
    import torch
    from torchzimtohrli import Zimtohrli, _alignment, _cuda_fused, zimtohrli
    from torchzimtohrli._api import distance, distance_batch
    from torchzimtohrli._nsim import _TrailingSum

    _verify_two_distinct_gpus()
    dev0, dev1 = torch.device("cuda", 0), torch.device("cuda", 1)

    p_long_cpu, t_long_cpu = _audio_pair_cpu(101, batch=2, samples=4513, severe=True)
    p_short_cpu, t_short_cpu = _audio_pair_cpu(102, batch=2, samples=512, severe=False)

    # Warm both GPUs so NVRTC compilation and caching allocator do not pollute memory_stats checks.
    for d in (dev0, dev1):
        with torch.cuda.device(d):
            _ = zimtohrli(p_long_cpu.to(d), t_long_cpu.to(d), backend="cuda_fused")
            _ = zimtohrli(p_short_cpu.to(d), t_short_cpu.to(d), backend="torch")
            torch.cuda.synchronize(d)

    def _run_forward_suite(dev: torch.device, cur_dev: int) -> dict[str, Any]:
        torch.cuda.set_device(cur_dev)
        other_idx = 1 - dev.index
        s0_before = torch.cuda.current_stream(dev0)
        s1_before = torch.cuda.current_stream(dev1)

        p_long = p_long_cpu.to(dev)
        t_long = t_long_cpu.to(dev)
        p_short = p_short_cpu.to(dev)
        t_short = t_short_cpu.to(dev)
        m_fused = Zimtohrli(backend="cuda_fused").to(dev)
        m_torch = Zimtohrli(backend="torch").to(dev)
        torch.cuda.synchronize(dev0)
        torch.cuda.synchronize(dev1)

        alloc_before = torch.cuda.memory_stats(other_idx).get("allocation.all.allocated", 0)
        results: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            results["zimt_fused"] = zimtohrli(p_long, t_long, backend="cuda_fused")
            assert torch.cuda.current_device() == cur_dev
            results["zimt_auto"] = zimtohrli(p_long, t_long, backend="auto")
            assert torch.cuda.current_device() == cur_dev
            results["zimt_torch_long"] = zimtohrli(p_long, t_long, backend="torch")
            assert torch.cuda.current_device() == cur_dev
            results["zimt_torch_short"] = zimtohrli(p_short, t_short, backend="torch")
            assert torch.cuda.current_device() == cur_dev
            for red in ("mean", "rms", "none"):
                results[f"dist_{red}"] = distance(t_long[0], p_long[0], reduction=red)
                assert torch.cuda.current_device() == cur_dev
                results[f"dist_batch_{red}"] = distance_batch(
                    t_long[:, None, :], p_long[:, None, :], reduction=red
                )
                assert torch.cuda.current_device() == cur_dev
            m_fused.update(p_long, t_long)
            assert torch.cuda.current_device() == cur_dev
            results["metric_fused_compute"] = m_fused.compute()
            assert torch.cuda.current_device() == cur_dev
            results["metric_fused_fwd"] = m_fused(p_long, t_long)
            assert torch.cuda.current_device() == cur_dev

            m_torch.update(p_short, t_short)
            assert torch.cuda.current_device() == cur_dev
            results["metric_torch_compute"] = m_torch.compute()
            assert torch.cuda.current_device() == cur_dev
            results["metric_torch_fwd"] = m_torch(p_short, t_short)
            assert torch.cuda.current_device() == cur_dev

            # merge_state on same device while current_device == cur_dev
            m_clone = m_fused.clone()
            m_fused.merge_state(m_clone)
            assert torch.cuda.current_device() == cur_dev
            results["metric_merged"] = m_fused.compute()

        alloc_after = torch.cuda.memory_stats(other_idx).get("allocation.all.allocated", 0)
        assert torch.cuda.current_device() == cur_dev
        assert torch.cuda.current_stream(dev0) == s0_before
        assert torch.cuda.current_stream(dev1) == s1_before
        for name, tensor in results.items():
            assert tensor.device == dev, f"{name} landed on {tensor.device}, expected {dev}"
            assert torch.isfinite(tensor).all(), f"{name} non-finite"
            assert tensor.abs().amax().item() > 1e-4, f"{name} unexpectedly zero: {tensor}"
        return {
            "tensors": results,
            "other_alloc_delta": int(alloc_after - alloc_before),
        }

    # Baselines: D0 (cuda:0, cur=0) and D1 (cuda:1, cur=1)
    d0 = _run_forward_suite(dev0, 0)
    d1 = _run_forward_suite(dev1, 1)
    # Cross-context: D2 (cuda:1, cur=0) and D3 (cuda:0, cur=1)
    d2 = _run_forward_suite(dev1, 0)
    d3 = _run_forward_suite(dev0, 1)

    assert d2["other_alloc_delta"] == 0, f"D2 allocated on cuda:0: delta={d2['other_alloc_delta']}"
    assert d3["other_alloc_delta"] == 0, f"D3 allocated on cuda:1: delta={d3['other_alloc_delta']}"

    for key in d1["tensors"]:
        _assert_bit_equal(d2["tensors"][key], d1["tensors"][key], f"D2_vs_D1:{key}")
        _assert_bit_equal(d3["tensors"][key], d0["tensors"][key], f"D3_vs_D0:{key}")
        _assert_bit_equal(d1["tensors"][key], d0["tensors"][key], f"D1_vs_D0:{key}")

    # D4: implicit torch.device("cuda") toggling 0 -> 1 -> 0
    d4_devices = []
    for idx, baseline in ((0, d0["tensors"]), (1, d1["tensors"]), (0, d0["tensors"])):
        with torch.cuda.device(idx):
            p_imp = p_long_cpu.to("cuda")
            t_imp = t_long_cpu.to("cuda")
            out_f = zimtohrli(p_imp, t_imp, backend="cuda_fused")
            out_t = zimtohrli(p_imp, t_imp, backend="torch")
            assert out_f.device == torch.device("cuda", idx)
            assert out_t.device == torch.device("cuda", idx)
            _assert_bit_equal(out_f, baseline["zimt_fused"], f"D4_fused_dev{idx}")
            _assert_bit_equal(out_t, baseline["zimt_torch_long"], f"D4_torch_dev{idx}")
            d4_devices.append(out_f.device.index)
    assert d4_devices == [0, 1, 0]

    # VJP (.backward() AND torch.autograd.grad) + _TrailingSum forward/backward/JVP
    # with device switched between forward and backward!
    def _run_vjp(dev: torch.device, fwd_cur: int, bwd_cur: int, use_autograd_grad: bool):
        torch.cuda.set_device(fwd_cur)
        p = p_short_cpu.to(dev).detach().requires_grad_(True)
        t = t_short_cpu.to(dev)
        out = zimtohrli(p, t, backend="torch")
        assert torch.cuda.current_device() == fwd_cur
        loss = out.sum()
        torch.cuda.set_device(bwd_cur)
        if use_autograd_grad:
            (grad,) = torch.autograd.grad(loss, (p,))
        else:
            loss.backward()
            grad = p.grad
        assert torch.cuda.current_device() == bwd_cur
        assert grad is not None and grad.device == dev
        assert torch.isfinite(grad).all() and grad.abs().amax().item() > 1e-6
        return out.detach(), grad.detach()

    ref_out0, ref_grad0 = _run_vjp(dev0, 0, 0, False)
    ref_out1, ref_grad1 = _run_vjp(dev1, 1, 1, False)
    _assert_bit_equal(ref_out1, ref_out0, "VJP_baseline_out")
    _assert_bit_equal(ref_grad1, ref_grad0, "VJP_baseline_grad")

    vjp_cases = [
        (dev1, 0, 0, False, ref_out1, ref_grad1, "D2_bwd"),
        (dev1, 0, 0, True, ref_out1, ref_grad1, "D2_ag_grad"),
        (dev1, 1, 0, False, ref_out1, ref_grad1, "fwd1_bwd0_bwd"),
        (dev1, 1, 0, True, ref_out1, ref_grad1, "fwd1_bwd0_ag_grad"),
        (dev1, 0, 1, False, ref_out1, ref_grad1, "fwd0_bwd1_bwd"),
        (dev0, 1, 1, False, ref_out0, ref_grad0, "D3_bwd"),
        (dev0, 1, 0, True, ref_out0, ref_grad0, "dev0_fwd1_bwd0_ag_grad"),
    ]
    for dev, fc, bc, use_ag, ro, rg, tag in vjp_cases:
        o, g = _run_vjp(dev, fc, bc, use_ag)
        _assert_bit_equal(o, ro, f"VJP_{tag}_out")
        _assert_bit_equal(g, rg, f"VJP_{tag}_grad")

    # Direct _TrailingSum forward + backward + JVP under device shift
    g_ts = torch.Generator().manual_seed(103)
    ts_cpu = torch.rand((2, 16, 12), generator=g_ts, dtype=torch.float32) + 0.1
    tan_cpu = torch.rand((2, 16, 12), generator=g_ts, dtype=torch.float32) + 0.1

    def _run_trailing_sum(dev: torch.device, fwd_cur: int, bwd_cur: int):
        torch.cuda.set_device(fwd_cur)
        x = ts_cpu.to(dev).requires_grad_(True)
        y = _TrailingSum.apply(x, 5, 1, True)
        assert torch.cuda.current_device() == fwd_cur
        torch.cuda.set_device(bwd_cur)
        (gx,) = torch.autograd.grad(y.sum(), (x,))
        assert torch.cuda.current_device() == bwd_cur
        # Forward-mode JVP
        torch.cuda.set_device(fwd_cur)
        xp = ts_cpu.to(dev)
        xt = tan_cpu.to(dev)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(xp, xt)
            out_dual = _TrailingSum.apply(dual, 5, 1, True)
            jvp_out = torch.autograd.forward_ad.unpack_dual(out_dual).tangent
        assert torch.cuda.current_device() == fwd_cur
        assert jvp_out is not None and jvp_out.device == dev
        return y.detach(), gx.detach(), jvp_out.detach()

    ts_ref = _run_trailing_sum(dev1, 1, 1)
    for fc, bc in ((0, 0), (1, 0), (0, 1)):
        ts_cur = _run_trailing_sum(dev1, fc, bc)
        for idx_t, name_t in enumerate(("out", "grad", "jvp")):
            _assert_bit_equal(ts_cur[idx_t], ts_ref[idx_t], f"TrailingSum_{name_t}_f{fc}_b{bc}")

    # CUPTI + pointer device ordinal check for D2 (cuda:1, cur=0)
    torch.cuda.set_device(0)
    p1_long, t1_long = p_long_cpu.to(dev1), t_long_cpu.to(dev1)
    ptr_dev_p1 = _pointer_device_ordinal(p1_long.data_ptr())
    ptr_dev_t1 = _pointer_device_ordinal(t1_long.data_ptr())
    assert ptr_dev_p1 in (1, None) and ptr_dev_t1 in (1, None)
    if ptr_dev_p1 is not None:
        assert ptr_dev_p1 == 1 and ptr_dev_t1 == 1

    cupti_fused = _cupti_kernel_events(lambda: zimtohrli(p1_long, t1_long, backend="cuda_fused"))
    assert torch.cuda.current_device() == 0
    wrong_dev_fused = [e for e in cupti_fused if e[1] != 1]
    assert not wrong_dev_fused, f"CUPTI fused D2 launched on wrong device: {wrong_dev_fused[:5]}"
    fused_names = {e[0] for e in cupti_fused}
    for kname in ("fir", "resonate", "bank", "walk"):
        assert kname in fused_names, f"Expected kernel {kname} in CUPTI trace, saw {sorted(fused_names)[:15]}"

    cupti_torch = _cupti_kernel_events(lambda: zimtohrli(p_short_cpu.to(dev1), t_short_cpu.to(dev1), backend="torch"))
    assert torch.cuda.current_device() == 0
    wrong_dev_torch = [e for e in cupti_torch if e[1] != 1]
    assert not wrong_dev_torch, f"CUPTI torch D2 launched on wrong device: {wrong_dev_torch[:5]}"
    assert len(cupti_torch) > 0

    # Ambient current_device + current_stream restoration helper (used on both real paths and planted control)
    s0_custom = torch.cuda.Stream(device=dev0)
    s1_custom = torch.cuda.Stream(device=dev1)
    bad_oob = p_short_cpu.to(dev1).clone()
    bad_oob[0, 0] = 2.5

    def _assert_ambient_restored(
        fn,
        *,
        expected_dev: int,
        expect_error: tuple[type[BaseException], ...] | None = None,
    ) -> None:
        if expect_error is not None:
            try:
                fn()
            except expect_error:
                pass
            else:
                raise AssertionError("Expected error on invalid input")
        else:
            fn()
        actual_dev = torch.cuda.current_device()
        if actual_dev != expected_dev:
            raise AssertionError(
                f"ambient current_device leaked: expected {expected_dev}, got {actual_dev}"
            )
        if torch.cuda.current_stream(dev0) != s0_custom:
            raise AssertionError("ambient current_stream(cuda:0) was not restored")
        if torch.cuda.current_stream(dev1) != s1_custom:
            raise AssertionError("ambient current_stream(cuda:1) was not restored")

    with torch.cuda.stream(s0_custom), torch.cuda.stream(s1_custom), torch.cuda.device(0):
        assert torch.cuda.current_device() == 0
        # Success paths
        _assert_ambient_restored(
            lambda: zimtohrli(p1_long, t1_long, backend="cuda_fused"), expected_dev=0
        )
        _assert_ambient_restored(
            lambda: zimtohrli(p_short_cpu.to(dev1), t_short_cpu.to(dev1), backend="torch"),
            expected_dev=0,
        )
        # Error paths
        for bad_call in (
            lambda: zimtohrli(bad_oob, t_short_cpu.to(dev1), backend="torch"),
            lambda: zimtohrli(p_short_cpu.to(dev0), t_short_cpu.to(dev1), backend="cuda_fused"),
            lambda: distance(bad_oob[0], t_short_cpu.to(dev1)[0]),
        ):
            _assert_ambient_restored(bad_call, expected_dev=0, expect_error=(ValueError, RuntimeError))

        # Planted negative control 2: leaking wrapper passed through the actual ambient checker
        def _leaking_wrapper() -> None:
            torch.cuda.set_device(1)

        control_dev_leak_caught = False
        try:
            _assert_ambient_restored(_leaking_wrapper, expected_dev=0)
        except AssertionError as exc:
            if "ambient current_device leaked" in str(exc):
                control_dev_leak_caught = True
            else:
                raise
        finally:
            torch.cuda.set_device(0)
        assert control_dev_leak_caught, "Ambient restoration checker did NOT catch leaking wrapper!"

    # Planted negative control 1: 1-ULP perturbation must fail _assert_bit_equal
    perturbed = d1["tensors"]["zimt_fused"].clone().view(torch.int32)
    perturbed[0] ^= 1
    try:
        _assert_bit_equal(perturbed.view(torch.float32), d1["tensors"]["zimt_fused"], "planted_1ulp")
        raise RuntimeError("Planted 1-ULP control was NOT caught!")
    except AssertionError:
        control_1ulp_caught = True

    # Planted negative control 3: other-device allocation must fail zero-allocation helper
    def _assert_zero_other_alloc(fn, other_idx: int) -> None:
        b = torch.cuda.memory_stats(other_idx).get("allocation.all.allocated", 0)
        fn()
        a = torch.cuda.memory_stats(other_idx).get("allocation.all.allocated", 0)
        if a != b:
            raise AssertionError(f"other device cuda:{other_idx} allocated {a - b} times")

    control_mem_leak_caught = False
    try:
        _assert_zero_other_alloc(lambda: torch.empty(16, device=dev0), 0)
    except AssertionError as exc:
        if "allocated" in str(exc):
            control_mem_leak_caught = True
        else:
            raise
    assert control_mem_leak_caught

    return {
        "status": "PASS",
        "d2_other_alloc_delta": d2["other_alloc_delta"],
        "d3_other_alloc_delta": d3["other_alloc_delta"],
        "d4_devices": d4_devices,
        "vjp_cases_passed": len(vjp_cases),
        "cupti_fused_kernels": len(cupti_fused),
        "cupti_torch_kernels": len(cupti_torch),
        "pointer_device_ordinal": ptr_dev_p1,
        "baseline_zimt_fused": d1["tensors"]["zimt_fused"].cpu().tolist(),
        "controls": {
            "1ulp_caught": control_1ulp_caught,
            "dev_leak_caught": control_dev_leak_caught,
            "mem_leak_caught": control_mem_leak_caught,
        },
    }


# ---------------------------------------------------------------------------
# Subcell P0.2: Two-Level Operator Census + Device-Shift Replay Oracle
# ---------------------------------------------------------------------------


# Views whose position arguments launch no kernel. The signature keeps only their sign, so
# a loop over indices does not add one replay per index.
_VIEW_POSITIONS = {"aten.select.int": (2,), "aten.slice.Tensor": (2, 3)}

# Allocation, conversion and view helpers. One is accepted unrecorded, and a call to one,
# even a recorded one, never shows that its caller only wraps other ops.
_IDLE_PROFILER_OPS = frozenset(
    {
        "aten::as_strided",  # CUDA gather and scatter kernels call it
        "aten::empty",
        "aten::to",
        "aten::detach_",
        "aten::reshape",
        "aten::_reshape_alias",
    }
)

# Backward formulas write these in place. Under TorchDispatchMode autograd runs the
# out-of-place twin, so the census records that and replays the in-place form on its operands.
_BACKWARD_IN_PLACE = {
    "aten.scatter.src": ("scatter_", "src"),
    "aten.scatter_add.default": ("scatter_add_", "default"),
}


def _signature(op_name: str, args: Any, kwargs: Any) -> tuple[Any, ...]:
    """Key one recorded call by everything that can change its CUDA path.

    Tensors keep dtype, shape, strides, byte alignment of the storage offset and which
    arguments share storage. Scalars keep their values.
    """
    import torch

    storages: dict[tuple[str, int], int] = {}

    def item(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            if x._is_zerotensor():  # an undefined gradient in double backward; no storage
                return ("Z", str(x.dtype), x.device.type, tuple(x.shape))
            storage = x.untyped_storage()
            key = (str(x.device), storage.data_ptr() if storage.nbytes() else -id(x))
            return (
                "T",
                str(x.dtype),
                x.device.type,
                tuple(x.shape),
                x.stride(),
                (x.storage_offset() * x.element_size()) % 64,
                storages.setdefault(key, len(storages)),
            )
        if isinstance(x, (list, tuple)):
            return (type(x).__name__, tuple(item(i) for i in x))
        if isinstance(x, torch.device):
            return ("D", x.type, x.index is None)  # without an index it means the current device
        if isinstance(
            x, (bool, int, float, str, type(None), torch.dtype, torch.layout, torch.memory_format)
        ):
            return (type(x).__name__, repr(x))
        return (type(x).__name__,)

    positions = _VIEW_POSITIONS.get(op_name, ())
    return (
        op_name,
        tuple(
            ("position", (a > 0) - (a < 0)) if i in positions and isinstance(a, int) else item(a)
            for i, a in enumerate(args)
        ),
        tuple((k, item(v)) for k, v in sorted(kwargs.items())),
    )


def _clone_call(args: Any, kwargs: Any) -> tuple[Any, Any]:
    """Copy a call's tensors, keeping strides, storage offsets and shared storage."""
    import torch
    from torch.utils._pytree import tree_map

    copies: dict[tuple[str, int], Any] = {}

    def clone(x: Any) -> Any:
        if not isinstance(x, torch.Tensor):
            return x
        if x._is_zerotensor():
            return torch.zeros(x.shape, dtype=x.dtype, device=x.device)
        if x.layout != torch.strided or not x.untyped_storage().nbytes():
            return x.detach().clone()
        storage = x.untyped_storage()
        key = (str(x.device), storage.data_ptr())
        if key not in copies:
            copies[key] = storage.clone()
        empty = torch.empty(0, dtype=x.dtype, device=x.device)
        return empty.set_(copies[key], x.storage_offset(), x.shape, x.stride())

    return tree_map(clone, args), tree_map(clone, kwargs)


def _unrecorded_profiler_ops(events: Any, recorded: set[str]) -> list[str]:
    """Return the profiler's ATen ops that the dispatch census did not record.

    A profiler event is covered when it, or an ATen call around it, was recorded, or when
    it calls ops outside ``_IDLE_PROFILER_OPS`` and all of those are covered. An inner
    helper such as ``aten::to`` says nothing about the work of the op around it, and an
    op that calls ``aten::as_strided`` directly is not a mere wrapper: ``unfold_backward``
    runs its own kernel on that view. The rest must be in ``_IDLE_PROFILER_OPS``, or be a
    write that autograd does in place and the census replays separately: the engine's
    gradient accumulation (``aten::add_``) and, inside a backward node, the in-place form
    of a recorded ``_BACKWARD_IN_PLACE`` op.
    """
    seen = {"aten::" + op.split(".")[1] for op in recorded if op.startswith("aten.")}
    in_place = {
        "aten::" + name for twin, (name, _) in _BACKWARD_IN_PLACE.items() if twin in recorded
    }
    events = list(events)
    children: dict[int, list[Any]] = {}
    for event in events:
        if event.cpu_parent is not None and event.name.startswith("aten::"):
            children.setdefault(id(event.cpu_parent), []).append(event)

    def ancestors(event: Any) -> Any:
        while event.cpu_parent is not None:
            event = event.cpu_parent
            yield event

    def accepted(event: Any) -> bool:
        if event.name == "aten::add_":
            parent = next(ancestors(event), None)
            return parent is not None and parent.name.startswith("autograd::engine::")
        return event.name in in_place and any(
            e.name.startswith("autograd::engine::") for e in ancestors(event)
        )

    def covered(event: Any) -> bool:
        # An accepted write covers what its kernel calls, such as CUDA scatter's as_strided.
        if any(e.name in seen or accepted(e) for e in (event, *ancestors(event))):
            return True
        calls = children.get(id(event), [])
        inner = [c for c in calls if c.name not in _IDLE_PROFILER_OPS]
        if inner and not any(c.name == "aten::as_strided" for c in calls):
            return all(map(covered, inner))
        return event.name in _IDLE_PROFILER_OPS

    return sorted({e.name for e in events if e.name.startswith("aten::") and not covered(e)})


def _backward_in_place_replays(aten_samples: dict[tuple[Any, ...], tuple[Any, Any, Any]]) -> Any:
    """Yield the in-place form of every recorded ``_BACKWARD_IN_PLACE`` call."""
    import torch

    for sig, (_, args, kwargs) in aten_samples.items():
        if sig[0] in _BACKWARD_IN_PLACE:
            name, overload = _BACKWARD_IN_PLACE[sig[0]]
            func = getattr(getattr(torch.ops.aten, name), overload)
            yield f"aten.{name}.{overload}", func, args, kwargs


def _replay_aten_signature(
    func: Any,
    c_args: Any,
    c_kwargs: Any,
    *,
    op_name: str,
    dev0: Any,
    dev1: Any,
) -> dict[str, Any] | None:
    """Replay one recorded CUDA ATen signature on cuda:1 with current_device == 0.

    Returns ``None`` on 0-ULP clean parity with zero allocations on ``cuda:0``,
    or a structured failure dict naming the failing stage.
    """
    import torch
    from torch.utils._pytree import tree_flatten

    args_aligned, kwargs_aligned = _clone_call(c_args, c_kwargs)
    args_shifted, kwargs_shifted = _clone_call(c_args, c_kwargs)

    try:
        with torch.cuda.device(dev1):
            out_aligned = func(*args_aligned, **kwargs_aligned)
            torch.cuda.synchronize(dev1)
    except Exception as exc:
        return {"op": op_name, "stage": "aligned", "error": repr(exc)}

    torch.cuda.set_device(0)
    torch.cuda.synchronize(dev0)
    torch.cuda.synchronize(dev1)
    alloc0_before = torch.cuda.memory_stats(0).get("allocation.all.allocated", 0)
    try:
        out_shifted = func(*args_shifted, **kwargs_shifted)
        torch.cuda.synchronize(dev1)
    except Exception as exc:
        return {"op": op_name, "stage": "shifted", "error": repr(exc)}
    alloc0_after = torch.cuda.memory_stats(0).get("allocation.all.allocated", 0)
    cur_after = torch.cuda.current_device()

    flat_aligned, _ = tree_flatten(out_aligned)
    flat_shifted, _ = tree_flatten(out_shifted)
    if len(flat_aligned) != len(flat_shifted):
        return {"op": op_name, "stage": "arity", "error": "output count mismatch"}
    is_uninit = any(tok in op_name for tok in ("empty", "new_empty"))
    for idx_o, (oa, os_) in enumerate(zip(flat_aligned, flat_shifted, strict=True)):
        if isinstance(oa, torch.Tensor):
            if not isinstance(os_, torch.Tensor):
                return {"op": op_name, "stage": "type", "idx": idx_o}
            if os_.device != oa.device:
                return {
                    "op": op_name,
                    "stage": "device",
                    "expected": str(oa.device),
                    "actual": str(os_.device),
                }
            if os_.shape != oa.shape or os_.dtype != oa.dtype:
                return {"op": op_name, "stage": "meta", "idx": idx_o}
            if not is_uninit and not _bit_equal(os_, oa):
                return {"op": op_name, "stage": "ulp", "idx": idx_o}
        elif isinstance(oa, (int, float, bool)):
            if oa != os_ and not (isinstance(oa, float) and oa != oa and os_ != os_):
                return {"op": op_name, "stage": "scalar", "idx": idx_o}
    if alloc0_after != alloc0_before:
        return {
            "op": op_name,
            "stage": "alloc_on_dev0",
            "delta": int(alloc0_after - alloc0_before),
        }
    if cur_after != 0:
        return {"op": op_name, "stage": "cur_dev_changed", "cur": cur_after}
    return None


def _is_ldexp_control_caught(res: dict[str, Any]) -> bool:
    """Return True only when the ldexp control exited cleanly after catching shifted failure."""
    rc = res.get("returncode", res.get("rc"))
    payload = res.get("payload")
    if rc != 0 or not isinstance(payload, dict):
        return False
    return (
        payload.get("status") in {"CAUGHT_EXCEPTION", "CAUGHT_MISMATCH"}
        and payload.get("stage") in {"shifted", "ulp", "device", "alloc_on_dev0"}
    )


def _subcell_p0_2_census_and_replay() -> dict[str, Any]:
    import torch
    from torch.profiler import ProfilerActivity, profile
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten
    from torch.overrides import TorchFunctionMode
    from torchzimtohrli import Zimtohrli, zimtohrli
    from torchzimtohrli._api import distance, distance_batch

    _verify_two_distinct_gpus()
    dev0, dev1 = torch.device("cuda", 0), torch.device("cuda", 1)

    p_long_cpu, t_long_cpu = _audio_pair_cpu(201, batch=2, samples=4513, severe=True)
    p_short_cpu, t_short_cpu = _audio_pair_cpu(202, batch=2, samples=512, severe=False)

    # Warm cuda:1 before census so cold init ops don't skew allocations
    with torch.cuda.device(dev1):
        _ = zimtohrli(p_long_cpu.to(dev1), t_long_cpu.to(dev1), backend="cuda_fused")
        _ = zimtohrli(p_short_cpu.to(dev1), t_short_cpu.to(dev1), backend="torch")
        torch.cuda.synchronize(dev1)

    torch_fn_ops: set[str] = set()
    aten_samples: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
    aten_op_names: set[str] = set()

    class _FnCensus(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = getattr(func, "__qualname__", getattr(func, "__name__", str(func)))
            torch_fn_ops.add(name)
            return func(*args, **kwargs)

    class _DispatchCensus(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            op_name = str(func)
            aten_op_names.add(op_name)
            flat_args, _ = tree_flatten(args)
            has_cuda = any(isinstance(a, torch.Tensor) and a.is_cuda for a in flat_args)
            if not has_cuda:
                # Also check kwargs for device=cuda:1 (factory ops like arange, zeros, full)
                dev_kw = kwargs.get("device")
                if isinstance(dev_kw, torch.device) and dev_kw.type == "cuda":
                    has_cuda = True
            sig = _signature(op_name, args, kwargs)
            if has_cuda and sig not in aten_samples:
                # Capture a detached clone of inputs BEFORE executing (handles in-place ops!)
                captured_args, captured_kwargs = _clone_call(args, kwargs)
                aten_samples[sig] = (func, captured_args, captured_kwargs)
            return func(*args, **kwargs)

    # Run census on cuda:1 (aligned) across forward (no_grad, inference_mode) + VJP + fused + metric
    with torch.cuda.device(dev1):
        p_long = p_long_cpu.to(dev1)
        t_long = t_long_cpu.to(dev1)
        p_short = p_short_cpu.to(dev1)
        t_short = t_short_cpu.to(dev1)
        metric = Zimtohrli(backend="torch").to(dev1)

        with _FnCensus(), _DispatchCensus():
            with torch.no_grad():
                _ = zimtohrli(p_short, t_short, backend="torch")
                _ = zimtohrli(p_long, t_long, backend="cuda_fused")
                _ = distance(t_short[0], p_short[0], reduction="rms")
                _ = distance_batch(t_short[:, None, :], p_short[:, None, :], reduction="mean")
                metric.update(p_short, t_short)
                _ = metric.compute()
            with torch.inference_mode():
                _ = zimtohrli(p_short, t_short, backend="torch")
                _ = zimtohrli(p_long, t_long, backend="cuda_fused")
            p_grad = p_short.detach().clone().requires_grad_(True)
            out = zimtohrli(p_grad, t_short, backend="torch")
            out.sum().backward()

        # Cross-check backward thread capture with torch.profiler + planted backward canary!
        class _CanaryFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x * 1.0

            @staticmethod
            def backward(ctx, grad_output):
                return torch.sinh(grad_output)

        bwd_dispatch_ops: set[str] = set()

        class _BwdDispatch(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                bwd_dispatch_ops.add(str(func))
                return func(*args, **(kwargs or {}))

        x_canary = torch.ones((4, 4), device=dev1, requires_grad=True)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with _BwdDispatch():
                y_canary = _CanaryFn.apply(x_canary)
                y_canary.sum().backward()
                torch.cuda.synchronize(dev1)

        prof_names = {ev.key for ev in prof.key_averages()}
        canary_in_dispatch = any("sinh" in op for op in bwd_dispatch_ops)
        canary_in_profiler = any("sinh" in k for k in prof_names)
        assert canary_in_dispatch, f"TorchDispatchMode missed backward canary! saw={sorted(bwd_dispatch_ops)}"
        assert canary_in_profiler, f"torch.profiler missed backward canary! saw={sorted(prof_names)[:20]}"

        # Cross-check real zimtohrli VJP with torch.profiler
        p_prof = p_short.detach().clone().requires_grad_(True)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as zprof:
            zout = zimtohrli(p_prof, t_short, backend="torch")
            zout.sum().backward()
            torch.cuda.synchronize(dev1)
        zprof_events = list(zprof.events())
        zprof_aten = {e.name for e in zprof_events if e.name.startswith("aten::")}

    assert zprof_aten, "torch.profiler recorded no ATen op for the zimtohrli VJP"
    unrecorded = _unrecorded_profiler_ops(zprof_events, aten_op_names)

    # Check if any recorded op is torch.ldexp (should be 0 in torchzimtohrli)
    has_ldexp = any("ldexp" in op for op in aten_op_names) or any("ldexp" in fn for fn in torch_fn_ops)

    # Device-Shift Replay Oracle under CUDA_LAUNCH_BLOCKING=1
    # Replay EVERY unique recorded CUDA ATen signature on cuda:1 with current_device == 0!
    failures: list[dict[str, Any]] = []
    if unrecorded:
        failures.append({"stage": "unrecorded_profiler_ops", "ops": unrecorded})
    replayed = 0
    for sig, (func, c_args, c_kwargs) in sorted(aten_samples.items(), key=lambda kv: str(kv[0])):
        op_name = sig[0]
        failure = _replay_aten_signature(
            func, c_args, c_kwargs, op_name=op_name, dev0=dev0, dev1=dev1
        )
        if failure is not None:
            failures.append(failure)
        else:
            replayed += 1

    for op_name, func, c_args, c_kwargs in _backward_in_place_replays(aten_samples):
        failure = _replay_aten_signature(
            func, c_args, c_kwargs, op_name=op_name, dev0=dev0, dev1=dev1
        )
        if failure is not None:
            failures.append(failure)

    # Clean control: aten.add.Tensor replayed through the exact same oracle helper
    a1 = torch.linspace(0.1, 1.0, 64, device=dev1)
    b1 = torch.linspace(1.0, 2.0, 64, device=dev1)
    clean_failure = _replay_aten_signature(
        torch.ops.aten.add.Tensor,
        (a1, b1),
        {},
        op_name="aten.add.Tensor",
        dev0=dev0,
        dev1=dev1,
    )
    clean_control_ok = clean_failure is None
    assert clean_control_ok, f"aten.add.Tensor clean control failed: {clean_failure}"

    # The autograd engine accumulates gradients in place, which the census mode never sees.
    accumulate_failure = _replay_aten_signature(
        torch.ops.aten.add_.Tensor,
        (a1, b1),
        {},
        op_name="aten.add_.Tensor",
        dev0=dev0,
        dev1=dev1,
    )
    if accumulate_failure is not None:
        failures.append(accumulate_failure)

    if failures:
        return {
            "status": "FAIL",
            "torch_fn_count": len(torch_fn_ops),
            "aten_unique_ops": len(aten_op_names),
            "aten_unique_signatures_replayed": replayed,
            "profiler_aten_count": len(zprof_aten),
            "has_ldexp": has_ldexp,
            "canary_backward_dispatch": canary_in_dispatch,
            "canary_backward_profiler": canary_in_profiler,
            "clean_control_ok": clean_control_ok,
            "failures": failures,
        }

    return {
        "status": "PASS",
        "torch_fn_count": len(torch_fn_ops),
        "aten_unique_ops": len(aten_op_names),
        "aten_unique_signatures_replayed": replayed,
        "profiler_aten_count": len(zprof_aten),
        "has_ldexp": has_ldexp,
        "canary_backward_dispatch": canary_in_dispatch,
        "canary_backward_profiler": canary_in_profiler,
        "clean_control_ok": clean_control_ok,
        "sample_aten_ops": sorted(aten_op_names)[:25],
    }


def _subcell_p0_2_ldexp_control() -> dict[str, Any]:
    """Isolated IMA-capable subprocess: record aten.ldexp and replay through _replay_aten_signature."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    _verify_two_distinct_gpus()
    dev0, dev1 = torch.device("cuda", 0), torch.device("cuda", 1)

    # This control depends on a live PyTorch defect. Once torch.ldexp honours its input
    # device, it reports UNEXPECTED_MATCH and fails, and another live control must replace it.
    recorded: list[tuple[Any, Any, Any, str]] = []

    class _RecordLdexp(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            op_name = str(func)
            if "ldexp" in op_name and not recorded:
                recorded.append((func, *_clone_call(args, kwargs), op_name))
            return func(*args, **kwargs)

    with torch.cuda.device(dev1):
        x = torch.linspace(0.5, 1.5, 4096, device=dev1, dtype=torch.float32)
        e = torch.full((4096,), 3, device=dev1, dtype=torch.int32)
        with _RecordLdexp():
            _ = torch.ldexp(x, e)
        torch.cuda.synchronize(dev1)

    assert recorded, "TorchDispatchMode failed to record aten.ldexp!"
    func, c_args, c_kwargs, op_name = recorded[0]

    # Meta-control: if TORCHZIMTOHRLI_TEST_PATCH_LDEXP=1, wrap op in with torch.cuda.device(dev1)
    # so the replay succeeds cleanly and MUST produce UNEXPECTED_MATCH (rc=1).
    if os.environ.get("TORCHZIMTOHRLI_TEST_PATCH_LDEXP") == "1":
        raw_func = func

        def _patched_func(*a, **kw):
            with torch.cuda.device(dev1):
                return raw_func(*a, **kw)

        replay_func = _patched_func
    else:
        replay_func = func

    failure = _replay_aten_signature(
        replay_func, c_args, c_kwargs, op_name=op_name, dev0=dev0, dev1=dev1
    )
    if failure is None:
        return {
            "status": "UNEXPECTED_MATCH",
            "op": op_name,
            "stage": None,
            "caught": False,
            "error": None,
        }
    stage = failure.get("stage")
    if stage == "shifted":
        status = "CAUGHT_EXCEPTION"
    elif stage in {"ulp", "device", "alloc_on_dev0"}:
        status = "CAUGHT_MISMATCH"
    else:
        status = "UNEXPECTED_FAILURE"
    return {
        "status": status,
        "op": op_name,
        "stage": stage,
        "caught": status in {"CAUGHT_EXCEPTION", "CAUGHT_MISMATCH"},
        "error": failure.get("error"),
    }


# ---------------------------------------------------------------------------
# Subcell P0.3: Capture-Query Correctness (_cuda_fused.py:385)
# ---------------------------------------------------------------------------


def _subcell_p0_3() -> dict[str, Any]:
    import torch
    from torchzimtohrli import Zimtohrli, _alignment, _cuda_fused, zimtohrli
    from torchzimtohrli._api import distance, distance_batch

    _verify_two_distinct_gpus()
    dev0, dev1 = torch.device("cuda", 0), torch.device("cuda", 1)
    p_cpu, t_cpu = _audio_pair_cpu(301, batch=2, samples=4513, severe=True)
    p1, t1 = p_cpu.to(dev1), t_cpu.to(dev1)
    pcm1 = torch.cat((t1, p1), dim=0).contiguous()
    grid1 = torch.rand((2, 8, 8), device=dev1, dtype=torch.float64) + 0.1

    # Warm kernels and allocators on both devices before capture
    with torch.cuda.device(dev1):
        base_fused = zimtohrli(p1, t1, backend="cuda_fused")
        base_torch = zimtohrli(p1, t1, backend="torch")
        base_dist = distance(t1[0], p1[0])
        base_batch = distance_batch(t1[:, None, :], p1[:, None, :])
        _ = _alignment._cuda_walk(grid1)
    buf0 = torch.zeros((16,), device=dev0)
    s0 = torch.cuda.Stream(device=dev0)
    s1 = torch.cuda.Stream(device=dev1)
    with torch.cuda.stream(s0):
        _ = buf0 + 1.0
    with torch.cuda.stream(s1):
        _ = p1 + 0.0
    torch.cuda.synchronize(dev0)
    torch.cuda.synchronize(dev1)

    # Scenario A: cuda:1 is capturing while current_device == 0
    scenario_a_calls = [
        ("zimt_fused", lambda: zimtohrli(p1, t1, backend="cuda_fused")),
        ("zimt_torch", lambda: zimtohrli(p1, t1, backend="torch")),
        ("zimt_auto", lambda: zimtohrli(p1, t1, backend="auto")),
        ("distance", lambda: distance(t1[0], p1[0])),
        ("distance_batch", lambda: distance_batch(t1[:, None, :], p1[:, None, :])),
        ("frontend", lambda: _cuda_fused.frontend(pcm1)),
        ("cuda_walk", lambda: _alignment._cuda_walk(grid1)),
    ]
    scenario_a_rejected = []
    for label, fn in scenario_a_calls:
        g1 = torch.cuda.CUDAGraph()
        raised = False
        cur_after_exc = None
        try:
            with torch.cuda.graph(g1, stream=s1):
                with torch.cuda.device(0):
                    assert torch.cuda.current_device() == 0
                    try:
                        fn()
                    except RuntimeError as exc:
                        cur_after_exc = torch.cuda.current_device()
                        if "does not support CUDA graph capture" in str(exc):
                            raised = True
                        raise
        except RuntimeError as exc:
            if "does not support CUDA graph capture" not in str(exc):
                raise
        assert raised, f"Scenario A ({label}): expected graph capture RuntimeError!"
        assert cur_after_exc == 0, f"Scenario A ({label}): current_device drifted to {cur_after_exc}"
        torch.cuda.set_device(0)
        assert not torch.cuda.is_current_stream_capturing()
        with torch.cuda.device(dev1):
            assert not torch.cuda.is_current_stream_capturing()
        scenario_a_rejected.append(label)

    # Scenario B1: cuda:0 capturing (capture_error_mode="relaxed") on same thread while
    # full public eager cuda:1 calls + frontend + _cuda_walk run (incl. host-validated _check_samples).
    base_drive, base_energy = _cuda_fused.frontend(pcm1)
    base_paths, base_lengths, _ = _alignment._cuda_walk(grid1)
    torch.cuda.synchronize(dev1)
    metric1 = Zimtohrli(backend="cuda_fused").to(dev1)
    torch.cuda.set_device(0)
    g0 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g0, stream=s0, capture_error_mode="relaxed"):
        assert torch.cuda.current_device() == 0
        assert torch.cuda.is_current_stream_capturing()
        buf0.add_(1.0)
        d1_out, e1_out = _cuda_fused.frontend(pcm1)
        assert torch.cuda.current_device() == 0
        out_f = zimtohrli(p1, t1, backend="cuda_fused")
        assert torch.cuda.current_device() == 0
        out_t = zimtohrli(p1, t1, backend="torch")
        assert torch.cuda.current_device() == 0
        out_d = distance(t1[0], p1[0])
        assert torch.cuda.current_device() == 0
        out_b = distance_batch(t1[:, None, :], p1[:, None, :])
        assert torch.cuda.current_device() == 0
        metric1.update(p1, t1)
        assert torch.cuda.current_device() == 0
        out_m = metric1.compute()
        assert torch.cuda.current_device() == 0
    g0.replay()
    torch.cuda.synchronize(dev0)
    torch.cuda.synchronize(dev1)
    assert buf0[0].item() == 1.0, f"cuda:0 relaxed graph replay failed: {buf0[0].item()}"
    _assert_bit_equal(d1_out, base_drive, "ScenarioB_relaxed_drive")
    _assert_bit_equal(e1_out, base_energy, "ScenarioB_relaxed_energy")
    _assert_bit_equal(out_f, base_fused, "ScenarioB_relaxed_fused")
    _assert_bit_equal(out_t, base_torch, "ScenarioB_relaxed_torch")
    _assert_bit_equal(out_d, base_dist, "ScenarioB_relaxed_dist")
    _assert_bit_equal(out_b, base_batch, "ScenarioB_relaxed_batch")
    _assert_bit_equal(out_m, base_fused.double().mean().to(torch.float32), "ScenarioB_relaxed_metric")

    # Scenario B2: cuda:0 capturing under default capture_error_mode="global" while eager
    # pure-device cuda:1 kernel (_alignment._cuda_walk, zero H2D/D2H sync) runs.
    buf0.zero_()
    torch.cuda.set_device(0)
    g0_glob = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g0_glob, stream=s0):
        assert torch.cuda.current_device() == 0
        assert torch.cuda.is_current_stream_capturing()
        buf0.add_(2.0)
        wp1, wl1, _ = _alignment._cuda_walk(grid1)
        assert torch.cuda.current_device() == 0
    g0_glob.replay()
    torch.cuda.synchronize(dev0)
    torch.cuda.synchronize(dev1)
    assert buf0[0].item() == 2.0
    _assert_bit_equal(wp1, base_paths, "ScenarioB_global_paths")
    _assert_bit_equal(wl1, base_lengths, "ScenarioB_global_lengths")

    # Scenario B3: cross-thread capture_error_mode="thread_local" on cuda:0 while Thread 1
    # runs full public zimtohrli(p1, t1) on cuda:1 with current_device == 0.
    import threading

    b_ready = threading.Barrier(2, timeout=30.0)
    b_done = threading.Barrier(2, timeout=30.0)
    t_err: list[BaseException] = []
    t_out: list[torch.Tensor] = []

    def _eager_dev1_thread():
        try:
            torch.cuda.set_device(0)
            b_ready.wait()
            res = zimtohrli(p1, t1, backend="cuda_fused")
            assert torch.cuda.current_device() == 0
            t_out.append(res)
            b_done.wait()
        except BaseException as exc:
            t_err.append(exc)
            b_ready.abort()
            b_done.abort()

    th = threading.Thread(target=_eager_dev1_thread)
    th.start()
    buf0.zero_()
    torch.cuda.set_device(0)
    g0_tl = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g0_tl, stream=s0, capture_error_mode="thread_local"):
        buf0.add_(3.0)
        b_ready.wait()
        b_done.wait()
    th.join(timeout=30.0)
    assert not th.is_alive() and not t_err, f"Scenario B3 thread error: {t_err!r}"
    g0_tl.replay()
    torch.cuda.synchronize(dev0)
    torch.cuda.synchronize(dev1)
    assert buf0[0].item() == 3.0
    _assert_bit_equal(t_out[0], base_fused, "ScenarioB_thread_local_fused")

    # Planted negative control: bare unguarded is_current_stream_capturing()
    # Direction 1 (Scenario A): while cuda:1 captures and cur=0, bare query returns False (MISSES capture!)
    g1_ctrl = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1_ctrl, stream=s1):
        _ = p1 + 0.0
        with torch.cuda.device(0):
            bare_sees_capture_on_dev1 = torch.cuda.is_current_stream_capturing()
            guarded_raised_direct = False
            try:
                _cuda_fused._check_not_capturing(dev1)
            except RuntimeError as exc:
                if "does not support CUDA graph capture" in str(exc):
                    guarded_raised_direct = True
                else:
                    raise
    assert not bare_sees_capture_on_dev1, "Bare query unexpectedly saw dev1 capture while cur=0"
    assert guarded_raised_direct, "Direct _check_not_capturing(dev1) failed to catch dev1 capture while cur=0"

    # Direction 2 (Scenario B): while cuda:0 captures (current_device == 0), a bare unguarded
    # is_current_stream_capturing() FALSELY raises for eager cuda:1, whereas the real guarded
    # _check_not_capturing(dev1) passes cleanly.
    bare_false_reject = False
    guarded_allowed_dev1 = False
    g0_ctrl = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g0_ctrl, stream=s0, capture_error_mode="relaxed"):
        buf0.add_(1.0)
        assert torch.cuda.current_device() == 0
        # Guarded query for dev1 must NOT raise while cuda:0 is capturing.
        _cuda_fused._check_not_capturing(dev1)
        guarded_allowed_dev1 = True
        assert torch.cuda.current_device() == 0
        # Bare unguarded query falsely sees cuda:0's capture and raises!
        try:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(_cuda_fused._GRAPH_CAPTURE_UNSUPPORTED)
        except RuntimeError as exc:
            if "does not support CUDA graph capture" in str(exc):
                bare_false_reject = True
            else:
                raise
    assert guarded_allowed_dev1, "Guarded _check_not_capturing(dev1) falsely rejected eager cuda:1!"
    assert bare_false_reject, "Planted bare query control did NOT falsely reject eager cuda:1!"

    return {
        "status": "PASS",
        "scenario_a_rejected": scenario_a_rejected,
        "scenario_b_relaxed_passed": True,
        "scenario_b_global_fused_passed": True,
        "scenario_b_thread_local_passed": True,
        "controls": {
            "bare_missed_dev1_capture": not bare_sees_capture_on_dev1,
            "guarded_direct_caught_dev1_capture": guarded_raised_direct,
            "guarded_allowed_eager_dev1": guarded_allowed_dev1,
            "bare_false_rejected_eager_dev1": bare_false_reject,
        },
    }


# ---------------------------------------------------------------------------
# Subcell P0.4: Mixed-Device Input Guard (D5) + Zero Context Poisoning
# ---------------------------------------------------------------------------


def _subcell_p0_4() -> dict[str, Any]:
    import torch
    from torchzimtohrli import Zimtohrli, _inputs, zimtohrli
    from torchzimtohrli._api import distance, distance_batch

    _verify_two_distinct_gpus()
    dev0, dev1 = torch.device("cuda", 0), torch.device("cuda", 1)
    p_cpu, t_cpu = _audio_pair_cpu(401, batch=2, samples=4513, severe=True)
    p0, t0 = p_cpu.to(dev0), t_cpu.to(dev0)
    p1, t1 = p_cpu.to(dev1), t_cpu.to(dev1)

    # Pre-test healthy baselines
    torch.cuda.set_device(0)
    base0_f = zimtohrli(p0, t0, backend="cuda_fused")
    base0_t = zimtohrli(p0, t0, backend="torch")
    base1_f = zimtohrli(p1, t1, backend="cuda_fused")
    base1_t = zimtohrli(p1, t1, backend="torch")
    torch.cuda.synchronize(dev0)
    torch.cuda.synchronize(dev1)

    m0 = Zimtohrli(backend="cuda_fused").to(dev0)
    m1 = Zimtohrli(backend="cuda_fused").to(dev1)

    cases = [
        ("zimt_auto_0_1", lambda: zimtohrli(p0, t1, backend="auto"), (ValueError, RuntimeError)),
        ("zimt_torch_0_1", lambda: zimtohrli(p0, t1, backend="torch"), (ValueError, RuntimeError)),
        ("zimt_fused_0_1", lambda: zimtohrli(p0, t1, backend="cuda_fused"), (ValueError, RuntimeError)),
        ("zimt_fused_1_0", lambda: zimtohrli(p1, t0, backend="cuda_fused"), (ValueError, RuntimeError)),
        ("zimt_cpu_1", lambda: zimtohrli(p_cpu, t1, backend="auto"), (ValueError, RuntimeError)),
        ("zimt_1_cpu", lambda: zimtohrli(p1, t_cpu, backend="auto"), (ValueError, RuntimeError)),
        ("dist_0_1", lambda: distance(t0[0], p1[0]), (ValueError, RuntimeError)),
        ("dist_cpu_1", lambda: distance(t_cpu[0], p1[0]), (ValueError, RuntimeError)),
        ("dist_batch_0_1", lambda: distance_batch(t0[:, None, :], p1[:, None, :]), (ValueError, RuntimeError)),
        ("metric0_upd_1_1", lambda: m0.update(p1, t1), (RuntimeError, ValueError)),
        ("metric0_fwd_1_1", lambda: m0(p1, t1), (RuntimeError, ValueError)),
        ("metric1_upd_0_1", lambda: m1.update(p0, t1), (ValueError, RuntimeError)),
        ("metric1_fwd_0_1", lambda: m1(p0, t1), (ValueError, RuntimeError)),
        ("metric0_upd_cpu", lambda: m0.update(p_cpu, t_cpu), (RuntimeError, ValueError)),
    ]

    rejected: list[dict[str, Any]] = []
    for name, fn, exc_types in cases:
        torch.cuda.set_device(0)
        caught_exc = None

        def _invoke():
            nonlocal caught_exc
            try:
                fn()
            except exc_types as exc:
                caught_exc = exc

        events = _cupti_kernel_events(_invoke)
        assert caught_exc is not None, f"D5 case {name} did NOT raise!"
        assert len(events) == 0, f"D5 case {name} launched {len(events)} CUDA kernels before raising: {events[:3]}"
        assert torch.cuda.current_device() == 0
        rejected.append({"case": name, "exc": type(caught_exc).__name__, "cuda_kernels": len(events)})

    # Verify zero CUDA context poisoning on BOTH GPUs
    torch.cuda.set_device(0)
    post0_f = zimtohrli(p0, t0, backend="cuda_fused")
    post0_t = zimtohrli(p0, t0, backend="torch")
    post1_f = zimtohrli(p1, t1, backend="cuda_fused")
    post1_t = zimtohrli(p1, t1, backend="torch")
    torch.cuda.synchronize(dev0)
    torch.cuda.synchronize(dev1)
    _assert_bit_equal(post0_f, base0_f, "post_D5_dev0_fused")
    _assert_bit_equal(post0_t, base0_t, "post_D5_dev0_torch")
    _assert_bit_equal(post1_f, base1_f, "post_D5_dev1_fused")
    _assert_bit_equal(post1_t, base1_t, "post_D5_dev1_torch")

    # Planted negative control: bypass device check in _inputs._check_pair so _check_samples
    # launches CUDA aminmax kernels on mixed-device inputs before failing downstream.
    orig_check_pair = _inputs._check_pair

    def _leaky_check_pair(reference, estimate):
        _inputs._check_samples("reference", reference)
        _inputs._check_samples("estimate", estimate)
        return reference.numel() // reference.shape[-1], reference.shape[-1]

    import torchzimtohrli.functional as _func_mod

    _inputs._check_pair = _leaky_check_pair
    _func_mod._check_pair = _leaky_check_pair
    try:
        def _invoke_leaky():
            try:
                zimtohrli(p0, t1, backend="torch")
            except (RuntimeError, ValueError):
                pass

        leaky_events = _cupti_kernel_events(_invoke_leaky)
    finally:
        _inputs._check_pair = orig_check_pair
        _func_mod._check_pair = orig_check_pair
    assert len(leaky_events) > 0, "Planted D5 leaky control did NOT trigger CUDA kernel launch detection!"

    return {
        "status": "PASS",
        "cases_rejected_before_launch": len(rejected),
        "zero_context_poisoning": True,
        "planted_leaky_kernel_count": len(leaky_events),
    }


# ---------------------------------------------------------------------------
# Subcell P0.5: Side-Stream + Cold/Warm Cache + Metric Cross-GPU Lifecycle
# ---------------------------------------------------------------------------


def _subcell_p0_5() -> dict[str, Any]:
    import torch
    from torchzimtohrli import Zimtohrli, _cuda_fused, zimtohrli

    _verify_two_distinct_gpus()
    dev0, dev1 = torch.device("cuda", 0), torch.device("cuda", 1)
    p0_cpu, t0_cpu = _audio_pair_cpu(501, batch=1, samples=4513, severe=False)
    p1_cpu, t1_cpu = _audio_pair_cpu(502, batch=2, samples=4513, severe=True)
    p_all_cpu = torch.cat((p0_cpu, p1_cpu), dim=0)
    t_all_cpu = torch.cat((t0_cpu, t1_cpu), dim=0)

    p0, t0 = p0_cpu.to(dev0), t0_cpu.to(dev0)
    p1, t1 = p1_cpu.to(dev1), t1_cpu.to(dev1)

    with torch.cuda.device(dev1):
        ref1_fused = zimtohrli(p1, t1, backend="cuda_fused")
        ref1_torch = zimtohrli(p1, t1, backend="torch")
        torch.cuda.synchronize(dev1)

    # Probe CUPTI stream IDs for default_stream(1) vs side stream s1
    s1 = torch.cuda.Stream(device=dev1)
    probe = torch.zeros(1, device=dev1)

    def _probe_stream(st):
        evs = _cupti_kernel_events(lambda: (st.synchronize(), probe.add_(1.0)) if False else _add_on(st))
        return {(d, s) for _, d, s in evs}

    def _add_on(st):
        with torch.cuda.stream(st):
            probe.add_(1.0)

    def_pairs = _probe_stream(torch.cuda.default_stream(dev1))
    s1_pairs = _probe_stream(s1)
    assert len(def_pairs) == 1 and len(s1_pairs) == 1
    def_dev, def_sid = next(iter(def_pairs))
    s1_dev, s1_sid = next(iter(s1_pairs))
    assert def_dev == 1 and s1_dev == 1 and def_sid != s1_sid

    # Delayed default_stream(1) + side-stream s1 while current_device == 0 (COLD then WARM!)
    delay_a = torch.randn((512, 512), device=dev1)
    delay_b = torch.randn((512, 512), device=dev1)
    stream_results = {}
    for phase in ("cold", "warm"):
        if phase == "cold":
            _cuda_fused.available.cache_clear()
            _cuda_fused._kernels.cache_clear()

        def _run_side_stream():
            torch.cuda.set_device(0)
            # Queue busy work on default_stream(1) first
            with torch.cuda.stream(torch.cuda.default_stream(dev1)):
                _ = delay_a @ delay_b
            # Run zimtohrli on side stream s1 while current_device == 0
            with torch.cuda.stream(s1), torch.cuda.device(0):
                assert torch.cuda.current_device() == 0
                assert torch.cuda.current_stream(dev1) == s1
                out_f = zimtohrli(p1, t1, backend="cuda_fused")
                assert torch.cuda.current_device() == 0
                out_t = zimtohrli(p1, t1, backend="torch")
                assert torch.cuda.current_device() == 0
                _assert_bit_equal(out_f, ref1_fused, f"side_stream_{phase}_fused")
                _assert_bit_equal(out_t, ref1_torch, f"side_stream_{phase}_torch")

        events = _cupti_kernel_events(_run_side_stream)
        fused_events = [(n, d, s) for n, d, s in events if n in ("fir", "resonate", "bank", "walk")]
        assert len(fused_events) >= 4, f"Missing fused kernels in {phase} side-stream trace"
        wrong = [(n, d, s) for n, d, s in fused_events if d != 1 or s != s1_sid]
        assert not wrong, f"Side-stream {phase} launched fused kernels on wrong (dev, stream): {wrong}"
        # Also verify NO kernel ran on device 0
        dev0_events = [e for e in events if e[1] == 0]
        assert not dev0_events, f"Side-stream {phase} leaked kernels onto cuda:0: {dev0_events[:5]}"
        stream_results[phase] = {"fused_launches": len(fused_events), "total_kernels": len(events)}

    # Planted side-stream negative control: submit on default_stream(1) -> must fail s1_sid assertion
    def _run_on_default_stream():
        torch.cuda.set_device(0)
        with torch.cuda.stream(torch.cuda.default_stream(dev1)), torch.cuda.device(0):
            _ = zimtohrli(p1, t1, backend="cuda_fused")

    ctrl_events = _cupti_kernel_events(_run_on_default_stream)
    ctrl_fused = [(n, d, s) for n, d, s in ctrl_events if n in ("fir", "resonate", "bank", "walk")]
    ctrl_wrong = [e for e in ctrl_fused if e[2] != s1_sid]
    assert len(ctrl_wrong) >= 4, "Planted default_stream control did NOT fail s1 stream check!"

    # Metric mid-epoch .to("cuda:1") lifecycle + cross-GPU merge_state while current_device == 0
    torch.cuda.set_device(0)
    expected_all = zimtohrli(p_all_cpu.to(dev0), t_all_cpu.to(dev0), backend="cuda_fused").double().mean().to(torch.float32)

    m = Zimtohrli(backend="cuda_fused").to(dev0)
    m.update(p0, t0)
    assert m.total.item() == 1 and m.device == dev0
    # Move mid-epoch to cuda:1 while current_device == 0
    m.to(dev1)
    assert torch.cuda.current_device() == 0
    assert m.device == dev1
    assert m.sum_distance.device == dev1 and m.sum_distance.dtype == torch.float64
    assert m.total.device == dev1 and m.total.dtype == torch.int64
    assert m._defaults["sum_distance"].device == dev1
    assert m._defaults["total"].device == dev1

    m.update(p1, t1)
    assert torch.cuda.current_device() == 0
    assert m.total.item() == 3
    val = m.compute()
    assert torch.cuda.current_device() == 0
    assert val.device == dev1 and val.dtype == torch.float32
    _assert_bit_equal(val, expected_all, "mid_epoch_to_cuda1_compute")

    m.reset()
    assert torch.cuda.current_device() == 0
    assert m.total.item() == 0 and m.sum_distance.device == dev1
    assert m.sum_distance.dtype == torch.float64 and m.total.dtype == torch.int64

    # Cross-GPU merge_state (cuda:0 -> cuda:1 and cuda:1 -> cuda:0) while current_device == 0
    m0 = Zimtohrli(backend="cuda_fused").to(dev0)
    m1 = Zimtohrli(backend="cuda_fused").to(dev1)
    m0.update(p0, t0)
    m1.update(p1, t1)
    r1 = m1.clone()
    r1.merge_state(m0)
    assert torch.cuda.current_device() == 0
    _assert_bit_equal(r1.compute(), expected_all, "merge_0_into_1")
    r0 = m0.clone()
    r0.merge_state(m1)
    assert torch.cuda.current_device() == 0
    _assert_bit_equal(r0.compute(), expected_all, "merge_1_into_0")

    # Planted metric negative control: omitting .to(dev1) raises RuntimeError
    m_unmoved = Zimtohrli(backend="cuda_fused").to(dev0)
    m_unmoved.update(p0, t0)
    omitted_move_caught = False
    try:
        m_unmoved.update(p1, t1)
    except RuntimeError as exc:
        if "metric.to" in str(exc):
            omitted_move_caught = True
        else:
            raise
    assert omitted_move_caught

    return {
        "status": "PASS",
        "stream_ids": {"default_dev1": def_sid, "side_s1": s1_sid},
        "stream_results": stream_results,
        "mid_epoch_to_cuda1_ok": True,
        "cross_gpu_merge_ok": True,
        "controls": {
            "default_stream_caught": len(ctrl_wrong) >= 4,
            "omitted_move_caught": omitted_move_caught,
        },
    }


# ---------------------------------------------------------------------------
# Subcell P0.6: 2-Rank Real NCCL DDP Smoke (mp.spawn, 60s watchdog)
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _nccl_worker(rank: int, world_size: int, port: int, set_device: bool, out_dir: str) -> None:
    import torch
    import torch.distributed as dist
    from torchzimtohrli import Zimtohrli, zimtohrli

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
    os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"

    dev = torch.device("cuda", rank)
    if set_device:
        torch.cuda.set_device(rank)
    else:
        # Deliberately keep current_device == 0 on rank 1!
        torch.cuda.set_device(0)

    init_kwargs: dict[str, Any] = {
        "backend": "nccl",
        "init_method": f"tcp://127.0.0.1:{port}",
        "rank": rank,
        "world_size": world_size,
        "timeout": datetime.timedelta(seconds=60),
    }
    if set_device:
        init_kwargs["device_id"] = dev
    dist.init_process_group(**init_kwargs)
    try:
        # Build 4 distinct waveforms (2 mild + 2 severe) so unweighted != weighted mean!
        p_a, t_a = _audio_pair_cpu(601, batch=1, samples=4513, severe=False)
        p_b, t_b = _audio_pair_cpu(602, batch=3, samples=4513, severe=True)
        p_all = torch.cat((p_a, p_b), dim=0)
        t_all = torch.cat((t_a, t_b), dim=0)

        # Single-GPU concatenated reference on this rank's device
        ref_scores = zimtohrli(p_all.to(dev), t_all.to(dev), backend="cuda_fused")
        ref_all = ref_scores.double().mean().to(torch.float32)
        ref_rank0_unequal = ref_scores[:1].double().mean().to(torch.float32)
        ref_rank1_unequal = ref_scores[1:].double().mean().to(torch.float32)
        unweighted = (ref_rank0_unequal + ref_rank1_unequal) / 2.0
        assert abs(ref_all.item() - unweighted.item()) > 1e-3, (
            f"Fixture separation too small: weighted={ref_all.item()} unweighted={unweighted.item()}"
        )

        # Second distinct batch for reset() + recompute
        p2_all, t2_all = _audio_pair_cpu(603, batch=4, samples=4513, severe=False)
        ref2_scores = zimtohrli(p2_all.to(dev), t2_all.to(dev), backend="cuda_fused")
        ref2_all = ref2_scores.double().mean().to(torch.float32)
        assert abs(ref2_all.item() - ref_all.item()) > 1e-3

        checks: dict[str, Any] = {"rank": rank, "set_device": set_device}

        # 1. Equal batches (2 per rank)
        m = Zimtohrli(backend="cuda_fused").to(dev)
        loc_p = p_all[:2] if rank == 0 else p_all[2:]
        loc_t = t_all[:2] if rank == 0 else t_all[2:]
        m.update(loc_p.to(dev), loc_t.to(dev))
        eq_val = m.compute()
        assert eq_val.device == dev and eq_val.dtype == torch.float32
        torch.testing.assert_close(eq_val, ref_all, rtol=1e-6, atol=1e-6)
        checks["equal_batches"] = float(eq_val.item())

        # 2. Unequal batches (rank 0: 1, rank 1: 3) + float64/int64 preservation across .half()/.bfloat16()
        m.reset()
        assert m.total.item() == 0
        loc_p_u = p_all[:1] if rank == 0 else p_all[1:]
        loc_t_u = t_all[:1] if rank == 0 else t_all[1:]
        m.half()
        m.bfloat16()
        assert m.sum_distance.dtype == torch.float64 and m.total.dtype == torch.int64
        m.update(loc_p_u.to(dev), loc_t_u.to(dev))
        assert m.sum_distance.dtype == torch.float64 and m.total.dtype == torch.int64
        uneq_val = m.compute()
        assert uneq_val.device == dev and uneq_val.dtype == torch.float32
        torch.testing.assert_close(uneq_val, ref_all, rtol=1e-6, atol=1e-6)
        # Planted unweighted-mean control: verify assertion rejects naive unweighted average
        unweighted_rejected = False
        try:
            torch.testing.assert_close(unweighted, ref_all, rtol=1e-5, atol=1e-5)
        except AssertionError:
            unweighted_rejected = True
        assert unweighted_rejected
        checks["unequal_batches"] = float(uneq_val.item())
        checks["unweighted_rejected"] = unweighted_rejected

        # 3. Empty rank 0 (only rank 1 updates)
        m.reset()
        if rank == 1:
            m.update(p_all[1:3].to(dev), t_all[1:3].to(dev))
        empty0_val = m.compute()
        expected_e0 = ref_scores[1:3].double().mean().to(torch.float32)
        torch.testing.assert_close(empty0_val, expected_e0, rtol=1e-6, atol=1e-6)
        checks["empty_rank0"] = float(empty0_val.item())

        # 4. Empty rank 1 (only rank 0 updates)
        m.reset()
        if rank == 0:
            m.update(p_all[:2].to(dev), t_all[:2].to(dev))
        empty1_val = m.compute()
        expected_e1 = ref_scores[:2].double().mean().to(torch.float32)
        torch.testing.assert_close(empty1_val, expected_e1, rtol=1e-6, atol=1e-6)
        checks["empty_rank1"] = float(empty1_val.item())

        # 5. sync_on_compute=False vs True
        m_nosync = Zimtohrli(backend="cuda_fused", sync_on_compute=False).to(dev)
        m_nosync.update(loc_p_u.to(dev), loc_t_u.to(dev))
        local_only = m_nosync.compute()
        expected_local = ref_rank0_unequal if rank == 0 else ref_rank1_unequal
        torch.testing.assert_close(local_only, expected_local, rtol=1e-6, atol=1e-6)
        assert abs(local_only.item() - ref_all.item()) > 1e-3
        checks["nosync_local"] = float(local_only.item())

        # 6. reset() + recompute on second distinct batch (including dist_sync_on_step=True)
        m_step = Zimtohrli(backend="cuda_fused", dist_sync_on_step=True).to(dev)
        step1 = m_step(loc_p_u.to(dev), loc_t_u.to(dev))
        torch.testing.assert_close(step1, ref_all, rtol=1e-6, atol=1e-6)
        m_step.reset()
        loc_p2 = p2_all[:1] if rank == 0 else p2_all[1:]
        loc_t2 = t2_all[:1] if rank == 0 else t2_all[1:]
        step2 = m_step(loc_p2.to(dev), loc_t2.to(dev))
        torch.testing.assert_close(step2, ref2_all, rtol=1e-6, atol=1e-6)
        comp2 = m_step.compute()
        torch.testing.assert_close(comp2, ref2_all, rtol=1e-6, atol=1e-6)
        checks["reset_recompute_step"] = float(comp2.item())

        # 7. Check ambient current_device preservation when set_device=False!
        if not set_device:
            cur_after = torch.cuda.current_device()
            assert cur_after == 0, f"Rank {rank} without set_device drifted current_device to {cur_after}"
            checks["current_device_preserved_0"] = True

        with torch.cuda.device(dev):
            dist.barrier(device_ids=[rank])

        # 8. Planted CPU-state negative control (after barrier so it cannot perturb collectives)
        if set_device:
            m_cpu = Zimtohrli(backend="torch")  # deliberately left on CPU!
            cpu_reject_cuda = False
            try:
                m_cpu.update(loc_p.to(dev), loc_t.to(dev))
            except RuntimeError as exc:
                if "metric.to" in str(exc):
                    cpu_reject_cuda = True
                else:
                    raise
            assert cpu_reject_cuda, "CPU metric did not reject CUDA inputs"

            # CPU metric updated with CPU tensors must fail NCCL all_reduce/sync on compute()!
            m_cpu.update(loc_p, loc_t)
            nccl_reject_cpu = False
            try:
                _ = m_cpu.compute()
            except RuntimeError:
                nccl_reject_cpu = True
            assert nccl_reject_cpu, "NCCL unexpectedly succeeded on CPU metric state!"
            checks["cpu_state_controls"] = {
                "cpu_metric_rejected_cuda_inputs": cpu_reject_cuda,
                "nccl_rejected_cpu_state": nccl_reject_cpu,
            }

        Path(out_dir, f"rank_{rank}.json").write_text(json.dumps(checks, sort_keys=True), encoding="utf-8")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _subcell_p0_6_nccl(set_device: bool) -> dict[str, Any]:
    import torch
    import torch.multiprocessing as mp

    _verify_two_distinct_gpus()
    if not torch.distributed.is_available() or not torch.distributed.is_nccl_available():
        raise RuntimeError("torch.distributed NCCL backend is unavailable")

    port = _free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        mp.spawn(
            _nccl_worker,
            args=(2, port, set_device, tmpdir),
            nprocs=2,
            join=True,
        )
        r0 = json.loads(Path(tmpdir, "rank_0.json").read_text(encoding="utf-8"))
        r1 = json.loads(Path(tmpdir, "rank_1.json").read_text(encoding="utf-8"))
    return {
        "status": "PASS",
        "set_device": set_device,
        "rank0": r0,
        "rank1": r1,
    }


def _dispatch_subcell(name: str) -> int:
    handlers = {
        "p0_1": _subcell_p0_1,
        "p0_2_census": _subcell_p0_2_census_and_replay,
        "p0_2_ldexp_ctrl": _subcell_p0_2_ldexp_control,
        "p0_3": _subcell_p0_3,
        "p0_4": _subcell_p0_4,
        "p0_5": _subcell_p0_5,
        "p0_6_std": lambda: _subcell_p0_6_nccl(True),
        "p0_6_no_set_device": lambda: _subcell_p0_6_nccl(False),
    }
    if name not in handlers:
        raise ValueError(f"Unknown subcell {name!r}")
    payload = handlers[name]()
    _emit_subcell(name, payload)
    return 0 if payload.get("status", "PASS") in ("PASS", "CAUGHT_EXCEPTION", "CAUGHT_MISMATCH") else 1


def run_worker(cells: list[str], *, run_pytest: str | None = None, check_dist: bool = False) -> int:
    hw = _verify_two_distinct_gpus()
    print("MULTIGPU_HW " + json.dumps(hw, sort_keys=True), flush=True)

    report: dict[str, Any] = {"hardware": hw, "cells": {}}
    overall_ok = True

    if "p0_1" in cells:
        res = _run_subcell("p0_1", timeout=120)
        report["cells"]["p0_1"] = res
        ok = res["returncode"] == 0 and (res["payload"] or {}).get("status") == "PASS"
        print(f"[P0.1] ok={ok} rc={res['returncode']} elapsed={res['elapsed_s']}s", flush=True)
        if not ok:
            print(res["stdout_tail"], res["stderr_tail"], flush=True)
            overall_ok = False

    if "p0_2" in cells:
        res_c = _run_subcell("p0_2_census", timeout=150, extra_env={"CUDA_LAUNCH_BLOCKING": "1"})
        res_l = _run_subcell("p0_2_ldexp_ctrl", timeout=60, extra_env={"CUDA_LAUNCH_BLOCKING": "1"})
        res_l_patched = _run_subcell(
            "p0_2_ldexp_ctrl",
            timeout=60,
            extra_env={"CUDA_LAUNCH_BLOCKING": "1", "TORCHZIMTOHRLI_TEST_PATCH_LDEXP": "1"},
        )
        c_ok = res_c["returncode"] == 0 and (res_c["payload"] or {}).get("status") == "PASS"
        l_caught = _is_ldexp_control_caught(res_l)
        # Verify the control gate FAILS (returns False) when torch.ldexp is patched to behave correctly!
        l_patched_rejected = (
            not _is_ldexp_control_caught(res_l_patched)
            and res_l_patched["returncode"] == 1
            and (res_l_patched["payload"] or {}).get("status") == "UNEXPECTED_MATCH"
        )
        ok = c_ok and l_caught and l_patched_rejected
        report["cells"]["p0_2"] = {
            "census_replay": res_c,
            "ldexp_control": res_l,
            "ldexp_caught": l_caught,
            "ldexp_patched_meta_control": res_l_patched,
            "ldexp_patched_rejected": l_patched_rejected,
        }
        print(
            f"[P0.2] ok={ok} census_ok={c_ok} ldexp_caught={l_caught} "
            f"ldexp_patched_rejected={l_patched_rejected} "
            f"elapsed={res_c['elapsed_s'] + res_l['elapsed_s'] + res_l_patched['elapsed_s']:.2f}s",
            flush=True,
        )
        if not ok:
            print("CENSUS:", res_c["stdout_tail"], res_c["stderr_tail"], flush=True)
            print("LDEXP:", res_l["stdout_tail"], res_l["stderr_tail"], flush=True)
            print("LDEXP_PATCHED:", res_l_patched["stdout_tail"], res_l_patched["stderr_tail"], flush=True)
            overall_ok = False

    if "p0_3" in cells:
        res = _run_subcell("p0_3", timeout=90)
        report["cells"]["p0_3"] = res
        ok = res["returncode"] == 0 and (res["payload"] or {}).get("status") == "PASS"
        print(f"[P0.3] ok={ok} rc={res['returncode']} elapsed={res['elapsed_s']}s", flush=True)
        if not ok:
            print(res["stdout_tail"], res["stderr_tail"], flush=True)
            overall_ok = False

    if "p0_4" in cells:
        res = _run_subcell("p0_4", timeout=90, extra_env={"CUDA_LAUNCH_BLOCKING": "1"})
        report["cells"]["p0_4"] = res
        ok = res["returncode"] == 0 and (res["payload"] or {}).get("status") == "PASS"
        print(f"[P0.4] ok={ok} rc={res['returncode']} elapsed={res['elapsed_s']}s", flush=True)
        if not ok:
            print(res["stdout_tail"], res["stderr_tail"], flush=True)
            overall_ok = False

    if "p0_5" in cells:
        res = _run_subcell("p0_5", timeout=120)
        report["cells"]["p0_5"] = res
        ok = res["returncode"] == 0 and (res["payload"] or {}).get("status") == "PASS"
        print(f"[P0.5] ok={ok} rc={res['returncode']} elapsed={res['elapsed_s']}s", flush=True)
        if not ok:
            print(res["stdout_tail"], res["stderr_tail"], flush=True)
            overall_ok = False

    if "p0_6" in cells:
        res_std = _run_subcell("p0_6_std", timeout=90)
        res_nosd = _run_subcell("p0_6_no_set_device", timeout=90)
        ok_std = res_std["returncode"] == 0 and (res_std["payload"] or {}).get("status") == "PASS"
        ok_nosd = res_nosd["returncode"] == 0 and (res_nosd["payload"] or {}).get("status") == "PASS"
        ok = ok_std and ok_nosd
        report["cells"]["p0_6"] = {"standard": res_std, "no_set_device": res_nosd}
        print(
            f"[P0.6] ok={ok} std_ok={ok_std} no_set_device_ok={ok_nosd} "
            f"elapsed={res_std['elapsed_s'] + res_nosd['elapsed_s']:.2f}s",
            flush=True,
        )
        if not ok:
            print("NCCL STD:", res_std["stdout_tail"], res_std["stderr_tail"], flush=True)
            print("NCCL NO_SET_DEVICE:", res_nosd["stdout_tail"], res_nosd["stderr_tail"], flush=True)
            overall_ok = False

    if run_pytest:
        test_paths = shlex.split(run_pytest)
        env = dict(os.environ, TORCHZIMTOHRLI_MULTIGPU_REQUIRED="1")
        p = subprocess.run(
            [sys.executable, "-u", "-c", modal_cuda.PYTEST, "-q", "-rs", "-p", "no:cacheprovider", *test_paths],
            env=env,
            timeout=360,
        )
        report["pytest_rc"] = p.returncode
        if p.returncode != 0:
            overall_ok = False

    if check_dist:
        # Build sdist + wheel into /tmp/dist and verify packaging excludes tools/ and tests/
        import tarfile
        import zipfile

        dist_dir = Path("/tmp/dist_check")
        dist_dir.mkdir(parents=True, exist_ok=True)
        p_b = subprocess.run(
            [sys.executable, "-m", "uv_build", "--sdist", "--wheel", str(dist_dir)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if p_b.returncode != 0:
            # Fallback to PEP 517 build via uv_build directly
            import uv_build

            sdist_name = uv_build.build_sdist(str(dist_dir))
            wheel_name = uv_build.build_wheel(str(dist_dir))
        else:
            sdist_name = next(dist_dir.glob("*.tar.gz")).name
            wheel_name = next(dist_dir.glob("*.whl")).name
        with tarfile.open(dist_dir / sdist_name, "r:gz") as tf:
            sdist_members = tf.getnames()
        with zipfile.ZipFile(dist_dir / wheel_name, "r") as zf:
            wheel_members = zf.namelist()
        bad_sdist = [m for m in sdist_members if "/tools/" in m or "/tests/" in m]
        bad_wheel = [m for m in wheel_members if "tools/" in m or "tests/" in m or "multigpu_audit" in m]
        dist_ok = not bad_sdist and not bad_wheel
        report["dist_check"] = {
            "ok": dist_ok,
            "sdist": sdist_name,
            "wheel": wheel_name,
            "sdist_count": len(sdist_members),
            "wheel_count": len(wheel_members),
            "bad_sdist": bad_sdist,
            "bad_wheel": bad_wheel,
        }
        print("MULTIGPU_DIST_CHECK " + json.dumps(report["dist_check"], sort_keys=True), flush=True)
        if not dist_ok:
            overall_ok = False

    print("MULTIGPU_SUMMARY " + json.dumps(report, sort_keys=True), flush=True)
    return 0 if overall_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", help="40-character lowercase git commit for Modal staging")
    parser.add_argument("--gpu", choices=GPUS, default="L4:2", help="Modal GPU spec (default: L4:2)")
    parser.add_argument("--timeout", type=int, default=DEFAULT_SANDBOX_TIMEOUT,
                        help=f"Modal sandbox timeout seconds, at most {MAX_TIMEOUT}")
    parser.add_argument("--cells", default="all", help="Comma-separated P0 cells or 'all'")
    parser.add_argument("--run", action="store_true", help="Allocate the Modal GPU sandbox")
    parser.add_argument("--worker", action="store_true", help="Execute worker directly on CUDA host")
    parser.add_argument("--subcell", help="Internal: execute one isolated subcell")
    parser.add_argument("--run-pytest", default=None, help="Optional space-separated pytest paths")
    parser.add_argument("--check-dist", action="store_true", help="Verify sdist/wheel exclude tools/ and tests/")
    args = parser.parse_args()

    if args.subcell:
        return _dispatch_subcell(args.subcell)

    cells = list(ALL_CELLS) if args.cells == "all" else [c.strip() for c in args.cells.split(",") if c.strip()]
    unknown = [c for c in cells if c not in ALL_CELLS]
    if unknown:
        parser.error(f"Unknown cell(s): {unknown}; expected subset of {ALL_CELLS}")
    if not (cells or args.run_pytest or args.check_dist):
        parser.error("--cells names no cell, so the audit would check nothing")

    if args.worker:
        return run_worker(cells, run_pytest=args.run_pytest, check_dist=args.check_dist)

    if not args.commit or not re.fullmatch("[0-9a-f]{40}", args.commit):
        parser.error("--commit must be a full 40-character lowercase commit")
    if not 0 < args.timeout <= MAX_TIMEOUT:
        parser.error(f"--timeout must be between 1 and {MAX_TIMEOUT} seconds")

    with tempfile.TemporaryDirectory() as tmp:
        archive = modal_cuda.stage(args.commit, Path(tmp))
        source = f"commit={args.commit} worktree_dirty={str(worktree_dirty()).lower()}"
        print(
            f"Staged {source} ({archive.stat().st_size} bytes) for {args.gpu} "
            f"cells={','.join(cells)}",
            flush=True,
        )
        return modal_run(args, archive, source) if args.run else 0


if __name__ == "__main__":
    sys.exit(main())
