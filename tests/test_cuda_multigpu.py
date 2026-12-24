"""Multi-GPU CUDA device isolation, CUPTI verification, threading, and metric merge tests.

Part of https://github.com/turian/torchzimtohrli/issues/263 and
https://github.com/turian/torchzimtohrli/issues/246.

We verify on real multi-GPU hardware (skipped cleanly when fewer than two CUDA
devices are present):
1. Non-current ``cuda:1`` execution while ``torch.cuda.current_device() == 0``
   across ``_cuda_fused.frontend``, ``_alignment._cuda_walk(..., audit=True)``,
   and public ``zimtohrli(..., backend="cuda_fused")``, confirming current-device
   restoration, output placement, numerical parity, and CUPTI device+stream
   execution on ``cuda:1`` (with fail-closed CUPTI negative controls).
2. Per-device NVRTC module/kernel cache separation across ``cuda:0`` and
   ``cuda:1``, implicit ``torch.device("cuda")`` normalization without cache
   collision, and a fail-closed negative control collapsing ``_normalize_device``
   to ``cuda:0``.
3. Concurrent two-thread execution across ``cuda:0`` and ``cuda:1`` synchronized
   on a barrier, alternating explicit ``cuda:k`` and implicit
   ``torch.device("cuda")`` under ``torch.cuda.device(k)`` as well as cross-device
   current-device restoration.
   Gradients cover the same cases and must allocate nothing on the other device.
4. Isolated ``CUDA_VISIBLE_DEVICES=1,0`` subprocess verification.
5. Cross-GPU ``Zimtohrli.merge_state`` in both directions (``cuda:1 -> cuda:0``
   and ``cuda:0 -> cuda:1``), skipped cleanly when ``torchmetrics`` is absent.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from torchzimtohrli import _alignment, _cuda_fused
from torchzimtohrli._api import _score
from torchzimtohrli.functional import zimtohrli

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
requires_metrics = pytest.mark.skipif(
    not HAS_TORCHMETRICS, reason="requires torchzimtohrli[metrics]"
)
multigpu = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires at least 2 CUDA devices"
)

_SAMPLES = 4513  # >= 4096 (triggers fused auto path) and non-multiple of 564.


def _audio_pair(seed: int, *, batch: int = 2, samples: int = _SAMPLES, severe: bool = False):
    """Build deterministic [batch, samples] (preds, target) waveforms on CPU."""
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
        # Strong spectral mismatch + half-clip dropout produces a much larger distance (~0.01+).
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


def _local_cost_grid(seed: int, *, lanes: int = 4, size: int = 32) -> torch.Tensor:
    """Build deterministic [lanes, size, size] binary64 interior cost grids on CPU."""
    g = torch.Generator().manual_seed(seed)
    local = torch.full((lanes, size, size), float("nan"), dtype=torch.float64)
    local[:, 1:, 1:] = 0.25 + torch.rand((lanes, size - 1, size - 1), generator=g, dtype=torch.float64)
    # Create distinct low-cost corridors per seed so paths diverge across grids.
    if seed % 2 == 0:
        local[:, 1, 1:] = 0.01
    else:
        local[:, 1:, 1] = 0.01
    diag = torch.arange(1, size)
    local[:, diag, diag] = 8.0 + float(seed % 7)
    return local.contiguous()


def _rolling_walk_cpu(local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference CPU binary64 DP costs and greedy walk matching _alignment._rolling."""
    lanes, rows, cols = local.shape
    border = torch.finfo(torch.float64).max
    costs = torch.full((lanes, rows, cols), border, dtype=torch.float64)
    costs[:, 0, 0] = 0.0
    capacity = 1 if min(rows, cols) == 1 else rows + cols - 1
    paths = torch.zeros((lanes, capacity, 2), dtype=torch.long)
    lengths = torch.ones((lanes,), dtype=torch.long)
    discount = _alignment._DISCOUNT

    for lane in range(lanes):
        for r in range(1, rows):
            for c in range(1, cols):
                d = local[lane, r, c].item()
                diag = costs[lane, r - 1, c - 1].item() + discount * d
                down = costs[lane, r - 1, c].item() + d
                right = costs[lane, r, c - 1].item() + d
                costs[lane, r, c] = min(diag, min(down, right))
        i = 0
        j = 0
        count = 1
        while i + 1 < rows and j + 1 < cols:
            diag = costs[lane, i + 1, j + 1].item()
            down = costs[lane, i + 1, j].item()
            right = costs[lane, i, j + 1].item()
            if diag <= down and diag <= right:
                i += 1
                j += 1
            elif down <= right:
                i += 1
            else:
                j += 1
            paths[lane, count, 0] = i
            paths[lane, count, 1] = j
            count += 1
        lengths[lane] = count
    return paths, lengths, costs


def _handle_int(handle: object, label: str) -> int:
    """Extract a non-zero raw pointer integer from a CUDA driver handle."""
    if hasattr(handle, "value"):
        value = handle.value
        assert isinstance(value, int) and value != 0, f"expected non-zero {label}.value, got {value!r}"
        return value
    value = int(handle)  # type: ignore[arg-type]
    assert value != 0, f"expected non-zero int({label}), got {value!r}"
    return value


def _kernel_handle_ids(kernel: object) -> tuple[int, int]:
    """Return (func_handle_int, module_handle_int) from a loaded _CudaKernel."""
    func_obj = getattr(kernel, "func", None)
    if func_obj is None:
        func_obj = getattr(kernel, "_func", None)
    mod_obj = getattr(kernel, "module", None)
    if mod_obj is None:
        mod_obj = getattr(kernel, "_module", None)
    # Unwrap _CudaModule wrapper if kernel.module holds a wrapper around the CUmodule handle.
    if mod_obj is not None and not hasattr(mod_obj, "value"):
        inner = getattr(mod_obj, "_module", None)
        if inner is None:
            inner = getattr(mod_obj, "module", None)
        if inner is not None:
            mod_obj = inner
    assert func_obj is not None and mod_obj is not None, (
        f"cannot inspect CUDA driver handles on {type(kernel).__name__} "
        f"(attrs={sorted(getattr(kernel, '__dict__', ()))})"
    )
    return _handle_int(func_obj, "func"), _handle_int(mod_obj, "module")


def _assert_distinct_kernel_handles(
    kernels_a: tuple[object, ...], kernels_b: tuple[object, ...]
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Assert every kernel pair has distinct Python objects and CUDA func/module handles."""
    assert len(kernels_a) == len(kernels_b) and len(kernels_a) > 0
    pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for ka, kb in zip(kernels_a, kernels_b, strict=True):
        assert ka is not kb, "kernel objects collided across devices"
        ha = _kernel_handle_ids(ka)
        hb = _kernel_handle_ids(kb)
        assert ha[0] != hb[0], f"CUfunction handle collided across devices: {ha[0]:#x}"
        assert ha[1] != hb[1], f"CUmodule handle collided across devices: {ha[1]:#x}"
        pairs.append((ha, hb))
    return pairs


def _cupti_kernel_events(fn) -> list[tuple[str, int, int]]:
    """Record (kernel_name, device_index, cupti_stream_id) tuples via CUPTI."""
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
    for event in trace.get("traceEvents", ()):
        if event.get("cat") == "kernel":
            name = event.get("name")
            args = event.get("args", {})
            device_id = args.get("device")
            stream_id = args.get("stream")
            if isinstance(name, str) and isinstance(device_id, int) and isinstance(stream_id, int):
                events.append((name, device_id, stream_id))
    return events


def _cupti_probe_device_and_stream(
    device: torch.device, stream: torch.cuda.Stream
) -> tuple[int, int]:
    """Measure the CUPTI (device_index, stream_id) assigned to a PyTorch CUDA stream."""
    probe = torch.zeros(1, device=device)

    def _launch() -> None:
        with torch.cuda.stream(stream):
            probe.add_(1.0)

    events = _cupti_kernel_events(_launch)
    pairs = {(dev_id, sid) for _, dev_id, sid in events}
    assert len(pairs) == 1, f"expected 1 CUPTI (device, stream) for probe on {device}, got {events}"
    dev_id, sid = next(iter(pairs))
    assert dev_id == device.index, f"probe on {device} recorded CUPTI device {dev_id}"
    return dev_id, sid


def _assert_kernels_on_device_and_stream(
    expected_device: torch.device,
    expected_stream: torch.cuda.Stream,
    expected_names: tuple[str, ...],
    fn,
) -> dict[str, list[tuple[int, int]]]:
    """Assert every expected kernel launched on expected_device and expected_stream."""
    default_dev, default_sid = _cupti_probe_device_and_stream(
        expected_device, torch.cuda.default_stream(expected_device)
    )
    target_dev, target_sid = _cupti_probe_device_and_stream(expected_device, expected_stream)
    assert target_dev == expected_device.index == default_dev
    assert target_sid != default_sid, (
        f"non-default stream CUPTI id {target_sid} matched default stream {default_sid}"
    )

    events = _cupti_kernel_events(fn)
    observed: dict[str, list[tuple[int, int]]] = {name: [] for name in expected_names}
    for name, dev_id, sid in events:
        if name in observed:
            observed[name].append((dev_id, sid))

    for name in expected_names:
        launches = observed[name]
        assert launches, f"kernel {name!r} was not observed in CUPTI trace (events={events})"
        wrong_dev = [(d, s) for d, s in launches if d != target_dev]
        assert not wrong_dev, (
            f"kernel {name!r} launched on wrong CUPTI device(s) {wrong_dev}, "
            f"expected device {target_dev}"
        )
        wrong_stream = [(d, s) for d, s in launches if s != target_sid]
        assert not wrong_stream, (
            f"kernel {name!r} launched on wrong CUPTI stream(s) {wrong_stream}, "
            f"expected ({target_dev}, {target_sid}) (default stream is {default_sid})"
        )
    return observed


# ---------------------------------------------------------------------------
# 1. Non-current cuda:1 execution while current_device() == 0 + CUPTI check
# ---------------------------------------------------------------------------


@multigpu
@torch.no_grad()
def test_cuda1_execution_restores_current_device_and_matches_reference():
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    torch.cuda.set_device(0)
    assert torch.cuda.current_device() == 0

    preds_a_cpu, target_a_cpu = _audio_pair(101, severe=False)
    preds_b_cpu, target_b_cpu = _audio_pair(202, severe=True)
    ref_a_cpu = zimtohrli(preds_a_cpu, target_a_cpu, backend="torch")
    ref_b_cpu = zimtohrli(preds_b_cpu, target_b_cpu, backend="torch")
    assert torch.isfinite(ref_a_cpu).all() and torch.isfinite(ref_b_cpu).all()
    assert (ref_a_cpu - ref_b_cpu).abs().amax().item() > 1e-3

    grid0_cpu = _local_cost_grid(10)
    grid1_cpu = _local_cost_grid(11)
    walk0_ref = _rolling_walk_cpu(grid0_cpu)
    walk1_ref = _rolling_walk_cpu(grid1_cpu)
    assert not torch.equal(walk0_ref[0], walk1_ref[0])

    # Place distinct workloads on cuda:0 and cuda:1 while current_device() remains 0.
    preds0, target0 = preds_a_cpu.to(dev0), target_a_cpu.to(dev0)
    preds1, target1 = preds_b_cpu.to(dev1), target_b_cpu.to(dev1)
    pcm0 = torch.cat((target0, preds0), dim=0).contiguous()
    pcm1 = torch.cat((target1, preds1), dim=0).contiguous()
    grid0 = grid0_cpu.to(dev0)
    grid1 = grid1_cpu.to(dev1)

    # Warm cuda:0 first to ensure cuda:0 modules are already cached before cuda:1 calls.
    score0 = zimtohrli(preds0, target0, backend="cuda_fused")
    assert score0.device == dev0 and torch.cuda.current_device() == 0
    torch.testing.assert_close(score0.cpu(), ref_a_cpu, atol=1e-6, rtol=1e-5)

    # Direct frontend on cuda:1 while current_device() == 0.
    drive1, energy1 = _cuda_fused.frontend(pcm1)
    assert torch.cuda.current_device() == 0
    assert drive1.device == dev1 and energy1.device == dev1

    # Direct _cuda_walk(..., audit=True) on cuda:1 while current_device() == 0.
    paths1, lengths1, costs1 = _alignment._cuda_walk(grid1, audit=True)
    assert torch.cuda.current_device() == 0
    assert costs1 is not None
    assert paths1.device == dev1 and lengths1.device == dev1 and costs1.device == dev1
    assert torch.equal(paths1.cpu(), walk1_ref[0])
    assert torch.equal(lengths1.cpu(), walk1_ref[1])
    assert torch.equal(costs1.cpu(), walk1_ref[2])
    assert torch.equal(costs1.cpu().view(torch.int64), walk1_ref[2].view(torch.int64))
    assert not torch.equal(paths1.cpu(), walk0_ref[0])

    # Verify cuda:0 walk still matches grid0 independently.
    paths0, lengths0, costs0 = _alignment._cuda_walk(grid0, audit=True)
    assert torch.cuda.current_device() == 0 and costs0 is not None
    assert paths0.device == dev0 and torch.equal(paths0.cpu(), walk0_ref[0])

    # Public zimtohrli(..., backend="cuda_fused") and backend="auto" on cuda:1 while current_device() == 0.
    score1_fused = zimtohrli(preds1, target1, backend="cuda_fused")
    assert torch.cuda.current_device() == 0
    assert score1_fused.device == dev1
    torch.testing.assert_close(score1_fused.cpu(), ref_b_cpu, atol=1e-6, rtol=1e-5)
    assert not torch.allclose(score1_fused.cpu(), ref_a_cpu, atol=1e-4, rtol=0)

    score1_auto = zimtohrli(preds1, target1, backend="auto")
    assert torch.cuda.current_device() == 0
    assert score1_auto.device == dev1
    assert torch.equal(score1_auto, score1_fused)

    # Compare full fused diagnostics on cuda:1 against eager torch on cuda:1 while current_device() == 0.
    dist_eager1, diag_eager1 = _score(
        target1[:, None, :], preds1[:, None, :], backend="torch", diagnostics=True
    )
    assert torch.cuda.current_device() == 0 and diag_eager1 is not None
    dist_fused1, diag_fused1 = _score(
        target1[:, None, :], preds1[:, None, :], backend="cuda_fused", diagnostics=True
    )
    assert torch.cuda.current_device() == 0 and diag_fused1 is not None

    for tensor in (
        dist_fused1,
        diag_fused1.drive,
        diag_fused1.energy,
        diag_fused1.paths,
        diag_fused1.lengths,
    ):
        assert tensor.device == dev1
    assert torch.equal(drive1, diag_fused1.drive)
    assert torch.equal(energy1, diag_fused1.energy)
    torch.testing.assert_close(diag_fused1.drive, diag_eager1.drive, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(diag_fused1.energy, diag_eager1.energy, atol=1e-6, rtol=1e-5)
    assert torch.equal(diag_fused1.paths, diag_eager1.paths)
    assert torch.equal(diag_fused1.lengths, diag_eager1.lengths)
    torch.testing.assert_close(dist_fused1, dist_eager1, atol=1e-6, rtol=1e-5)

    # Same-architecture bitwise parity across cuda:0 vs cuda:1 on identical B inputs.
    if torch.cuda.get_device_capability(dev0) == torch.cuda.get_device_capability(dev1):
        score_b_on_dev0 = zimtohrli(preds_b_cpu.to(dev0), target_b_cpu.to(dev0), backend="cuda_fused")
        assert torch.equal(score1_fused.cpu(), score_b_on_dev0.cpu())
        drive_b0, energy_b0 = _cuda_fused.frontend(pcm1.to(dev0))
        assert torch.equal(drive1.cpu(), drive_b0.cpu())
        assert torch.equal(energy1.cpu(), energy_b0.cpu())
    else:
        print("CUDA_MULTIGPU_SKIPPED cross-device bitwise parity: capabilities differ", flush=True)


@multigpu
@torch.no_grad()
def test_cupti_verifies_device1_and_non_default_stream_while_current_device_is_0():
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    torch.cuda.set_device(0)
    assert torch.cuda.current_device() == 0

    preds1_cpu, target1_cpu = _audio_pair(303, severe=True)
    preds1, target1 = preds1_cpu.to(dev1), target1_cpu.to(dev1)
    pcm1 = torch.cat((target1, preds1), dim=0).contiguous()
    grid1 = _local_cost_grid(31).to(dev1)

    # Warm up cuda:1 modules before profiling so CUPTI captures steady-state launches.
    _cuda_fused.frontend(pcm1)
    _alignment._cuda_walk(grid1, audit=True)
    assert torch.cuda.current_device() == 0

    stream_1a = torch.cuda.Stream(device=dev1)
    stream_1b = torch.cuda.Stream(device=dev1)

    # Verify CUPTI distinguishes cuda:0, cuda:1 default stream, stream_1a, and stream_1b.
    dev0_id, _ = _cupti_probe_device_and_stream(dev0, torch.cuda.default_stream(dev0))
    dev1_def_id, sid_def = _cupti_probe_device_and_stream(dev1, torch.cuda.default_stream(dev1))
    dev1_a_id, sid_a = _cupti_probe_device_and_stream(dev1, stream_1a)
    dev1_b_id, sid_b = _cupti_probe_device_and_stream(dev1, stream_1b)
    assert dev0_id == 0 and dev1_def_id == 1 and dev1_a_id == 1 and dev1_b_id == 1
    assert len({sid_def, sid_a, sid_b}) == 3

    def _run_direct_on_stream_with_current_dev0(stream: torch.cuda.Stream) -> None:
        with torch.cuda.stream(stream), torch.cuda.device(0):
            assert torch.cuda.current_device() == 0
            assert torch.cuda.current_stream(dev1) == stream
            drive, energy = _cuda_fused.frontend(pcm1)
            assert torch.cuda.current_device() == 0
            assert drive.device == dev1 and energy.device == dev1
            paths, lengths, costs = _alignment._cuda_walk(grid1, audit=True)
            assert torch.cuda.current_device() == 0
            assert costs is not None
            assert paths.device == dev1 and lengths.device == dev1 and costs.device == dev1

    obs_a = _assert_kernels_on_device_and_stream(
        dev1,
        stream_1a,
        ("fir", "resonate", "bank", "walk"),
        lambda: _run_direct_on_stream_with_current_dev0(stream_1a),
    )
    obs_b = _assert_kernels_on_device_and_stream(
        dev1,
        stream_1b,
        ("fir", "resonate", "bank", "walk"),
        lambda: _run_direct_on_stream_with_current_dev0(stream_1b),
    )
    assert torch.cuda.current_device() == 0

    def _run_public_on_stream_with_current_dev0() -> None:
        with torch.cuda.stream(stream_1a), torch.cuda.device(0):
            assert torch.cuda.current_device() == 0
            assert torch.cuda.current_stream(dev1) == stream_1a
            out = zimtohrli(preds1, target1, backend="cuda_fused")
            assert torch.cuda.current_device() == 0
            assert out.device == dev1

    obs_pub = _assert_kernels_on_device_and_stream(
        dev1,
        stream_1a,
        ("fir", "resonate", "bank", "walk"),
        _run_public_on_stream_with_current_dev0,
    )
    assert torch.cuda.current_device() == 0

    print(
        "CUDA_MULTIGPU_CUPTI "
        + json.dumps({
            "default_stream_dev1": sid_def,
            "stream_1a": sid_a,
            "stream_1b": sid_b,
            "direct_stream_1a": obs_a,
            "direct_stream_1b": obs_b,
            "public_stream_1a": obs_pub,
        }),
        flush=True,
    )

    # Fail-closed CUPTI negative controls:
    # 1) Launching on cuda:0 must fail the cuda:1 device assertion.
    pcm0 = pcm1.to(dev0)
    with pytest.raises(AssertionError, match="wrong CUPTI device"):
        _assert_kernels_on_device_and_stream(
            dev1,
            stream_1a,
            ("fir", "resonate", "bank"),
            lambda: _cuda_fused.frontend(pcm0),
        )
    # 2) Launching on cuda:1's default stream must fail the stream_1a assertion.
    with pytest.raises(AssertionError, match="wrong CUPTI stream"):
        _assert_kernels_on_device_and_stream(
            dev1,
            stream_1a,
            ("fir", "resonate", "bank"),
            lambda: _cuda_fused.frontend(pcm1),
        )


# ---------------------------------------------------------------------------
# 2. Per-device module cache separation, implicit cuda, and negative control
# ---------------------------------------------------------------------------


@multigpu
@torch.no_grad()
def test_per_device_kernel_cache_separation_implicit_cuda_and_negative_control(monkeypatch):
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    implicit = torch.device("cuda")
    torch.cuda.set_device(0)

    _cuda_fused.available.cache_clear()
    _cuda_fused._kernels.cache_clear()
    try:
        # Ensure primary contexts on both devices are initialized for clean cache inspection.
        _ = torch.zeros(1, device=dev0)
        _ = torch.zeros(1, device=dev1)

        handle_report: dict[str, list[list[list[str]]]] = {}
        for walk in (False, True):
            k0 = _cuda_fused._kernels(dev0, walk=walk)
            assert torch.cuda.current_device() == 0
            k1 = _cuda_fused._kernels(dev1, walk=walk)
            assert torch.cuda.current_device() == 0

            pairs = _assert_distinct_kernel_handles(k0, k1)
            handle_report["walk" if walk else "frontend"] = [
                [[f"{ha[0]:#x}", f"{ha[1]:#x}"], [f"{hb[0]:#x}", f"{hb[1]:#x}"]]
                for ha, hb in pairs
            ]

            # Implicit torch.device("cuda") resolves to current_device() without colliding.
            with torch.cuda.device(0):
                assert _cuda_fused.available(implicit) is True
                assert _cuda_fused._kernels(implicit, walk=walk) == k0
            with torch.cuda.device(1):
                assert _cuda_fused.available(implicit) is True
                k_implicit_1 = _cuda_fused._kernels(implicit, walk=walk)
                assert k_implicit_1 == k1
                _assert_distinct_kernel_handles(k0, k_implicit_1)
            assert torch.cuda.current_device() == 0

        assert _cuda_fused.available.cache_info().currsize == 2
        assert _cuda_fused._kernels.cache_info().currsize == 4
        assert _cuda_fused._kernels.cache_info().hits >= 4

        print("CUDA_MULTIGPU_HANDLES " + json.dumps(handle_report), flush=True)

        # Fail-closed negative control: collapse _normalize_device to always return cuda:0.
        pcm1_cpu, target1_cpu = _audio_pair(404, severe=True)
        pcm1 = torch.cat((target1_cpu, pcm1_cpu), dim=0).to(dev1).contiguous()
        grid1 = _local_cost_grid(41).to(dev1)
        expected_drive, expected_energy = _cuda_fused.frontend(pcm1)
        expected_paths, expected_lengths, expected_costs = _alignment._cuda_walk(grid1, audit=True)
        assert expected_costs is not None

        with monkeypatch.context() as patch:
            _cuda_fused._kernels.cache_clear()
            patch.setattr(_cuda_fused, "_normalize_device", lambda device: dev0)
            bad_k0 = _cuda_fused._kernels(dev0, walk=False)
            bad_k1 = _cuda_fused._kernels(dev1, walk=False)
            with pytest.raises(AssertionError, match="collided across devices"):
                _assert_distinct_kernel_handles(bad_k0, bad_k1)
            bad_w0 = _cuda_fused._kernels(dev0, walk=True)
            bad_w1 = _cuda_fused._kernels(dev1, walk=True)
            with pytest.raises(AssertionError, match="collided across devices"):
                _assert_distinct_kernel_handles(bad_w0, bad_w1)
            # Launching cuda:0's CUfunction handle inside cuda:1's context must fail closed.
            with pytest.raises(RuntimeError):
                _cuda_fused.frontend(pcm1)
            with pytest.raises(RuntimeError):
                _alignment._cuda_walk(grid1)
            assert torch.cuda.current_device() == 0

        # Restoring _normalize_device and clearing the poisoned cache recovers cleanly.
        _cuda_fused._kernels.cache_clear()
        recovered_drive, recovered_energy = _cuda_fused.frontend(pcm1)
        recovered_paths, recovered_lengths, recovered_costs = _alignment._cuda_walk(
            grid1, audit=True
        )
        assert recovered_costs is not None
        assert torch.cuda.current_device() == 0
        assert torch.equal(recovered_drive, expected_drive)
        assert torch.equal(recovered_energy, expected_energy)
        assert torch.equal(recovered_paths, expected_paths)
        assert torch.equal(recovered_lengths, expected_lengths)
        assert torch.equal(recovered_costs, expected_costs)
    finally:
        _cuda_fused.available.cache_clear()
        _cuda_fused._kernels.cache_clear()
        torch.cuda.set_device(0)


# ---------------------------------------------------------------------------
# 3. Concurrent two-thread execution across cuda:0 and cuda:1
# ---------------------------------------------------------------------------


@multigpu
@torch.no_grad()
def test_concurrent_two_threads_across_cuda0_and_cuda1():
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    torch.cuda.set_device(0)

    preds_cpu = (_audio_pair(501, severe=False), _audio_pair(502, severe=True))
    grids_cpu = (_local_cost_grid(51), _local_cost_grid(52))
    walk_refs = (_rolling_walk_cpu(grids_cpu[0]), _rolling_walk_cpu(grids_cpu[1]))
    assert not torch.equal(walk_refs[0][0], walk_refs[1][0])

    # Precompute standalone references per device before concurrent execution.
    eager_refs: list[torch.Tensor] = []
    fused_refs: list[torch.Tensor] = []
    for idx, dev in enumerate((dev0, dev1)):
        p, t = preds_cpu[idx][0].to(dev), preds_cpu[idx][1].to(dev)
        eager_refs.append(zimtohrli(p, t, backend="torch").cpu())
        fused_refs.append(zimtohrli(p, t, backend="cuda_fused").cpu())
        torch.testing.assert_close(fused_refs[-1], eager_refs[-1], atol=1e-6, rtol=1e-5)
    assert (eager_refs[0] - eager_refs[1]).abs().amax().item() > 1e-3

    barrier = threading.Barrier(2, timeout=60.0)
    errors: list[tuple[int, BaseException]] = []
    results: dict[int, list[torch.Tensor]] = {0: [], 1: []}

    def _worker(device_idx: int) -> None:
        try:
            dev = torch.device("cuda", device_idx)
            other_idx = 1 - device_idx
            p_cpu, t_cpu = preds_cpu[device_idx]
            g_cpu = grids_cpu[device_idx]
            expected_fused = fused_refs[device_idx]
            expected_eager = eager_refs[device_idx]
            expected_walk = walk_refs[device_idx]

            # Round 0: explicit cuda:k with current_device() == k.
            torch.cuda.set_device(device_idx)
            p_dev, t_dev = p_cpu.to(dev), t_cpu.to(dev)
            g_dev = g_cpu.to(dev)
            barrier.wait()
            out0 = zimtohrli(p_dev, t_dev, backend="cuda_fused")
            assert torch.cuda.current_device() == device_idx
            assert out0.device == dev
            assert torch.equal(out0.cpu(), expected_fused)
            torch.testing.assert_close(out0.cpu(), expected_eager, atol=1e-6, rtol=1e-5)
            wp, wl, wc = _alignment._cuda_walk(g_dev, audit=True)
            assert torch.cuda.current_device() == device_idx and wc is not None
            assert wp.device == dev and wl.device == dev and wc.device == dev
            assert torch.equal(wp.cpu(), expected_walk[0])
            assert torch.equal(wl.cpu(), expected_walk[1])
            assert torch.equal(wc.cpu(), expected_walk[2])
            results[device_idx].append(out0.cpu())

            # Round 1: implicit torch.device("cuda") under with torch.cuda.device(k).
            torch.cuda.set_device(other_idx)
            barrier.wait()
            with torch.cuda.device(device_idx):
                assert torch.cuda.current_device() == device_idx
                assert _cuda_fused.available(torch.device("cuda")) is True
                assert _cuda_fused._kernels(torch.device("cuda")) == _cuda_fused._kernels(dev)
                p_imp = p_cpu.to("cuda")
                t_imp = t_cpu.to("cuda")
                assert p_imp.device == dev and t_imp.device == dev
                out1 = zimtohrli(p_imp, t_imp, backend="cuda_fused")
                assert out1.device == dev
                assert torch.equal(out1.cpu(), expected_fused)
            assert torch.cuda.current_device() == other_idx
            results[device_idx].append(out1.cpu())

            # Round 2: explicit cuda:k while current_device() == 1 - k (cross-device).
            torch.cuda.set_device(other_idx)
            barrier.wait()
            out2 = zimtohrli(p_dev, t_dev, backend="cuda_fused")
            assert torch.cuda.current_device() == other_idx
            assert out2.device == dev
            assert torch.equal(out2.cpu(), expected_fused)
            pcm_dev = torch.cat((t_dev, p_dev), dim=0).contiguous()
            d2, e2 = _cuda_fused.frontend(pcm_dev)
            assert torch.cuda.current_device() == other_idx
            assert d2.device == dev and e2.device == dev
            results[device_idx].append(out2.cpu())

            # Round 3: implicit torch.device("cuda") again, alternating back.
            torch.cuda.set_device(other_idx)
            barrier.wait()
            with torch.cuda.device(device_idx):
                out3 = zimtohrli(p_cpu.to("cuda"), t_cpu.to("cuda"), backend="cuda_fused")
                assert out3.device == dev
                assert torch.equal(out3.cpu(), expected_fused)
            assert torch.cuda.current_device() == other_idx
            results[device_idx].append(out3.cpu())
            torch.cuda.synchronize(dev)
        except BaseException as exc:
            errors.append((device_idx, exc))
            barrier.abort()

    threads = [
        threading.Thread(target=_worker, args=(0,), name="multigpu-cuda0"),
        threading.Thread(target=_worker, args=(1,), name="multigpu-cuda1"),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=90.0)
        assert not thread.is_alive(), f"thread {thread.name} timed out"

    assert not errors, f"worker thread failed: {errors!r}"
    assert len(results[0]) == 4 and len(results[1]) == 4
    for r0, r1 in zip(results[0], results[1], strict=True):
        assert torch.equal(r0, fused_refs[0])
        assert torch.equal(r1, fused_refs[1])
        assert not torch.allclose(r0, r1, atol=1e-4, rtol=0)


def _score_and_gradient(preds, target, backend="auto"):
    x = preds.clone().requires_grad_()
    scores = zimtohrli(x, target, backend=backend)
    (gradient,) = torch.autograd.grad(scores.sum(), x)
    assert scores.device == gradient.device == preds.device
    return scores.detach(), gradient


def _assert_gradient_matches(actual, expected):
    """Require equal scores and the relative error that test_cuda_gradient.py allows."""
    assert torch.equal(actual[0], expected[0])
    error = (actual[1] - expected[1]).norm(dim=-1) / expected[1].norm(dim=-1)
    assert expected[1].any() and error.max().item() < 1e-5


def _allocations(index: int) -> int:
    """Count every block that PyTorch has ever allocated on a device."""
    return torch.cuda.memory_stats(index).get("allocation.all.allocated", 0)


@multigpu
def test_gradient_kernels_follow_the_inputs_and_not_the_current_device(monkeypatch):
    adjoint, ran = _cuda_fused._frontend_adjoint, []
    monkeypatch.setattr(
        _cuda_fused, "_frontend_adjoint",
        lambda drive, *grads: ran.append(drive.device.index) or adjoint(drive, *grads),
    )
    visits = [(1, 0), (0, 1), (1, 0), (1, 1), (0, 0)]  # (inputs, current device)
    try:
        for seed, (index, current) in enumerate(visits):
            other = 1 - index
            pair = [x[:, :1137].to(torch.device("cuda", index)) for x in _audio_pair(600 + seed)]
            torch.cuda.set_device(current)
            before = _allocations(other)
            actual = _score_and_gradient(*pair)
            torch.cuda.synchronize(index)
            assert _allocations(other) == before
            assert torch.cuda.current_device() == current
            assert ran == [index]
            ran.clear()
            _assert_gradient_matches(actual, _score_and_gradient(*pair, backend="torch"))
            assert not ran
        # The allocation counter must notice one stray tensor.
        before = _allocations(0)
        stray = torch.ones(1, device="cuda:0")
        assert _allocations(0) == before + 1
        del stray
    finally:
        torch.cuda.set_device(0)
    handles = [
        {_kernel_handle_ids(k) for k in _cuda_fused._kernels(torch.device("cuda", i), gradient=True)}
        for i in (0, 1)
    ]
    assert not handles[0] & handles[1]


@multigpu
def test_gradients_from_two_threads_match_the_recorded_graph(monkeypatch):
    pairs = [
        [x[:, :1137].to(torch.device("cuda", i)) for x in _audio_pair(700 + i, severe=bool(i))]
        for i in (0, 1)
    ]
    expected = [_score_and_gradient(*pair, backend="torch") for pair in pairs]
    # Start with empty caches, so both threads also compile at once.
    monkeypatch.setattr(_cuda_fused, "_kernel_cache", {})
    barrier = threading.Barrier(2, timeout=60.0)
    errors: list[BaseException] = []
    finished = []

    def work(index: int) -> None:
        try:
            torch.cuda.set_device(1 - index)
            for _ in range(5):
                barrier.wait()
                actual = _score_and_gradient(*pairs[index])
                assert torch.cuda.current_device() == 1 - index
                _assert_gradient_matches(actual, expected[index])
            finished.append(index)
        except BaseException as exc:
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=90.0)
        assert not thread.is_alive()
    assert not errors, f"worker thread failed: {errors!r}"
    assert sorted(finished) == [0, 1]
    assert {(torch.device("cuda", i), "gradient") for i in (0, 1)} <= set(_cuda_fused._kernel_cache)


@multigpu
def test_a_fresh_process_that_trains_on_cuda1_never_allocates_on_cuda0():
    script = r"""
import torch
from torchzimtohrli import _cuda_fused, zimtohrli
g = torch.Generator().manual_seed(8)
target = (torch.rand(2, 1137, generator=g) - 0.5).to("cuda:1")
x = (target * 0.7).requires_grad_()
zimtohrli(x, target).sum().backward()
torch.cuda.synchronize(1)
assert x.grad.any() and torch.isfinite(x.grad).all()
assert [k for k in _cuda_fused._kernel_cache if k[1] == "gradient"] == [(torch.device("cuda", 1), "gradient")]
assert torch.cuda.current_device() == 0
assert torch.cuda.memory_stats(1)["allocation.all.allocated"] > 0
assert torch.cuda.memory_stats(0).get("allocation.all.allocated", 0) == 0
print("ok")
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0 and result.stdout.strip() == "ok", result.stderr


# ---------------------------------------------------------------------------
# 4. Reversed CUDA_VISIBLE_DEVICES=1,0 isolated subprocess check
# ---------------------------------------------------------------------------


def _assert_reversed_uuids(parent: list[str], child: list[str]) -> None:
    """Fail on a missing or repeated UUID instead of skipping the order check."""
    assert all(parent) and len(set(parent)) == 2, f"expected 2 distinct GPU UUIDs, got {parent}"
    assert child == parent[::-1], f"expected reversed GPU UUIDs {parent[::-1]}, got {child}"


def test_reversed_uuid_check_fails_closed():
    _assert_reversed_uuids(["a", "b"], ["b", "a"])
    for parent, child in ((["", ""], ["", ""]), (["a", "a"], ["a", "a"]), (["a", "b"], ["a", "b"])):
        with pytest.raises(AssertionError, match="GPU UUIDs"):
            _assert_reversed_uuids(parent, child)


@multigpu
def test_reversed_cuda_visible_devices_subprocess():
    parent_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if parent_visible:
        tokens = [tok.strip() for tok in parent_visible.split(",") if tok.strip()]
        assert len(tokens) >= 2
        reversed_visible = ",".join([tokens[1], tokens[0], *tokens[2:]])
    else:
        reversed_visible = "1,0"

    parent_uuids = [
        str(getattr(torch.cuda.get_device_properties(i), "uuid", "")) for i in (0, 1)
    ]

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = reversed_visible

    script = r"""
import json, os, torch
from torchzimtohrli import _alignment, _cuda_fused
from torchzimtohrli.functional import zimtohrli

assert torch.cuda.device_count() >= 2, f"device_count={torch.cuda.device_count()}"
torch.cuda.set_device(0)
dev0, dev1 = torch.device("cuda", 0), torch.device("cuda", 1)

assert _cuda_fused.available(dev0) is True
assert _cuda_fused.available(dev1) is True
assert torch.cuda.current_device() == 0

k0 = _cuda_fused._kernels(dev0)
k1 = _cuda_fused._kernels(dev1)
assert torch.cuda.current_device() == 0
for a, b in zip(k0, k1, strict=True):
    assert a is not b
    fa_obj = getattr(a, "func", getattr(a, "_func", None))
    fb_obj = getattr(b, "func", getattr(b, "_func", None))
    assert fa_obj is not None and fb_obj is not None
    fa = fa_obj.value if hasattr(fa_obj, "value") else int(fa_obj)
    fb = fb_obj.value if hasattr(fb_obj, "value") else int(fb_obj)
    assert fa != fb

g = torch.Generator().manual_seed(601)
t_axis = torch.arange(4513, dtype=torch.float32) / 48_000.0
base = 0.35 * torch.sin(2.0 * torch.pi * 440.0 * t_axis)
target_cpu = (base[None, :] + 0.15 * (torch.rand((2, 4513), generator=g) - 0.5)).clamp(-0.95, 0.95)
preds_cpu = (0.7 * target_cpu.roll(23, dims=-1) + 0.2 * (torch.rand((2, 4513), generator=g) - 0.5)).clamp(-0.95, 0.95)
ref_cpu = zimtohrli(preds_cpu, target_cpu, backend="torch")

spec_a = torch.rand((2, 16, 128), generator=g, dtype=torch.float32)
spec_b = torch.rand((2, 16, 128), generator=g, dtype=torch.float32)
trace_cpu = _alignment.alignment_trace(spec_a, spec_b)
local_cpu = trace_cpu.deltas

results = {}
for idx, dev in ((0, dev0), (1, dev1)):
    p, t = preds_cpu.to(dev), target_cpu.to(dev)
    pcm = torch.cat((t, p), dim=0).contiguous()
    drive, energy = _cuda_fused.frontend(pcm)
    assert torch.cuda.current_device() == 0
    assert drive.device == dev and energy.device == dev

    paths, lengths, costs = _alignment._cuda_walk(local_cpu.to(dev), audit=True)
    assert torch.cuda.current_device() == 0 and costs is not None
    assert paths.device == dev and lengths.device == dev and costs.device == dev
    assert torch.equal(paths.cpu(), trace_cpu.paths)
    assert torch.equal(lengths.cpu(), trace_cpu.lengths)
    assert torch.equal(costs.cpu(), trace_cpu.costs)

    score = zimtohrli(p, t, backend="cuda_fused")
    assert torch.cuda.current_device() == 0
    assert score.device == dev
    torch.testing.assert_close(score.cpu(), ref_cpu, atol=1e-6, rtol=1e-5)
    results[idx] = {
        "name": torch.cuda.get_device_name(idx),
        "uuid": str(getattr(torch.cuda.get_device_properties(idx), "uuid", "")),
        "score": score.cpu().tolist(),
        "lengths": lengths.cpu().tolist(),
    }

assert results[0]["lengths"] == results[1]["lengths"]
print("REVERSED_VISIBLE_OK " + json.dumps({
    "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
    "devices": results,
}))
"""

    proc = subprocess.run(
        [sys.executable, "-I", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, (
        f"CUDA_VISIBLE_DEVICES={reversed_visible} subprocess failed (rc={proc.returncode})\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    marker = "REVERSED_VISIBLE_OK "
    lines = [line for line in proc.stdout.splitlines() if line.startswith(marker)]
    assert len(lines) == 1, f"missing marker in subprocess stdout:\n{proc.stdout}"
    payload = json.loads(lines[0][len(marker) :])
    assert payload["CUDA_VISIBLE_DEVICES"] == reversed_visible

    child_uuids = [payload["devices"]["0"]["uuid"], payload["devices"]["1"]["uuid"]]
    _assert_reversed_uuids(parent_uuids, child_uuids)


# ---------------------------------------------------------------------------
# 5. Cross-GPU Zimtohrli metric merge_state (cuda:0 <-> cuda:1)
# ---------------------------------------------------------------------------


@multigpu
@requires_metrics
@torch.no_grad()
def test_cross_gpu_zimtohrli_metric_merge_state():
    from torchzimtohrli import Zimtohrli

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    torch.cuda.set_device(0)
    assert torch.cuda.current_device() == 0

    # Three distinct waveforms split unequally (1 on cuda:0, 2 on cuda:1) so the
    # sample-weighted mean differs clearly from an unweighted average of GPU means.
    preds_a_cpu, target_a_cpu = _audio_pair(701, batch=1, severe=False)
    preds_b_cpu, target_b_cpu = _audio_pair(702, batch=2, severe=True)
    preds_all_cpu = torch.cat((preds_a_cpu, preds_b_cpu), dim=0)
    target_all_cpu = torch.cat((target_a_cpu, target_b_cpu), dim=0)

    all_scores_cpu = zimtohrli(preds_all_cpu, target_all_cpu, backend="torch")
    expected_combined = all_scores_cpu.double().mean().to(torch.float32)
    unweighted_mean = 0.5 * (all_scores_cpu[:1].mean() + all_scores_cpu[1:].mean())
    assert abs(expected_combined.item() - unweighted_mean.item()) > 1e-4

    preds0, target0 = preds_a_cpu.to(dev0), target_a_cpu.to(dev0)
    preds1, target1 = preds_b_cpu.to(dev1), target_b_cpu.to(dev1)

    m0 = Zimtohrli(backend="cuda_fused").to(dev0)
    m1 = Zimtohrli(backend="cuda_fused").to(dev1)
    assert m0.device == dev0 and m1.device == dev1

    # Wrong-device input must be rejected explicitly on cuda:1 metric.
    with pytest.raises(RuntimeError, match="metric.to"):
        m1.update(preds0, target0)

    m0.update(preds0, target0)
    m1.update(preds1, target1)
    assert torch.cuda.current_device() == 0

    # Snapshot both metrics before cross-GPU merges.
    m0_sum_before = m0.sum_distance.clone()
    m0_total_before = m0.total.clone()
    m0_val_before = m0.compute().clone()
    m1_sum_before = m1.sum_distance.clone()
    m1_total_before = m1.total.clone()
    m1_val_before = m1.compute().clone()
    assert m0_val_before.device == dev0 and m1_val_before.device == dev1

    # Direction 1: merge cuda:1 source into cuda:0 receiver (Metric and dict forms).
    recv0_metric = m0.clone()
    recv0_dict = m0.clone()
    recv0_metric.merge_state(m1)
    recv0_dict.merge_state(m1.metric_state)
    assert torch.cuda.current_device() == 0

    for recv0 in (recv0_metric, recv0_dict):
        assert recv0.device == dev0
        assert recv0.sum_distance.device == dev0 and recv0.sum_distance.dtype == torch.float64
        assert recv0.total.device == dev0 and recv0.total.dtype == torch.int64
        assert recv0.total.item() == 3
        val0 = recv0.compute()
        assert val0.device == dev0 and val0.dtype == torch.float32
        torch.testing.assert_close(val0.cpu(), expected_combined, atol=1e-6, rtol=1e-5)

    # Source m1 on cuda:1 must be completely unchanged.
    assert m1.device == dev1
    assert m1.sum_distance.device == dev1 and m1.total.device == dev1
    assert torch.equal(m1.sum_distance, m1_sum_before)
    assert torch.equal(m1.total, m1_total_before)
    assert torch.equal(m1.compute(), m1_val_before)

    # Direction 2: merge cuda:0 source into cuda:1 receiver while current_device() == 0.
    recv1_metric = m1.clone()
    recv1_dict = m1.clone()
    recv1_metric.merge_state(m0)
    recv1_dict.merge_state(m0.metric_state)
    assert torch.cuda.current_device() == 0

    for recv1 in (recv1_metric, recv1_dict):
        assert recv1.device == dev1
        assert recv1.sum_distance.device == dev1 and recv1.sum_distance.dtype == torch.float64
        assert recv1.total.device == dev1 and recv1.total.dtype == torch.int64
        assert recv1.total.item() == 3
        val1 = recv1.compute()
        assert val1.device == dev1 and val1.dtype == torch.float32
        torch.testing.assert_close(val1.cpu(), expected_combined, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(val1.cpu(), recv0_metric.compute().cpu(), atol=0, rtol=0)

    # Source m0 on cuda:0 must be completely unchanged.
    assert m0.device == dev0
    assert m0.sum_distance.device == dev0 and m0.total.device == dev0
    assert torch.equal(m0.sum_distance, m0_sum_before)
    assert torch.equal(m0.total, m0_total_before)
    assert torch.equal(m0.compute(), m0_val_before)
