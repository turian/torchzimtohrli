"""CUDA execution-context contracts: 32-bit index bounds/lint, Inductor smoke, and cold NVRTC race."""

from __future__ import annotations

from functools import cache
import importlib.util
import os
import re
import subprocess
import sys
import threading
import time
from typing import Any

import pytest
import torch

from torchzimtohrli import _alignment, _cuda_fused, _inputs
from torchzimtohrli import zimtohrli

INT32_MAX = (1 << 31) - 1
_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
_HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None


def _analytic_frontend_max_indices(lanes_pairs: int, samples: int) -> dict[str, int]:
    """Return exact maximum signed 32-bit int expressions in fir, resonate, and bank.

    frontend(pcm) packs reference and estimate lanes together, so ``lanes = 2 * lanes_pairs``.
    """
    lanes = 2 * lanes_pairs
    frames = (samples + 563) // 564
    # fir: grid=((lanes * samples + 127) // 128), block=128
    fir_grid_x = (lanes * samples + 127) // 128
    fir_max_thread_index = fir_grid_x * 128 - 1
    fir_max_valid_index = lanes * samples - 1
    fir_max_pcm_offset = fir_max_valid_index + 31
    # filtered[channel * lanes * samples + index], channel in {0, 1}
    fir_max_filtered_index = 1 * lanes * samples + fir_max_valid_index
    # resonate: index = t * lanes + lane; filtered[lanes * samples + index]
    resonate_max_index = (samples - 1) * lanes + (lanes - 1)
    resonate_max_filtered_index = lanes * samples + resonate_max_index
    # bank: drive[(f * 564 + t) * lanes + lane]; output[(lane * frames + f) * 128 + k]
    bank_max_drive_index = (samples - 1) * lanes + (lanes - 1)
    bank_max_output_index = ((lanes - 1) * frames + (frames - 1)) * 128 + 127
    return {
        "fir_grid_x": fir_grid_x,
        "fir_max_thread_index": fir_max_thread_index,
        "fir_max_valid_index": fir_max_valid_index,
        "fir_max_pcm_offset": fir_max_pcm_offset,
        "fir_max_filtered_index": fir_max_filtered_index,
        "resonate_max_index": resonate_max_index,
        "resonate_max_filtered_index": resonate_max_filtered_index,
        "bank_max_drive_index": bank_max_drive_index,
        "bank_max_output_index": bank_max_output_index,
    }


def _analytic_walk_max_indices(lanes: int, rows: int, cols: int) -> dict[str, int]:
    """Return exact maximum signed 32-bit int expressions in _alignment._WALK_SOURCE."""
    # k runs over 0 .. rows + cols - 2; r in 0 .. rows - 1; c = k - r.
    # index = (lane * rows + r) * cols + (k - r) = lane * rows * cols + r * (cols - 1) + k,
    # maximized at lane = lanes - 1, r = rows - 1, k = rows + cols - 2 -> lanes * rows * cols - 1.
    max_k = rows + cols - 2
    max_grid_index = (lanes - 1) * rows * cols + (rows - 1) * (cols - 1) + max_k
    min_grid_index = 0
    # slot = 2 * (lane * (rows + cols - 1) + count++), count in [1, rows + cols - 2], writing slot+1.
    max_path_slot_plus_1 = (
        2 * ((lanes - 1) * (rows + cols - 1) + max(0, rows + cols - 2)) + 1
    )
    return {
        "walk_max_k": max_k,
        "walk_min_grid_index": min_grid_index,
        "walk_max_grid_index": max_grid_index,
        "walk_max_path_slot_plus_1": max_path_slot_plus_1,
    }


def _lint_cuda_kernel_indexing(
    fir_src: str, resonate_src: str, bank_src: str, walk_src: str
) -> None:
    """Static lint verifying every CUDA kernel array subscript matches the audited expressions."""
    expected_subscripts: dict[str, tuple[str, set[str]]] = {
        "fir": (
            fir_src,
            {
                "window[j]",
                "window[j+8]",
                "window[j+16]",
                "window[j+24]",
                "pcm[index + j]",
                "h[j]",
                "h[j+8]",
                "h[j+16]",
                "h[j+24]",
                "a[j]",
                "a[j+4]",
                "a[0]",
                "a[1]",
                "a[2]",
                "a[3]",
                "filtered[channel * lanes * samples + index]",
            },
        ),
        "resonate": (
            resonate_src,
            {
                "feedback[0]",
                "feedback[1]",
                "filtered[index]",
                "drive[index]",
                "filtered[lanes * samples + index]",
            },
        ),
        "bank": (
            bank_src,
            {
                "decay[k]",
                "cosine[k]",
                "negative_sine[k]",
                "gain[k]",
                "drive[(f * 564 + t) * lanes + lane]",
                "weight[t]",
                "complement[t]",
                "output[(lane * frames + f) * 128 + k]",
            },
        ),
        "walk": (
            walk_src,
            {
                "ring[k % 3]",
                "ring[(k + 2) % 3]",
                "ring[(k + 1) % 3]",
                "local[index]",
                "older[r-1]",
                "prev[r-1]",
                "prev[r]",
                "current[r]",
                "audit[index]",
                "current[i+1]",
                "prev[i+1]",
                "prev[i]",
                "path[slot]",
                "path[slot+1]",
                "length[lane]",
            },
        ),
    }

    subscript_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[([^\[\]]+)\]")
    # Strip declarations like `float window[32];` or `__shared__ double ring[3][MAX_FRAMES];`.
    decl_re = re.compile(r"\b(?:float|double|int|long)\s+[A-Za-z_][A-Za-z0-9_]*\s*(?:\[[^\[\]]+\])+")

    for name, (src, expected) in expected_subscripts.items():
        cleaned = decl_re.sub("", src)
        found = {f"{m.group(1)}[{m.group(2).strip()}]" for m in subscript_re.finditer(cleaned)}
        unexpected = found - expected
        missing = expected - found
        if unexpected or missing:
            raise AssertionError(
                f"{name}: kernel subscript inventory changed; unexpected={sorted(unexpected)}, "
                f"missing={sorted(missing)}. Re-audit 32-bit int index bounds!"
            )


def _check_int32_bounds(indices: dict[str, int]) -> None:
    overflows = {k: v for k, v in indices.items() if v > INT32_MAX or v < -(1 << 31)}
    if overflows:
        raise OverflowError(f"Signed 32-bit int index overflow (> {INT32_MAX}): {overflows}")


def test_cuda_32bit_index_analytic_bounds_static_lint_and_planted_controls():
    """Verify every admitted kernel flat index stays strictly below INT32_MAX and lock API caps."""
    # 1. Static lint against the live CUDA kernel sources
    _lint_cuda_kernel_indexing(
        _cuda_fused._FIR,
        _cuda_fused._RESONATE,
        _cuda_fused._BANK,
        _alignment._WALK_SOURCE,
    )

    # 2. Lock check_extent API caps at 816,000 samples (<= 28 pairs) and 384,000 samples (<= 64 pairs)
    admitted_frontend_corners = [
        (1, 816_000),
        (28, 816_000),
        (29, 384_000),
        (64, 384_000),
    ]
    worst_frontend = 0
    for lanes_pairs, samples in admitted_frontend_corners:
        _inputs.check_extent(lanes_pairs, samples)
        bounds = _analytic_frontend_max_indices(lanes_pairs, samples)
        _check_int32_bounds(bounds)
        worst_frontend = max(worst_frontend, max(bounds.values()))

    # Exact analytic worst case: 64 pairs * 2 sides * 384,000 samples * 2 channels - 1 = 98,303,999
    assert worst_frontend == 98_303_999
    assert worst_frontend < INT32_MAX // 20  # >21.8x headroom below 2^31 - 1

    # At 816,000 samples (28 pairs): 28 * 2 * 816,000 * 2 - 1 = 91,391,999
    bounds_816k = _analytic_frontend_max_indices(28, 816_000)
    assert bounds_816k["fir_max_filtered_index"] == 91_391_999
    assert bounds_816k["bank_max_output_index"] == 10_372_095

    for rejected_pairs, rejected_samples in [
        (28, 816_001),
        (29, 384_001),
        (29, 816_000),
        (64, 384_001),
        (65, 1),
    ]:
        with pytest.raises(ValueError):
            _inputs.check_extent(rejected_pairs, rejected_samples)

    # 3. Lock _fits_walk bounds (including 816,000-sample 1,447-frame chunked walk)
    assert _alignment._MAX_FRAMES == 1_447
    assert _alignment._MAX_GRID_CELLS == 64 * 681 * 681
    assert _alignment._walk_chunks(28, 1_447) == (14, 14)

    admitted_walk_corners = [
        (1, 1_447, 1_447),
        (14, 1_447, 1_447),
        (64, 681, 681),
        (64, 1_447, 320),
    ]
    worst_walk_grid = 0
    worst_walk_slot = 0
    for lanes, rows, cols in admitted_walk_corners:
        assert _alignment._fits_walk(lanes, rows, cols)
        bounds = _analytic_walk_max_indices(lanes, rows, cols)
        _check_int32_bounds(bounds)
        worst_walk_grid = max(worst_walk_grid, bounds["walk_max_grid_index"])
        worst_walk_slot = max(worst_walk_slot, bounds["walk_max_path_slot_plus_1"])

    assert worst_walk_grid == 29_680_703 < INT32_MAX // 70
    assert worst_walk_slot < 400_000 < INT32_MAX // 5000
    assert not _alignment._fits_walk(15, 1_447, 1_447)
    assert not _alignment._fits_walk(65, 681, 681)
    assert not _alignment._fits_walk(1, 1_448, 1_448)

    # 4. Planted negative control A: raising extent beyond signed 32-bit int must fail bound check
    with pytest.raises(OverflowError, match="32-bit int index overflow"):
        _check_int32_bounds(_analytic_frontend_max_indices(2_000, 816_000))

    # 5. Planted negative control B: mutating a kernel subscript must fail static lint
    mutated_fir = _cuda_fused._FIR.replace(
        "filtered[channel * lanes * samples + index]",
        "filtered[channel * lanes * samples * 16 + index]",
        1,
    )
    with pytest.raises(AssertionError, match="kernel subscript inventory changed"):
        _lint_cuda_kernel_indexing(
            mutated_fir, _cuda_fused._RESONATE, _cuda_fused._BANK, _alignment._WALK_SOURCE
        )


def test_single_flight_available_and_kernel_cache_under_16_threads_with_planted_control(monkeypatch):
    """16 racing threads probe availability and compile each kernel strictly once (CPU mock + control)."""
    n_threads = 16
    device = torch.device("cuda", 0)
    monkeypatch.setattr(torch.version, "cuda", "13.0")

    # Planted negative control: an unlocked functools.cache runs the underlying probe multiple times
    # when 16 threads race across a barrier.
    unlocked_calls = 0
    unlocked_barrier = threading.Barrier(n_threads)

    @cache
    def unlocked_probe(dev: torch.device) -> bool:
        nonlocal unlocked_calls
        unlocked_calls += 1
        time.sleep(0.01)
        return True

    def race_unlocked() -> None:
        unlocked_barrier.wait(timeout=5)
        assert unlocked_probe(device) is True

    ctrl_threads = [threading.Thread(target=race_unlocked) for _ in range(n_threads)]
    for t in ctrl_threads:
        t.start()
    for t in ctrl_threads:
        t.join(timeout=10)
    assert unlocked_calls > 1, "planted negative control expected unlocked functools.cache to race"

    # Guarded _cuda_fused.available and _cuda_fused._kernels execute strictly once under 16 threads.
    probe_calls = 0
    compile_calls = 0

    def slow_probe(dev: torch.device) -> bool:
        nonlocal probe_calls
        probe_calls += 1
        time.sleep(0.01)
        return True

    def slow_compile(dev: torch.device, *, walk: bool = False) -> tuple[str, ...]:
        nonlocal compile_calls
        compile_calls += 1
        time.sleep(0.01)
        return ("walk",) if walk else ("fir", "resonate", "bank")

    monkeypatch.setattr(_cuda_fused, "_probe_available", slow_probe)
    monkeypatch.setattr(_cuda_fused, "_compile_kernels", slow_compile)
    _cuda_fused.available.cache_clear()
    _cuda_fused._kernels.cache_clear()
    try:
        barrier = threading.Barrier(n_threads)
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                barrier.wait(timeout=5)
                assert _cuda_fused.available(device) is True
                assert len(_cuda_fused._kernels(device, walk=False)) == 3
                assert len(_cuda_fused._kernels(device, walk=True)) == 1
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert not errors, f"unexpected worker errors: {errors!r}"
        assert probe_calls == 1
        assert compile_calls == 2
        a_info = _cuda_fused.available.cache_info()
        k_info = _cuda_fused._kernels.cache_info()
        assert (a_info.misses, a_info.hits, a_info.currsize) == (1, n_threads - 1, 1)
        assert (k_info.misses, k_info.hits, k_info.currsize) == (2, 2 * (n_threads - 1), 2)
    finally:
        _cuda_fused.available.cache_clear()
        _cuda_fused._kernels.cache_clear()


_CUDA_INDUCTOR_CHILD = r"""
import importlib.util
import torch
from torchzimtohrli import zimtohrli
from torchzimtohrli._api import distance

# 1. Differentiable outer loop (torch backend)
ref = torch.linspace(-0.75, 0.75, 96, device="cuda", dtype=torch.float32)
est = (ref.roll(13) * 0.65).contiguous()

def outer_grad(x, target):
    y = (x * 0.5).clamp(-0.875, 0.875)
    return zimtohrli(y, target) * 2.0 + 0.125

x_e = est.detach().clone().requires_grad_(True)
y_e = outer_grad(x_e, ref)
(g_e,) = torch.autograd.grad(y_e, x_e)

x_c = est.detach().clone().requires_grad_(True)
y_c = torch.compile(outer_grad, backend="inductor")(x_c, ref)
(g_c,) = torch.autograd.grad(y_c, x_c)
assert torch.equal(y_e, y_c)
assert torch.equal(g_e, g_c)

# 2. Forward cuda_fused outer loop (T = 4096)
ref_4k = torch.linspace(-0.6, 0.6, 4096, device="cuda", dtype=torch.float32)
est_4k = (ref_4k.roll(11) * 0.7).contiguous()

def outer_fused(x, target):
    y = (x * 0.5).clamp(-0.875, 0.875)
    return zimtohrli(y, target, backend="cuda_fused") * 2.0 + 0.5

with torch.no_grad():
    f_e = outer_fused(est_4k, ref_4k)
    f_c = torch.compile(outer_fused, backend="inductor")(est_4k, ref_4k)
assert torch.equal(f_e, f_c)

# 3. Distance helper + Zimtohrli on CUDA
def outer_dist(x, target):
    return distance(target, (x * 0.5).clamp(-0.875, 0.875)) * 1.5

with torch.no_grad():
    d_e = outer_dist(est_4k, ref_4k)
    d_c = torch.compile(outer_dist, backend="inductor")(est_4k, ref_4k)
assert torch.equal(d_e, d_c)

if importlib.util.find_spec("torchmetrics") is not None:
    from torchzimtohrli import Zimtohrli

    m_e = Zimtohrli().cuda()
    m_c = Zimtohrli().cuda()
    xm_e = est.detach().clone().requires_grad_(True)
    xm_c = est.detach().clone().requires_grad_(True)
    out_me = m_e((xm_e * 0.5).clamp(-0.875, 0.875), ref) * 2.0
    (gm_e,) = torch.autograd.grad(out_me, xm_e)
    out_mc = torch.compile(
        lambda x, r: m_c((x * 0.5).clamp(-0.875, 0.875), r) * 2.0, backend="inductor"
    )(xm_c, ref)
    (gm_c,) = torch.autograd.grad(out_mc, xm_c)
    assert torch.equal(out_me, out_mc)
    assert torch.equal(gm_e, gm_c)
    assert torch.equal(m_e.sum_distance, m_c.sum_distance)
    assert torch.equal(m_e.total, m_c.total)
"""


@_CUDA
@pytest.mark.skipif(
    sys.version_info >= (3, 15),
    reason="torch.compile is not supported on Python 3.15+",
)
def test_cuda_inductor_outer_loop_bitwise_parity():
    """CUDA torch.compile(..., backend='inductor') preserves bitwise eager parity forward & backward."""
    proc = subprocess.run(
        [sys.executable, "-c", _CUDA_INDUCTOR_CHILD],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"CUDA Inductor smoke failed:\n{proc.stdout}\n{proc.stderr}"


@_CUDA
@pytest.mark.skipif(not _HAS_TORCHMETRICS, reason="requires torchzimtohrli[metrics]")
def test_cuda_zimtohrli_dtype_casts_preserve_accumulators():
    """On CUDA, .half(), .bfloat16(), .float(), and .to(device, dtype) preserve float64/int64."""
    from torchzimtohrli import Zimtohrli

    ref = torch.linspace(-0.75, 0.75, 96, device="cuda", dtype=torch.float32)
    est = (ref.roll(13) * 0.65).contiguous()

    metric = Zimtohrli().to(device="cuda", dtype=torch.bfloat16)
    assert metric.device.type == "cuda"
    assert metric.sum_distance.device.type == "cuda"
    assert metric.total.device.type == "cuda"
    assert metric.sum_distance.dtype == torch.float64
    assert metric.total.dtype == torch.int64

    metric.update(est, ref)
    before = metric.compute()
    assert before.dtype == torch.float32 and before.device.type == "cuda"

    for op in (
        lambda m: m.half(),
        lambda m: m.bfloat16(),
        lambda m: m.float(),
        lambda m: m.to(dtype=torch.bfloat16),
        lambda m: m.to(device="cuda", dtype=torch.float16),
    ):
        op(metric)
        assert metric.sum_distance.dtype == torch.float64
        assert metric.total.dtype == torch.int64
        assert metric.sum_distance.device.type == "cuda"
        assert metric.total.device.type == "cuda"
        assert torch.equal(metric.compute(), before)


_COLD_RACE_CHILD = r"""
import json
import threading
import torch
from torchzimtohrli import _cuda_fused
from torchzimtohrli.functional import zimtohrli

ref = torch.linspace(-0.6, 0.6, 4096, device="cuda", dtype=torch.float32)
est = (ref.roll(11) * 0.8).contiguous()
n_threads = 16
barrier = threading.Barrier(n_threads)
bits = [None] * n_threads
errors = []

def worker(idx):
    try:
        barrier.wait(timeout=30)
        val = zimtohrli(est, ref, backend="cuda_fused")
        bits[idx] = int(val.cpu().view(torch.int32).item())
    except BaseException as exc:
        errors.append((idx, type(exc).__name__, repr(exc)))

threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
for t in threads:
    t.start()
for t in threads:
    t.join(timeout=60)

serial = int(zimtohrli(est, ref, backend="cuda_fused").cpu().view(torch.int32).item())
k_info = _cuda_fused._kernels.cache_info()
a_info = _cuda_fused.available.cache_info()
print(json.dumps({
    "errors": errors,
    "bits": bits,
    "serial": serial,
    "kernel_misses": k_info.misses,
    "kernel_hits": k_info.hits,
    "kernel_currsize": k_info.currsize,
    "avail_misses": a_info.misses,
    "avail_hits": a_info.hits,
    "avail_currsize": a_info.currsize,
}), flush=True)
"""


@_CUDA
def test_cuda_16_thread_cold_nvrtc_compile_race():
    """16 threads racing cold NVRTC compilation match serial bitwise with 1 compile per key."""
    import json

    trials = int(os.environ.get("TORCHZIMTOHRLI_COLD_RACE_TRIALS", "3"))
    assert trials >= 1
    baseline_serial: int | None = None
    for trial in range(trials):
        proc = subprocess.run(
            [sys.executable, "-u", "-c", _COLD_RACE_CHILD],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"trial {trial} failed (rc={proc.returncode}): {proc.stderr}"
        data: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
        assert data["errors"] == [], f"trial {trial}: thread errors {data['errors']}"
        assert len(set(data["bits"])) == 1, f"trial {trial}: thread outputs diverged {data['bits']}"
        assert data["bits"][0] == data["serial"], f"trial {trial}: race output != serial"
        if baseline_serial is None:
            baseline_serial = data["serial"]
        else:
            assert data["serial"] == baseline_serial, f"trial {trial}: cross-process drift"
        # One compile each for frontend.cu, nsim.cu and walk.cu. The 17 scores (16 racing, 1
        # serial) ask for kernels 238 times in all, so every other request is a hit.
        assert data["kernel_misses"] == 3, f"trial {trial}: expected 3 misses, got {data}"
        assert data["kernel_currsize"] == 3, f"trial {trial}: expected currsize 3, got {data}"
        assert data["kernel_hits"] == 235, f"trial {trial}: expected 235 hits, got {data}"
        # Availability probe also runs strictly once per device
        assert data["avail_misses"] == 1, f"trial {trial}: expected 1 avail miss, got {data}"
        assert data["avail_currsize"] == 1


def _lane_isolation_probe_spec(
    lanes_pairs: int, samples: int
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
    """Return probed lane indices (including walk chunk boundaries) and boundary pairs."""
    if lanes_pairs < 2:
        raise ValueError("lane isolation probe requires at least 2 lanes")
    frames = (samples + 563) // 564
    chunks = _alignment._walk_chunks(lanes_pairs, frames)
    indices = {0, lanes_pairs - 1}
    boundary_pairs: list[tuple[int, int]] = []
    offset = 0
    for size in chunks[:-1]:
        offset += size
        boundary_pairs.append((offset - 1, offset))
        indices.update((offset - 1, offset))
    if not boundary_pairs and lanes_pairs >= 4:
        mid = lanes_pairs // 2
        boundary_pairs.append((mid - 1, mid))
        indices.update((mid - 1, mid))
    return tuple(sorted(indices)), tuple(boundary_pairs)


def _build_lane_isolation_batch(
    lanes_pairs: int,
    samples: int,
    *,
    device: torch.device | str,
    probe_lanes: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a batch whose probed lanes have distinct spectral content in [-1, 1].

    Avoids polarity negation (``-x``), which preserves linear-analyzer squared
    energy bitwise and therefore cannot distinguish lane copying.
    """
    t = torch.arange(samples, device=device, dtype=torch.float32)
    tau_over_fs = 2.0 * torch.pi / 48_000.0
    base = torch.sin(t * (tau_over_fs * 440.0)) * 0.5
    ref = base.unsqueeze(0).expand(lanes_pairs, samples).contiguous()
    est = (base.roll(19) * 0.7).unsqueeze(0).expand(lanes_pairs, samples).contiguous()

    def _recipe(slot: int) -> torch.Tensor:
        if slot == 0:
            return 0.45 * base + 0.35 * torch.sin(t * (tau_over_fs * 1600.0))
        if slot == 1:
            return 0.45 * torch.sin(t * (tau_over_fs * 4800.0)) + 0.35 * torch.sin(
                t * (tau_over_fs * 9600.0)
            )
        if slot == 2:
            return (
                0.30 * torch.sin(t * (tau_over_fs * 1200.0))
                + 0.30 * torch.sin(t * (tau_over_fs * 3200.0))
                + 0.30 * torch.sin(t * (tau_over_fs * 6400.0))
            )
        freq = 1800.0 + 700.0 * slot
        return 0.45 * torch.sin(t * (tau_over_fs * freq)) + 0.30 * torch.sin(
            t * (tau_over_fs * (freq * 1.5))
        )

    for slot, lane in enumerate(lane for lane in probe_lanes if lane != 0):
        est[lane] = _recipe(slot)
    return ref, est


def _assert_standalone_lane_separation(
    standalone: dict[int, torch.Tensor],
    *,
    lanes_pairs: int,
    boundary_pairs: tuple[tuple[int, int], ...] = (),
    min_separation: float = 1e-3,
) -> None:
    """Assert standalone probed lanes are finite and spectrally separated before batching."""
    last_lane = lanes_pairs - 1
    if 0 not in standalone or last_lane not in standalone:
        raise AssertionError("standalone probe must include first and last lanes")
    for lane, single in standalone.items():
        if not torch.isfinite(single).all():
            raise AssertionError(f"nonfinite standalone score for lane {lane}")
    first_score = float(standalone[0].item())
    for lane, single in standalone.items():
        if lane == 0:
            continue
        score = float(single.item())
        sep = abs(first_score - score)
        if sep <= min_separation:
            raise AssertionError(
                f"lane {lane} is not spectrally distinct from lane 0: "
                f"|{first_score:.6g} - {score:.6g}| = {sep:.6g} <= {min_separation}"
            )
    for left, right in boundary_pairs:
        if left not in standalone or right not in standalone:
            raise AssertionError(f"boundary pair {(left, right)} missing from standalone probe")
        left_score = float(standalone[left].item())
        right_score = float(standalone[right].item())
        sep = abs(left_score - right_score)
        if sep <= min_separation:
            raise AssertionError(
                f"boundary lanes {(left, right)} are not spectrally distinct: "
                f"|{left_score:.6g} - {right_score:.6g}| = {sep:.6g} <= {min_separation}"
            )


def _assert_batch_matches_standalone(
    batch_out: torch.Tensor,
    standalone: dict[int, torch.Tensor],
    *,
    lanes_pairs: int,
    boundary_pairs: tuple[tuple[int, int], ...] = (),
    min_separation: float = 1e-3,
) -> None:
    """Assert batch scores match standalone per-lane scores bitwise on separated lanes."""
    _assert_standalone_lane_separation(
        standalone,
        lanes_pairs=lanes_pairs,
        boundary_pairs=boundary_pairs,
        min_separation=min_separation,
    )
    if batch_out.shape != (lanes_pairs,):
        raise AssertionError(f"expected shape {(lanes_pairs,)}, got {tuple(batch_out.shape)}")
    if not torch.isfinite(batch_out).all():
        raise AssertionError("nonfinite batch score")
    for lane, single in standalone.items():
        if not torch.equal(batch_out[lane], single):
            raise AssertionError(
                f"lane isolation mismatch at lane {lane}: "
                f"batch={batch_out[lane].item()!r} != standalone={single.item()!r}"
            )


def test_lane_isolation_probe_and_planted_controls_on_cpu():
    """Verify spectral lane-isolation helper, chunk-boundary selection, and lane-copy rejection."""
    # Exact admitted ceiling probe indices cover both sides of the (14, 14) walk chunk boundary.
    assert _lane_isolation_probe_spec(28, 816_000) == ((0, 13, 14, 27), ((13, 14),))
    assert _lane_isolation_probe_spec(64, 384_000) == ((0, 31, 32, 63), ((31, 32),))

    lanes_pairs, samples = 4, 1128
    probe_lanes, boundary_pairs = _lane_isolation_probe_spec(lanes_pairs, samples)
    assert probe_lanes == (0, 1, 2, 3)
    assert boundary_pairs == ((1, 2),)

    with torch.no_grad():
        ref, est = _build_lane_isolation_batch(
            lanes_pairs, samples, device="cpu", probe_lanes=probe_lanes
        )

        # Demonstrate why polarity negation (-est) is a false-pass probe: linear
        # analyzer squaring erases the sign bit, yielding bitwise identical scores.
        neg_est = est[0].unsqueeze(0).expand(lanes_pairs, samples).clone()
        neg_est[-1] = -neg_est[-1]
        neg_standalone = {
            lane: zimtohrli(neg_est[lane], ref[lane], backend="torch") for lane in (0, lanes_pairs - 1)
        }
        assert torch.equal(neg_standalone[0], neg_standalone[lanes_pairs - 1])
        with pytest.raises(AssertionError, match="not spectrally distinct"):
            _assert_standalone_lane_separation(neg_standalone, lanes_pairs=lanes_pairs)

        # Spectrally distinct probe lanes must separate BEFORE batch evaluation.
        standalone = {
            lane: zimtohrli(est[lane], ref[lane], backend="torch") for lane in probe_lanes
        }
        _assert_standalone_lane_separation(
            standalone, lanes_pairs=lanes_pairs, boundary_pairs=boundary_pairs
        )
        assert abs(standalone[0].item() - standalone[lanes_pairs - 1].item()) > 1e-3

        batch_out = zimtohrli(est, ref, backend="torch")
        _assert_batch_matches_standalone(
            batch_out, standalone, lanes_pairs=lanes_pairs, boundary_pairs=boundary_pairs
        )

        # Planted lane-copy negative controls must fail loudly.
        copied_last = batch_out.clone()
        copied_last[-1] = copied_last[0]
        with pytest.raises(AssertionError, match="lane isolation mismatch at lane 3"):
            _assert_batch_matches_standalone(
                copied_last, standalone, lanes_pairs=lanes_pairs, boundary_pairs=boundary_pairs
            )

        copied_boundary = batch_out.clone()
        copied_boundary[2] = copied_boundary[1]
        with pytest.raises(AssertionError, match="lane isolation mismatch at lane 2"):
            _assert_batch_matches_standalone(
                copied_boundary, standalone, lanes_pairs=lanes_pairs, boundary_pairs=boundary_pairs
            )


@_CUDA
@pytest.mark.skipif(
    os.environ.get("TORCHZIMTOHRLI_FULL_CUDA") != "1",
    reason="opt-in full-ceiling 816k-sample CUDA probe (set TORCHZIMTOHRLI_FULL_CUDA=1)",
)
def test_cuda_max_extent_816k_and_64x384k_runtime_probe():
    """Runtime probe at the exact admitted (28, 816_000) and (64, 384_000) ceilings."""
    with torch.no_grad():
        for lanes_pairs, samples in ((28, 816_000), (64, 384_000)):
            probe_lanes, boundary_pairs = _lane_isolation_probe_spec(lanes_pairs, samples)
            ref, est = _build_lane_isolation_batch(
                lanes_pairs, samples, device="cuda", probe_lanes=probe_lanes
            )
            standalone = {
                lane: zimtohrli(est[lane], ref[lane], backend="cuda_fused")
                for lane in probe_lanes
            }
            # Assert first-lane vs last-lane and chunk-boundary separation BEFORE batching.
            _assert_standalone_lane_separation(
                standalone, lanes_pairs=lanes_pairs, boundary_pairs=boundary_pairs
            )
            batch_out = zimtohrli(est, ref, backend="cuda_fused")
            _assert_batch_matches_standalone(
                batch_out, standalone, lanes_pairs=lanes_pairs, boundary_pairs=boundary_pairs
            )
            # Planted lane-copy negative controls prove the check rejects lane aliasing.
            copied_last = batch_out.clone()
            copied_last[-1] = copied_last[0]
            with pytest.raises(AssertionError, match=f"lane isolation mismatch at lane {lanes_pairs - 1}"):
                _assert_batch_matches_standalone(
                    copied_last, standalone, lanes_pairs=lanes_pairs, boundary_pairs=boundary_pairs
                )
            for left, right in boundary_pairs:
                copied_boundary = batch_out.clone()
                copied_boundary[right] = copied_boundary[left]
                with pytest.raises(AssertionError, match=f"lane isolation mismatch at lane {right}"):
                    _assert_batch_matches_standalone(
                        copied_boundary,
                        standalone,
                        lanes_pairs=lanes_pairs,
                        boundary_pairs=boundary_pairs,
                    )
            del ref, est, batch_out, standalone
            torch.cuda.empty_cache()
