"""Persistent pinned Google C++ + Hypothesis differential discovery fuzzer.

Discovery tooling (NOT verification evidence) for probing torchzimtohrli against
unmodified google/zimtohrli@bca3c9cd + highway@7fff3c66 compiled with
-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC on a digest-pinned
Modal Linux container (gcc:14.2.0-bookworm, L4 GPU, 16 vCPU).

The 1e-6 --abs-tol default is a discovery triage threshold chosen in this
harness, not an approved release tolerance or verification verdict.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

HERE = Path(__file__).resolve().parent


def _load_protocol():
    module_name = "_pyohrli_fuzz_protocol"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, HERE / "protocol.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_protocol = _load_protocol()
DEFAULT_ABS_TOL = _protocol.DEFAULT_ABS_TOL
DEFAULT_MAX_NON_BIT_EXACT_WITNESSES = _protocol.DEFAULT_MAX_NON_BIT_EXACT_WITNESSES
DEFAULT_RLIMIT_AS_MB = _protocol.DEFAULT_RLIMIT_AS_MB
EXPECTED_HWY_TARGET = _protocol.EXPECTED_HWY_TARGET
FRAME_HOP = _protocol.FRAME_HOP
GOOGLE_ZIMTOHRLI_COMMIT = _protocol.GOOGLE_ZIMTOHRLI_COMMIT
HIGHWAY_COMMIT = _protocol.HIGHWAY_COMMIT
MAX_PUBLIC_SAMPLES = _protocol.MAX_PUBLIC_SAMPLES
PYOHRLI_CXXFLAGS = _protocol.PYOHRLI_CXXFLAGS
SAMPLE_RATE = _protocol.SAMPLE_RATE
CppEvalResult = _protocol.CppEvalResult
DivergenceClassification = _protocol.DivergenceClassification
EvalSnapshot = _protocol.EvalSnapshot
PersistentPyohrliWorker = _protocol.PersistentPyohrliWorker
StateLeakageError = _protocol.StateLeakageError
UlpProbeOutcome = _protocol.UlpProbeOutcome
build_non_bit_exact_witness = _protocol.build_non_bit_exact_witness
build_worker_command = _protocol.build_worker_command
check_order_permutation_invariance = _protocol.check_order_permutation_invariance
classify_divergence = _protocol.classify_divergence
float32_to_hex = _protocol.float32_to_hex
hash_alignment_path = _protocol.hash_alignment_path


def _array_sha256(arr) -> str:
    import numpy as np

    raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    return hashlib.sha256(raw).hexdigest()


def _pair_sha256(ref_1d, est_1d) -> str:
    """Compute a deterministic SHA-256 over a mono (ref, est) float32 pair."""
    import numpy as np

    ref_raw = np.ascontiguousarray(ref_1d, dtype="<f4")
    est_raw = np.ascontiguousarray(est_1d, dtype="<f4")
    h = hashlib.sha256()
    h.update(struct.pack("<2Q", int(ref_raw.shape[0]), int(est_raw.shape[0])))
    h.update(ref_raw.tobytes())
    h.update(est_raw.tobytes())
    return h.hexdigest()


def _json_float(value: float | None) -> float | None:
    if value is None:
        return None
    return float(value) if math.isfinite(value) else None


def _write_f32(path: Path, arr_1d) -> int:
    import numpy as np

    buf = np.ascontiguousarray(arr_1d, dtype="<f4")
    if buf.ndim != 1:
        raise ValueError(f"Expected 1D float32 array, got shape {buf.shape}")
    path.write_bytes(buf.tobytes())
    return int(buf.shape[0])


def _eval_cpp_channel(
    worker: PersistentPyohrliWorker,
    tmp_dir: Path,
    ref_1d,
    est_1d,
    *,
    tag: str = "eval",
    verify_distance: bool = False,
) -> CppEvalResult:
    ref_path = tmp_dir / f"{tag}_ref.f32"
    est_path = tmp_dir / f"{tag}_est.f32"
    n = _write_f32(ref_path, ref_1d)
    n_est = _write_f32(est_path, est_1d)
    if n != n_est:
        raise ValueError(f"Mismatched channel lengths: {n} vs {n_est}")
    return worker.eval_f32_files(ref_path, est_path, n, verify_distance=verify_distance)


def _perturb_array_1ulp(arr_1d, direction: int):
    import numpy as np

    base = np.ascontiguousarray(arr_1d, dtype=np.float32)
    target = np.float32(1.0 if direction > 0 else -1.0)
    stepped = np.nextafter(base, target, dtype=np.float32)
    return np.clip(stepped, np.float32(-1.0), np.float32(1.0)).astype(np.float32, copy=False)


def _torch_eval_channel_public(ref_1d, est_1d, *, device: str, backend: str) -> float:
    import torch
    from torchzimtohrli.functional import zimtohrli

    with torch.no_grad():
        ref_t = torch.from_numpy(ref_1d).to(device=device, dtype=torch.float32)
        est_t = torch.from_numpy(est_1d).to(device=device, dtype=torch.float32)
        return float(zimtohrli(est_t, ref_t, backend=backend).item())


def _torch_eval_channel_with_path(ref_1d, est_1d, *, device: str, backend: str) -> EvalSnapshot:
    """Evaluate public distance + diagnostic DTW path hash for one mono channel."""
    import torch
    from torchzimtohrli import _api
    from torchzimtohrli.functional import zimtohrli

    with torch.no_grad():
        ref_t = torch.from_numpy(ref_1d).to(device=device, dtype=torch.float32)
        est_t = torch.from_numpy(est_1d).to(device=device, dtype=torch.float32)
        public_val = float(zimtohrli(est_t, ref_t, backend=backend).item())
        _, trace = _api._score(
            ref_t.view(1, 1, -1),
            est_t.view(1, 1, -1),
            diagnostics=True,
            backend=backend,
        )
        assert trace is not None
        diag_val = float(trace.distances[0, 0].item())
        if float32_to_hex(public_val) != float32_to_hex(diag_val):
            raise AssertionError(
                f"Public zimtohrli ({float32_to_hex(public_val)}) != diagnostic ({float32_to_hex(diag_val)})"
            )
        path_len = int(trace.lengths[0].item())
        pairs = trace.paths[0, :path_len].cpu().tolist()
        path_sha = hash_alignment_path([(int(a), int(b)) for a, b in pairs])
        return EvalSnapshot(distance=public_val, path_len=path_len, path_sha256=path_sha)


def _classify_channel_divergence(
    worker: PersistentPyohrliWorker,
    tmp_dir: Path,
    ref_1d,
    est_1d,
    cpp_res: CppEvalResult,
    *,
    device: str,
    backend: str,
    abs_tol: float,
    torch_eval_fn=None,
) -> tuple[DivergenceClassification, EvalSnapshot]:
    """Run path extraction and ±1 ULP probes whenever |torch - cpp| > abs_tol."""
    baseline_cpp = EvalSnapshot(
        distance=cpp_res.distance,
        path_len=cpp_res.path_len,
        path_sha256=cpp_res.path_sha256,
    )
    if torch_eval_fn is None:
        baseline_torch = _torch_eval_channel_with_path(ref_1d, est_1d, device=device, backend=backend)
    else:
        baseline_torch = torch_eval_fn(ref_1d, est_1d)

    # Fast check: if same path or non-finite, no need to run ±1 ULP probes.
    if (
        baseline_cpp.path_sha256 == baseline_torch.path_sha256
        and baseline_cpp.path_len == baseline_torch.path_len
    ) or not (math.isfinite(baseline_cpp.distance) and math.isfinite(baseline_torch.distance)):
        return (
            classify_divergence(baseline_cpp, baseline_torch, [], abs_tol=abs_tol),
            baseline_torch,
        )

    probe_specs = (
        ("ref+1ulp", _perturb_array_1ulp(ref_1d, +1), est_1d),
        ("ref-1ulp", _perturb_array_1ulp(ref_1d, -1), est_1d),
        ("est+1ulp", ref_1d, _perturb_array_1ulp(est_1d, +1)),
        ("est-1ulp", ref_1d, _perturb_array_1ulp(est_1d, -1)),
    )
    outcomes: list[UlpProbeOutcome] = []
    for label, p_ref, p_est in probe_specs:
        p_cpp_res = _eval_cpp_channel(worker, tmp_dir, p_ref, p_est, tag=f"ulp_{label}")
        p_cpp = EvalSnapshot(
            distance=p_cpp_res.distance,
            path_len=p_cpp_res.path_len,
            path_sha256=p_cpp_res.path_sha256,
        )
        if torch_eval_fn is None:
            p_torch = _torch_eval_channel_with_path(p_ref, p_est, device=device, backend=backend)
        else:
            p_torch = torch_eval_fn(p_ref, p_est)
        outcomes.append(UlpProbeOutcome(label=label, cpp=p_cpp, torch=p_torch))

    return (
        classify_divergence(baseline_cpp, baseline_torch, outcomes, abs_tol=abs_tol),
        baseline_torch,
    )


# ---------------------------------------------------------------------------
# Waveform synthesis helpers (deterministic, bounded in [-1, 1] float32)
# ---------------------------------------------------------------------------

def _make_waveform_pair(
    *,
    family: str,
    samples: int,
    channels: int,
    seed: int,
    amp: float,
    freq_hz: float,
    shift: int,
    noise_level: float,
    asymmetric_right_mode: str = "noise",
):
    """Synthesize a deterministic (ref, est) pair of shape [channels, samples] in [-1, 1] f32."""
    import numpy as np

    rng = np.random.default_rng(seed)
    t = np.arange(samples, dtype=np.float64)

    def make_mono(ch_seed: int, ch_freq: float):
        ch_rng = np.random.default_rng(ch_seed)
        if family == "broadband_noise":
            ref = ch_rng.uniform(-amp, amp, size=samples).astype(np.float32)
            est = np.clip(
                ref.astype(np.float64) + ch_rng.normal(0.0, noise_level, size=samples),
                -1.0,
                1.0,
            ).astype(np.float32)
        elif family == "multi_sine":
            f1 = ch_freq
            f2 = min(19500.0, ch_freq * 2.37 + 113.0)
            sig = 0.6 * np.sin(math.tau * f1 * t / SAMPLE_RATE) + 0.4 * np.cos(
                math.tau * f2 * t / SAMPLE_RATE + 0.3
            )
            ref = np.clip(amp * sig, -1.0, 1.0).astype(np.float32)
            phase_delta = 0.05 + 0.4 * noise_level
            sig2 = 0.6 * np.sin(math.tau * f1 * t / SAMPLE_RATE + phase_delta) + 0.4 * np.cos(
                math.tau * (f2 * (1.0 + 0.01 * noise_level)) * t / SAMPLE_RATE
            )
            est = np.clip(amp * sig2, -1.0, 1.0).astype(np.float32)
        elif family == "impulse_burst":
            ref = np.zeros(samples, dtype=np.float32)
            est = np.zeros(samples, dtype=np.float32)
            pos = shift % samples
            ref[pos] = np.float32(amp)
            if samples > 1:
                est[(pos + 1) % samples] = np.float32(amp * (1.0 - 0.5 * noise_level))
            else:
                est[0] = np.float32(-amp)
        elif family == "silence_plateau":
            # Exact digital silence runs with optional localized burst to trigger DTW plateaus.
            ref = np.zeros(samples, dtype=np.float32)
            est = np.zeros(samples, dtype=np.float32)
            if samples >= 16 and (ch_seed & 1):
                burst_len = min(samples // 4, 256)
                start = (shift % max(1, samples - burst_len))
                burst = (amp * np.sin(math.tau * ch_freq * np.arange(burst_len) / SAMPLE_RATE)).astype(
                    np.float32
                )
                ref[start : start + burst_len] = burst
                est_start = min(samples - burst_len, start + (shift % 5))
                est[est_start : est_start + burst_len] = burst
            elif (ch_seed & 2):
                est = np.full(samples, np.float32(-0.0), dtype=np.float32)
        elif family == "periodic_loop":
            # Exact repeating period creates flat DTW plateaus across identical frames.
            period = max(4, min(samples, FRAME_HOP if (ch_seed & 1) else 480))
            base = (amp * np.sin(math.tau * np.arange(period) * 3.0 / period)).astype(np.float32)
            reps = (samples + period - 1) // period
            ref = np.tile(base, reps)[:samples].astype(np.float32, copy=True)
            est = np.roll(ref, shift % period).astype(np.float32, copy=True)
            if noise_level > 0.0 and (ch_seed & 2):
                est = _perturb_array_1ulp(est, +1 if (ch_seed & 4) else -1)
        elif family == "repeated_segments":
            # [A, A, ..., A, B] vs [A, ..., A, B, B]: canonical DTW tie corridor.
            seg = max(1, min(FRAME_HOP, samples // 3 if samples >= 3 else 1))
            seg_a = (amp * np.sin(math.tau * ch_freq * np.arange(seg) / SAMPLE_RATE)).astype(np.float32)
            seg_b = (amp * np.cos(math.tau * (ch_freq * 1.7) * np.arange(seg) / SAMPLE_RATE)).astype(
                np.float32
            )
            n_segs = max(1, (samples + seg - 1) // seg)
            if n_segs >= 3:
                ref_blocks = [seg_a] * (n_segs - 1) + [seg_b]
                est_blocks = [seg_a] * (n_segs - 2) + [seg_b, seg_b]
            else:
                ref_blocks = [seg_a] * n_segs
                est_blocks = [seg_b] * n_segs
            ref = np.concatenate(ref_blocks)[:samples].astype(np.float32, copy=True)
            est = np.concatenate(est_blocks)[:samples].astype(np.float32, copy=True)
        elif family == "frame_drop_dup":
            # Drop or duplicate a 10ms (480) or 1-block (564) segment, then re-match length.
            ref = (
                amp * np.sin(math.tau * ch_freq * t / SAMPLE_RATE)
                + (0.3 * amp) * ch_rng.uniform(-1.0, 1.0, size=samples)
            )
            ref = np.clip(ref, -1.0, 1.0).astype(np.float32)
            seg = 480 if (ch_seed & 1) else FRAME_HOP
            if samples > 2 * seg:
                cut = seg + (shift % (samples - 2 * seg))
                if ch_seed & 2:
                    # Drop segment and pad tail with zeros.
                    est = np.concatenate([ref[:cut], ref[cut + seg :], np.zeros(seg, dtype=np.float32)])
                else:
                    # Duplicate segment and trim tail.
                    est = np.concatenate([ref[: cut + seg], ref[cut : cut + seg], ref[cut + seg :]])[:samples]
                est = est.astype(np.float32, copy=True)
            else:
                est = np.roll(ref, 1 if samples > 1 else 0).astype(np.float32, copy=True)
        elif family == "near_identical":
            # Differ by 1..4 ULPs or tiny scale factor to stress DTW tie boundaries.
            ref = np.clip(
                amp * np.sin(math.tau * ch_freq * t / SAMPLE_RATE)
                + 0.25 * amp * ch_rng.uniform(-1.0, 1.0, size=samples),
                -1.0,
                1.0,
            ).astype(np.float32)
            est = ref.copy()
            steps = 1 + (shift % 4)
            direction = +1 if (ch_seed & 1) else -1
            for _ in range(steps):
                est = _perturb_array_1ulp(est, direction)
        elif family == "extreme_dynamic":
            mode = ch_seed % 4
            if mode == 0:
                # Subnormal / near-zero floor.
                ref = np.full(samples, np.float32(1e-40), dtype=np.float32)
                est = np.full(samples, np.float32(-1e-40), dtype=np.float32)
            elif mode == 1:
                # Full-scale Nyquist vs DC.
                ref = np.where((np.arange(samples) & 1) == 0, np.float32(amp), np.float32(-amp))
                est = np.full(samples, np.float32(amp * 0.5), dtype=np.float32)
            elif mode == 2:
                # Loud leading burst followed by quiet tail (exercises WindowMean prefix sums).
                burst_n = min(samples, max(1, min(2048, samples // 4)))
                ref = np.full(samples, np.float32(1e-6), dtype=np.float32)
                ref[:burst_n] = (
                    0.95 * np.sin(math.tau * ch_freq * np.arange(burst_n) / SAMPLE_RATE)
                ).astype(np.float32)
                est = np.zeros(samples, dtype=np.float32)
            else:
                # Clipped square vs soft sine.
                s = np.sin(math.tau * ch_freq * t / SAMPLE_RATE)
                ref = np.where(s >= 0, np.float32(1.0), np.float32(-1.0))
                est = (0.25 * s).astype(np.float32)
        else:
            raise ValueError(f"Unknown waveform family: {family!r}")
        return np.clip(ref, np.float32(-1.0), np.float32(1.0)), np.clip(
            est, np.float32(-1.0), np.float32(1.0)
        )

    r0, e0 = make_mono(seed, freq_hz)
    if channels == 1:
        return r0[None, :], e0[None, :]

    # Stereo L/R asymmetry modes: ensure left and right channels differ strongly.
    if asymmetric_right_mode == "silent":
        r1 = np.zeros(samples, dtype=np.float32)
        e1 = np.zeros(samples, dtype=np.float32)
    elif asymmetric_right_mode == "swap":
        r1, e1 = e0.copy(), r0.copy()
    elif asymmetric_right_mode == "degraded":
        r1, _ = make_mono(seed + 7919, min(19000.0, freq_hz * 1.41 + 77.0))
        e1 = np.clip(
            r1.astype(np.float64) + rng.uniform(-0.8, 0.8, size=samples), -1.0, 1.0
        ).astype(np.float32)
    else:
        r1, e1 = make_mono(seed + 104729, min(19000.0, freq_hz * 0.63 + 211.0))
    return np.stack([r0, r1], axis=0), np.stack([e0, e1], axis=0)


# ---------------------------------------------------------------------------
# Stage 1: Startup SSE2, VERIFY_DISTANCE, state-leakage, and 816,001 rejection
# ---------------------------------------------------------------------------

def run_worker_and_boundary_gates(
    worker_bin: Path,
    tmp_dir: Path,
    *,
    has_cuda: bool,
) -> dict[str, Any]:
    import numpy as np
    import torch
    from torchzimtohrli.functional import zimtohrli

    cmd = build_worker_command(worker_bin, rlimit_as_mb=DEFAULT_RLIMIT_AS_MB)

    # Build 8 diverse pairs for order-permutation + VERIFY_DISTANCE checks.
    gate_specs = [
        ("silence_564", "silence_plateau", 564, 1, 101),
        ("boundary_1", "broadband_noise", 1, 1, 102),
        ("boundary_563", "multi_sine", 563, 1, 103),
        ("boundary_565", "impulse_burst", 565, 1, 104),
        ("periodic_1128", "periodic_loop", 1128, 1, 105),
        ("repeated_2256", "repeated_segments", 2256, 1, 106),
        ("dropdup_4097", "frame_drop_dup", 4097, 1, 107),
        ("extreme_8192", "extreme_dynamic", 8192, 1, 108),
    ]
    pairs: list[tuple[str, Path, Path, int]] = []
    for label, fam, n, ch, sd in gate_specs:
        ref, est = _make_waveform_pair(
            family=fam, samples=n, channels=ch, seed=sd, amp=0.8, freq_hz=1001.0, shift=17, noise_level=0.15
        )
        rp = tmp_dir / f"gate_{label}_ref.f32"
        ep = tmp_dir / f"gate_{label}_est.f32"
        _write_f32(rp, ref[0])
        _write_f32(ep, est[0])
        pairs.append((label, rp, ep, n))

    def fresh_eval(rp: Path, ep: Path, n: int) -> CppEvalResult:
        with PersistentPyohrliWorker(cmd) as w:
            return w.eval_f32_files(rp, ep, n, verify_distance=True)

    with PersistentPyohrliWorker(cmd) as worker:
        assert worker.ready_info is not None
        ready_dict = {
            "hwy_target": worker.ready_info.hwy_target,
            "hwy_static_hex": worker.ready_info.hwy_static_hex,
            "hwy_targets_hex": worker.ready_info.hwy_targets_hex,
            "compiler_version": worker.ready_info.compiler_version,
            "google_commit": worker.ready_info.google_commit,
        }
        worker.ping()
        # Cross-check VERIFY_DISTANCE on all 8 gate pairs.
        verified = 0
        for _, rp, ep, n in pairs:
            worker.eval_f32_files(rp, ep, n, verify_distance=True)
            verified += 1
        perm_report = check_order_permutation_invariance(worker, fresh_eval, pairs)

    # Check 816,001 rejection on torchzimtohrli CPU and CUDA.
    rejection: dict[str, Any] = {}
    for dev in ("cpu", "cuda") if has_cuda else ("cpu",):
        over = torch.zeros(MAX_PUBLIC_SAMPLES + 1, dtype=torch.float32, device=dev)
        try:
            zimtohrli(over, over, backend="torch" if dev == "cpu" else "cuda_fused")
        except ValueError as exc:
            rejection[dev] = {"rejected": True, "error": str(exc)}
        else:
            raise AssertionError(f"Expected ValueError at {MAX_PUBLIC_SAMPLES + 1} samples on {dev}")

    return {
        "ready": ready_dict,
        "verify_distance_exact_matches": verified,
        "order_permutation": perm_report,
        "limit_816001_rejection": rejection,
    }


# ---------------------------------------------------------------------------
# Stage 2: Planted negative controls (Hypothesis catches & shrinks)
# ---------------------------------------------------------------------------

def run_planted_controls(
    worker: PersistentPyohrliWorker,
    tmp_dir: Path,
    *,
    has_cuda: bool,
    abs_tol: float,
) -> dict[str, Any]:
    import hypothesis
    from hypothesis import HealthCheck, Verbosity, given, settings, strategies as st
    import numpy as np
    import torch
    from torchzimtohrli import _cuda_fused

    results: dict[str, Any] = {}

    # Control 1: +1e-4 distance bias on torchzimtohrli.
    bias_witness: dict[str, Any] = {}

    @settings(
        max_examples=40,
        database=None,
        deadline=None,
        derandomize=True,
        verbosity=Verbosity.quiet,
        print_blob=False,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(
        samples=st.integers(min_value=64, max_value=1200),
        seed=st.integers(min_value=0, max_value=10000),
        amp=st.floats(min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False),
    )
    def check_planted_bias(samples: int, seed: int, amp: float) -> None:
        ref, est = _make_waveform_pair(
            family="broadband_noise",
            samples=samples,
            channels=1,
            seed=seed,
            amp=amp,
            freq_hz=1000.0,
            shift=3,
            noise_level=0.1,
        )
        cpp_res = _eval_cpp_channel(worker, tmp_dir, ref[0], est[0], tag="ctrl_bias")
        dev = "cuda" if has_cuda else "cpu"
        bkn = "cuda_fused" if has_cuda else "torch"

        def biased_eval(r, e) -> EvalSnapshot:
            snap = _torch_eval_channel_with_path(r, e, device=dev, backend=bkn)
            return EvalSnapshot(
                distance=snap.distance + 1e-4,
                path_len=snap.path_len,
                path_sha256=snap.path_sha256,
            )

        snap = biased_eval(ref[0], est[0])
        if abs(snap.distance - cpp_res.distance) > abs_tol:
            cls, _ = _classify_channel_divergence(
                worker,
                tmp_dir,
                ref[0],
                est[0],
                cpp_res,
                device=dev,
                backend=bkn,
                abs_tol=abs_tol,
                torch_eval_fn=biased_eval,
            )
            bias_witness.clear()
            bias_witness.update(
                {
                    "samples": samples,
                    "seed": seed,
                    "amp": amp,
                    "cpp_dist": cpp_res.distance,
                    "biased_torch_dist": snap.distance,
                    "abs_diff": cls.abs_diff,
                    "classification": cls.classification,
                }
            )
            raise AssertionError(f"Planted +1e-4 bias detected: {cls.classification}")

    try:
        check_planted_bias()
    except AssertionError:
        if bias_witness.get("classification") != "same_path_divergence":
            raise AssertionError(
                f"Expected same_path_divergence for planted bias, got {bias_witness}"
            )
        results["planted_bias_1e4"] = {
            "control_kind": "differential_vs_google_cpp",
            "caught_and_shrunk": True,
            "witness": bias_witness,
        }
    else:
        raise AssertionError("Planted +1e-4 bias control FAILED to trigger!")

    # Control 2: Off-by-one sample/window shift.
    shift_witness: dict[str, Any] = {}

    @settings(
        max_examples=40,
        database=None,
        deadline=None,
        derandomize=True,
        verbosity=Verbosity.quiet,
        print_blob=False,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(
        samples=st.integers(min_value=600, max_value=1800),
        seed=st.integers(min_value=0, max_value=10000),
        amp=st.floats(min_value=0.2, max_value=0.9, allow_nan=False, allow_infinity=False),
    )
    def check_planted_shift(samples: int, seed: int, amp: float) -> None:
        ref, est = _make_waveform_pair(
            family="broadband_noise",
            samples=samples,
            channels=1,
            seed=seed,
            amp=amp,
            freq_hz=1000.0,
            shift=5,
            noise_level=0.2,
        )
        cpp_res = _eval_cpp_channel(worker, tmp_dir, ref[0], est[0], tag="ctrl_shift")
        dev = "cuda" if has_cuda else "cpu"
        bkn = "cuda_fused" if has_cuda else "torch"

        def shifted_eval(r, e) -> EvalSnapshot:
            # Planted off-by-one window shift on estimate waveform.
            e_shifted = np.roll(e, 1).astype(np.float32, copy=True)
            return _torch_eval_channel_with_path(r, e_shifted, device=dev, backend=bkn)

        snap = shifted_eval(ref[0], est[0])
        if abs(snap.distance - cpp_res.distance) > abs_tol:
            cls, _ = _classify_channel_divergence(
                worker,
                tmp_dir,
                ref[0],
                est[0],
                cpp_res,
                device=dev,
                backend=bkn,
                abs_tol=abs_tol,
                torch_eval_fn=shifted_eval,
            )
            if cls.classification != "dtw_tie_flip":
                shift_witness.clear()
                shift_witness.update(
                    {
                        "samples": samples,
                        "seed": seed,
                        "amp": amp,
                        "cpp_dist": cpp_res.distance,
                        "shifted_torch_dist": snap.distance,
                        "abs_diff": cls.abs_diff,
                        "classification": cls.classification,
                    }
                )
                raise AssertionError(f"Planted off-by-one shift detected: {cls.classification}")

    try:
        check_planted_shift()
    except AssertionError:
        if shift_witness.get("classification") not in ("same_path_divergence", "path_divergence"):
            raise AssertionError(
                f"Expected genuine divergence for planted shift, got {shift_witness}"
            )
        results["planted_off_by_one_shift"] = {
            "control_kind": "differential_vs_google_cpp",
            "caught_and_shrunk": True,
            "witness": shift_witness,
        }
    else:
        raise AssertionError("Planted off-by-one shift control FAILED to trigger!")

    # Candidate-vs-unmodified-candidate check: CUDA --fmad=true contraction vs clean --fmad=false
    # candidate (when CUDA is available). This compares the mutated CUDA candidate bit-for-bit
    # against the unmodified candidate; it does NOT test Google C++ differential detection at 1e-6.
    if has_cuda:
        fmad_witness: dict[str, Any] = {}
        orig_compile = _cuda_fused._compile

        def compile_with_fmad_true(nvrtc, program, flags):
            patched = [b"--fmad=true" if f == b"--fmad=false" else f for f in flags]
            return orig_compile(nvrtc, program, patched)

        @settings(
            max_examples=40,
            database=None,
            deadline=None,
            derandomize=True,
            verbosity=Verbosity.quiet,
            print_blob=False,
            suppress_health_check=[HealthCheck.too_slow],
        )
        @given(
            samples=st.integers(min_value=1128, max_value=4097),
            seed=st.integers(min_value=0, max_value=10000),
            amp=st.floats(min_value=0.3, max_value=0.95, allow_nan=False, allow_infinity=False),
        )
        def check_planted_fmad(samples: int, seed: int, amp: float) -> None:
            ref, est = _make_waveform_pair(
                family="multi_sine",
                samples=samples,
                channels=1,
                seed=seed,
                amp=amp,
                freq_hz=1001.04,
                shift=11,
                noise_level=0.1,
            )
            cpp_res = _eval_cpp_channel(worker, tmp_dir, ref[0], est[0], tag="ctrl_fmad")
            clean_val = _torch_eval_channel_public(ref[0], est[0], device="cuda", backend="cuda_fused")

            _cuda_fused._compile = compile_with_fmad_true
            _cuda_fused._kernels.cache_clear()
            try:
                fmad_val = _torch_eval_channel_public(ref[0], est[0], device="cuda", backend="cuda_fused")
            finally:
                _cuda_fused._compile = orig_compile
                _cuda_fused._kernels.cache_clear()

            if float32_to_hex(fmad_val) != float32_to_hex(clean_val) or abs(fmad_val - cpp_res.distance) > abs_tol:
                fmad_witness.clear()
                fmad_witness.update(
                    {
                        "samples": samples,
                        "seed": seed,
                        "amp": amp,
                        "cpp_dist": cpp_res.distance,
                        "clean_cuda_fused_dist": clean_val,
                        "fmad_true_cuda_fused_dist": fmad_val,
                        "fmad_vs_clean_abs_diff": abs(fmad_val - clean_val),
                        "fmad_vs_cpp_abs_diff": abs(fmad_val - cpp_res.distance),
                        "clean_vs_cpp_abs_diff": abs(clean_val - cpp_res.distance),
                    }
                )
                raise AssertionError("Planted --fmad=true drift detected")

        try:
            check_planted_fmad()
        except AssertionError:
            results["planted_cuda_fmad_true"] = {
                "control_kind": "candidate_vs_unmodified_candidate",
                "caught_and_shrunk": True,
                "witness": fmad_witness,
            }
        finally:
            _cuda_fused._compile = orig_compile
            _cuda_fused._kernels.cache_clear()
        if "planted_cuda_fmad_true" not in results:
            raise AssertionError("Planted --fmad=true control FAILED to trigger!")

    results["summary"] = {
        "differential_vs_google_cpp": {"caught": 2, "total": 2},
        "candidate_vs_unmodified_candidate": {
            "caught": 1 if has_cuda else 0,
            "total": 1 if has_cuda else 0,
        },
    }
    return results


# ---------------------------------------------------------------------------
# Pair evaluation helper across CPU torch, CUDA torch, CUDA cuda_fused vs C++
# ---------------------------------------------------------------------------

def _evaluate_pair(
    worker: PersistentPyohrliWorker,
    tmp_dir: Path,
    ref_ct,
    est_ct,
    *,
    case_label: str,
    family: str,
    has_cuda: bool,
    run_eager: bool,
    abs_tol: float,
    stats: dict[str, Any],
) -> None:
    import numpy as np
    import torch
    from torchzimtohrli._api import distance as public_distance
    from torchzimtohrli.functional import zimtohrli

    channels, samples = int(ref_ct.shape[0]), int(ref_ct.shape[1])
    backends: list[tuple[str, str]] = []
    if has_cuda:
        backends.append(("cuda", "cuda_fused"))
        if run_eager:
            backends.append(("cuda", "torch"))
    if run_eager or not has_cuda:
        backends.append(("cpu", "torch"))

    cpp_results: list[CppEvalResult] = []
    for ch in range(channels):
        cpp_results.append(
            _eval_cpp_channel(worker, tmp_dir, ref_ct[ch], est_ct[ch], tag=f"ch{ch}")
        )

    for dev, bkn in backends:
        bkey = f"{dev}/{bkn}"
        bstat = stats["by_backend"].setdefault(
            bkey,
            {
                "channel_evals": 0,
                "bit_exact_f32": 0,
                "non_bit_exact_f32": 0,
                "within_tol": 0,
                "dtw_tie_flips": 0,
                "same_path_divergences": 0,
                "path_divergences": 0,
                "max_within_tol_abs_diff": 0.0,
                "max_tie_flip_abs_diff": 0.0,
                "max_above_threshold_abs_diff": 0.0,
            },
        )
        with torch.no_grad():
            ref_t = torch.from_numpy(ref_ct).to(device=dev, dtype=torch.float32)
            est_t = torch.from_numpy(est_ct).to(device=dev, dtype=torch.float32)
            if channels == 1:
                got_vec = [float(zimtohrli(est_t[0], ref_t[0], backend=bkn).item())]
            else:
                # Exercise both functional zimtohrli and public stereo distance reductions.
                got_t = zimtohrli(est_t, ref_t, backend=bkn)
                got_vec = [float(got_t[0].item()), float(got_t[1].item())]
                if bkn == "torch" or (dev == "cuda" and bkn == "cuda_fused" and samples >= 4096):
                    # Verify public stereo distance() agrees with channelwise zimtohrli.
                    d_none = public_distance(ref_t, est_t, reduction="none")
                    d_mean = public_distance(ref_t, est_t, reduction="mean")
                    d_rms = public_distance(ref_t, est_t, reduction="rms")
                    exp_mean = d_none.mean()
                    exp_rms = (d_none.square().mean()).double().sqrt().float()
                    if not (
                        torch.equal(d_none, got_t)
                        and torch.equal(d_mean, exp_mean)
                        and abs(float(d_rms.item()) - float(exp_rms.item())) <= 1e-6
                    ):
                        stats["above_threshold_divergences"].append(
                            {
                                "case": case_label,
                                "family": family,
                                "backend": bkey,
                                "classification": "stereo_reduction_mismatch",
                                "samples": samples,
                                "channels": channels,
                                "d_none": d_none.cpu().tolist(),
                                "got_t": got_t.cpu().tolist(),
                                "d_mean": float(d_mean.item()),
                                "d_rms": float(d_rms.item()),
                            }
                        )

        for ch in range(channels):
            bstat["channel_evals"] += 1
            cpp_r = cpp_results[ch]
            val = got_vec[ch]
            val_hex = float32_to_hex(val)
            is_bit_exact = val_hex == cpp_r.dist_f32_hex
            if is_bit_exact:
                bstat["bit_exact_f32"] += 1
            else:
                bstat["non_bit_exact_f32"] += 1
                stats["non_bit_exact_count"] += 1
                if len(stats["non_bit_exact_witnesses"]) < DEFAULT_MAX_NON_BIT_EXACT_WITNESSES:
                    nbe_snap = _torch_eval_channel_with_path(
                        ref_ct[ch], est_ct[ch], device=dev, backend=bkn
                    )
                    stats["non_bit_exact_witnesses"].append(
                        build_non_bit_exact_witness(
                            case_label=case_label,
                            family=family,
                            backend=bkey,
                            channel=ch,
                            samples=samples,
                            input_sha256=_pair_sha256(ref_ct[ch], est_ct[ch]),
                            ref_sha256=_array_sha256(ref_ct[ch]),
                            est_sha256=_array_sha256(est_ct[ch]),
                            torch_f32_hex=val_hex,
                            cpp_f32_hex=cpp_r.dist_f32_hex,
                            torch_path_len=nbe_snap.path_len,
                            torch_path_sha256=nbe_snap.path_sha256,
                            cpp_path_len=cpp_r.path_len,
                            cpp_path_sha256=cpp_r.path_sha256,
                        )
                    )
            abs_diff = abs(val - cpp_r.distance) if math.isfinite(val) and math.isfinite(cpp_r.distance) else math.inf
            if abs_diff <= abs_tol:
                bstat["within_tol"] += 1
                if abs_diff > bstat["max_within_tol_abs_diff"]:
                    bstat["max_within_tol_abs_diff"] = abs_diff
                continue

            # Exceeded discovery triage threshold: run ±1 ULP tie-flip classifier.
            cls, torch_snap = _classify_channel_divergence(
                worker,
                tmp_dir,
                ref_ct[ch],
                est_ct[ch],
                cpp_r,
                device=dev,
                backend=bkn,
                abs_tol=abs_tol,
            )
            safe_probes = [
                {
                    **p,
                    "cpp_dist": _json_float(p["cpp_dist"]),
                    "torch_dist": _json_float(p["torch_dist"]),
                    "abs_diff": _json_float(p["abs_diff"]),
                }
                for p in cls.probes
            ]
            witness = {
                "case": case_label,
                "family": family,
                "backend": bkey,
                "channel": ch,
                "channels": channels,
                "samples": samples,
                "input_sha256": _pair_sha256(ref_ct[ch], est_ct[ch]),
                "ref_sha256": _array_sha256(ref_ct[ch])[:16],
                "est_sha256": _array_sha256(est_ct[ch])[:16],
                "cpp_dist": _json_float(cpp_r.distance),
                "cpp_hex": cpp_r.dist_f32_hex,
                "torch_dist": _json_float(torch_snap.distance),
                "torch_hex": float32_to_hex(torch_snap.distance),
                "abs_diff": _json_float(cls.abs_diff),
                "classification": cls.classification,
                "same_path": cls.same_path,
                "cpp_path_len": cpp_r.path_len,
                "cpp_path_sha256": cpp_r.path_sha256[:16],
                "torch_path_len": torch_snap.path_len,
                "torch_path_sha256": torch_snap.path_sha256[:16],
                "cpp_path_flipped_on_1ulp": cls.cpp_path_flipped_on_1ulp,
                "cpp_1ulp_matched_torch_path": cls.cpp_1ulp_matched_torch_path,
                "torch_1ulp_matched_cpp_path": cls.torch_1ulp_matched_cpp_path,
                "agreeing_probe_max_diff": _json_float(cls.agreeing_probe_max_diff),
                "probes": safe_probes,
            }
            if cls.classification == "dtw_tie_flip":
                bstat["dtw_tie_flips"] += 1
                if math.isfinite(cls.abs_diff) and cls.abs_diff > bstat["max_tie_flip_abs_diff"]:
                    bstat["max_tie_flip_abs_diff"] = cls.abs_diff
                if len(stats["tie_flip_samples"]) < 25:
                    stats["tie_flip_samples"].append(witness)
            elif cls.classification == "same_path_divergence":
                bstat["same_path_divergences"] += 1
                if math.isfinite(cls.abs_diff) and cls.abs_diff > bstat["max_above_threshold_abs_diff"]:
                    bstat["max_above_threshold_abs_diff"] = cls.abs_diff
                if len(stats["above_threshold_divergences"]) < 50:
                    stats["above_threshold_divergences"].append(witness)
            else:
                bstat["path_divergences"] += 1
                if math.isfinite(cls.abs_diff) and cls.abs_diff > bstat["max_above_threshold_abs_diff"]:
                    bstat["max_above_threshold_abs_diff"] = cls.abs_diff
                if len(stats["above_threshold_divergences"]) < 50:
                    stats["above_threshold_divergences"].append(witness)


def _new_stats() -> dict[str, Any]:
    return {
        "cases": 0,
        "non_bit_exact_count": 0,
        "non_bit_exact_witnesses": [],
        "by_family": {},
        "by_backend": {},
        "tie_flip_samples": [],
        "above_threshold_divergences": [],
    }


# ---------------------------------------------------------------------------
# Stage 3: Deterministic boundary, DTW-plateau, stereo, and 815,999/816,000 suite
# ---------------------------------------------------------------------------

def run_adversarial_suite(
    worker: PersistentPyohrliWorker,
    tmp_dir: Path,
    *,
    has_cuda: bool,
    abs_tol: float,
) -> dict[str, Any]:
    stats = _new_stats()
    t0 = time.perf_counter()

    boundary_lengths = (
        1, 2, 3, 31, 32, 33, 563, 564, 565, 1127, 1128, 1129, 4095, 4096, 4097
    )
    cases: list[tuple[str, str, int, int, int, str, bool]] = []
    for idx, n in enumerate(boundary_lengths):
        cases.append((f"hop_boundary_T{n}", "broadband_noise", n, 1, 1000 + idx, "noise", True))

    # Deterministic DTW-plateau and stereo asymmetry fixtures.
    plateau_specs = (
        ("plateau_silence_564", "silence_plateau", 564, 1, 2001, "noise", True),
        ("plateau_silence_4096", "silence_plateau", 4096, 2, 2002, "silent", True),
        ("plateau_periodic_2256", "periodic_loop", 2256, 1, 2003, "noise", True),
        ("plateau_repeated_3384", "repeated_segments", 3384, 1, 2004, "noise", True),
        ("plateau_drop_4096", "frame_drop_dup", 4096, 1, 2005, "noise", True),
        ("plateau_dup_4097", "frame_drop_dup", 4097, 1, 2006, "noise", True),
        ("tie_near_identical_2256", "near_identical", 2256, 1, 2007, "noise", True),
        ("stereo_asym_silent_3948", "multi_sine", 3948, 2, 2008, "silent", True),
        ("stereo_asym_swap_4096", "broadband_noise", 4096, 2, 2009, "swap", True),
        ("stereo_asym_degraded_4097", "frame_drop_dup", 4097, 2, 2010, "degraded", True),
        ("extreme_subnormal_4096", "extreme_dynamic", 4096, 1, 2012, "noise", True),
        ("extreme_nyquist_4096", "extreme_dynamic", 4096, 1, 2013, "noise", True),
        ("extreme_burst_tail_4096", "extreme_dynamic", 4096, 1, 2014, "noise", True),
        # Long upper-boundary checks (48k, 384k, 815,999, 816,000).
        ("long_48000_stereo", "multi_sine", 48_000, 2, 3001, "degraded", True),
        ("long_384000_plateau", "repeated_segments", 384_000, 1, 3002, "noise", False),
        ("long_815999_mono", "multi_sine", 815_999, 1, 3003, "noise", False),
        ("long_816000_mono", "extreme_dynamic", 816_000, 1, 3004, "noise", False),
        ("long_816000_stereo_asym", "frame_drop_dup", 816_000, 2, 3005, "degraded", False),
        ("long_816000_plateau", "periodic_loop", 816_000, 1, 3006, "noise", False),
    )
    cases.extend(plateau_specs)

    for label, fam, n, ch, sd, asym, eager in cases:
        ref, est = _make_waveform_pair(
            family=fam,
            samples=n,
            channels=ch,
            seed=sd,
            amp=0.85,
            freq_hz=1001.04,
            shift=23,
            noise_level=0.12,
            asymmetric_right_mode=asym,
        )
        stats["cases"] += 1
        stats["by_family"][fam] = stats["by_family"].get(fam, 0) + 1
        _evaluate_pair(
            worker,
            tmp_dir,
            ref,
            est,
            case_label=label,
            family=fam,
            has_cuda=has_cuda,
            run_eager=eager,
            abs_tol=abs_tol,
            stats=stats,
        )

    stats["seconds"] = round(time.perf_counter() - t0, 3)
    return stats


# ---------------------------------------------------------------------------
# Stage 4: Hypothesis differential campaigns (2,000 short + 100 long)
# ---------------------------------------------------------------------------

ALL_FAMILIES = (
    "broadband_noise",
    "multi_sine",
    "impulse_burst",
    "silence_plateau",
    "periodic_loop",
    "repeated_segments",
    "frame_drop_dup",
    "near_identical",
    "extreme_dynamic",
)

ASYM_MODES = ("noise", "silent", "swap", "degraded")


def run_hypothesis_campaign(
    worker: PersistentPyohrliWorker,
    tmp_dir: Path,
    *,
    tier: str,
    num_examples: int,
    seed: int,
    has_cuda: bool,
    abs_tol: float,
    eager_max_samples: int,
    eager_stride: int,
) -> dict[str, Any]:
    import hypothesis
    from hypothesis import HealthCheck, Phase, Verbosity, given, settings, strategies as st

    stats = _new_stats()
    t0 = time.perf_counter()

    if tier == "short":
        length_st = st.one_of(
            st.sampled_from([1, 2, 3, 31, 32, 33, 563, 564, 565, 1127, 1128, 1129, 4095, 4096, 4097]),
            st.integers(min_value=1, max_value=4097),
            st.integers(min_value=480, max_value=48_000),
        )
    elif tier == "long":
        length_st = st.one_of(
            st.sampled_from([48_000, 96_000, 240_000, 383_999, 384_000, 384_001, 564_000, 815_999, 816_000]),
            st.integers(min_value=48_000, max_value=816_000),
        )
    else:
        raise ValueError(f"Unknown tier: {tier!r}")

    case_st = st.fixed_dictionaries(
        {
            "family": st.sampled_from(ALL_FAMILIES),
            "samples": length_st,
            "channels": st.sampled_from([1, 1, 2]),
            "seed": st.integers(min_value=0, max_value=2**31 - 1),
            "amp": st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
            "freq_hz": st.floats(min_value=30.0, max_value=16000.0, allow_nan=False, allow_infinity=False),
            "shift": st.integers(min_value=0, max_value=4096),
            "noise_level": st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
            "asym": st.sampled_from(ASYM_MODES),
        }
    )

    counter = {"n": 0}
    sample_bounds = {"min": 10**9, "max": 0}
    stereo_count = {"n": 0}

    @hypothesis.seed(seed)
    @settings(
        max_examples=num_examples,
        database=None,
        deadline=None,
        phases=[Phase.generate],
        verbosity=Verbosity.quiet,
        print_blob=False,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )
    @given(spec=case_st)
    def run_one(spec: dict[str, Any]) -> None:
        idx = counter["n"]
        counter["n"] += 1
        n = int(spec["samples"])
        ch = int(spec["channels"])
        fam = str(spec["family"])
        sample_bounds["min"] = min(sample_bounds["min"], n)
        sample_bounds["max"] = max(sample_bounds["max"], n)
        if ch == 2:
            stereo_count["n"] += 1

        ref, est = _make_waveform_pair(
            family=fam,
            samples=n,
            channels=ch,
            seed=int(spec["seed"]),
            amp=float(spec["amp"]),
            freq_hz=float(spec["freq_hz"]),
            shift=int(spec["shift"]),
            noise_level=float(spec["noise_level"]),
            asymmetric_right_mode=str(spec["asym"]),
        )
        stats["cases"] += 1
        stats["by_family"][fam] = stats["by_family"].get(fam, 0) + 1
        run_eager = (n <= eager_max_samples) or (eager_stride > 0 and (idx % eager_stride == 0) and n <= 48_000)
        _evaluate_pair(
            worker,
            tmp_dir,
            ref,
            est,
            case_label=f"{tier}_{idx}",
            family=fam,
            has_cuda=has_cuda,
            run_eager=run_eager,
            abs_tol=abs_tol,
            stats=stats,
        )
        if (idx + 1) % (250 if tier == "short" else 20) == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"PROGRESS tier={tier} done={idx + 1}/{num_examples} "
                f"elapsed={elapsed:.1f}s non_bit_exact={stats['non_bit_exact_count']} "
                f"above_thresh={len(stats['above_threshold_divergences'])} "
                f"tie_flips={sum(b['dtw_tie_flips'] for b in stats['by_backend'].values())}",
                flush=True,
            )

    run_one()
    stats["seconds"] = round(time.perf_counter() - t0, 3)
    stats["seed"] = seed
    stats["requested_examples"] = num_examples
    stats["min_samples"] = sample_bounds["min"]
    stats["max_samples"] = sample_bounds["max"]
    stats["stereo_cases"] = stereo_count["n"]
    return stats


def collect_environment(worker_bin: Path) -> dict[str, Any]:
    import hypothesis
    import numpy as np
    import torch
    from torchzimtohrli import _cuda_fused

    def first_line(cmd: list[str]) -> str:
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=15)
            return out.splitlines()[0].strip() if out.splitlines() else ""
        except Exception as exc:
            return f"unavailable ({exc})"

    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "gcc": first_line(["g++", "--version"]),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "hypothesis": hypothesis.__version__,
        "numpy": np.__version__,
        "google_zimtohrli_commit": GOOGLE_ZIMTOHRLI_COMMIT,
        "highway_commit": HIGHWAY_COMMIT,
        "cxxflags": PYOHRLI_CXXFLAGS,
        "expected_hwy_target": EXPECTED_HWY_TARGET,
        "worker_bin_sha256": hashlib.sha256(worker_bin.read_bytes()).hexdigest(),
    }
    if torch.cuda.is_available():
        dev = torch.device("cuda", 0)
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_capability"] = list(torch.cuda.get_device_capability(0))
        env["cuda_fused_available"] = _cuda_fused.available(dev)
    return env


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-bin", type=Path, required=True, help="Compiled pyohrli_worker binary")
    parser.add_argument("--scorer-commit", default="local", help="torchzimtohrli commit SHA")
    parser.add_argument(
        "--mode",
        choices=("all", "gates", "controls", "adversarial", "short", "long"),
        default="all",
    )
    parser.add_argument("--short-examples", type=int, default=2000)
    parser.add_argument("--long-examples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--abs-tol", type=float, default=DEFAULT_ABS_TOL)
    parser.add_argument(
        "--eager-max-samples",
        type=int,
        default=4097,
        help="Run CPU torch and CUDA torch eager backends on every case up to this length",
    )
    parser.add_argument(
        "--eager-stride",
        type=int,
        default=40,
        help="Also run eager backends every Nth case up to 48,000 samples",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if Path.cwd() == Path("/"):
        os.chdir(tempfile.gettempdir())
    args = parse_args(argv)

    import torch

    torch.set_num_threads(1)
    has_cuda = torch.cuda.is_available()
    env = collect_environment(args.worker_bin)
    env["scorer_commit"] = args.scorer_commit
    if has_cuda and not env.get("cuda_fused_available"):
        raise RuntimeError("CUDA is available but torchzimtohrli cuda_fused backend is unavailable")

    report: dict[str, Any] = {
        "harness_role": "discovery_tooling",
        "environment": env,
        "mode": args.mode,
        "triage_abs_threshold": args.abs_tol,
        "abs_tol": args.abs_tol,
        "total_channel_evals": 0,
        "non_bit_exact_count": 0,
        "non_bit_exact_witnesses": [],
    }
    t_total = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="pyohrli-fuzz-") as tmp:
        tmp_dir = Path(tmp)

        if args.mode in ("all", "gates"):
            print("STAGE gates: SSE2 handshake, VERIFY_DISTANCE, state-leakage, 816001 rejection...", flush=True)
            report["gates"] = run_worker_and_boundary_gates(
                args.worker_bin, tmp_dir, has_cuda=has_cuda
            )
            print("STAGE_DONE gates", json.dumps(report["gates"]["ready"]), flush=True)

        cmd = build_worker_command(args.worker_bin, rlimit_as_mb=DEFAULT_RLIMIT_AS_MB)
        with PersistentPyohrliWorker(cmd) as worker:
            if args.mode in ("all", "controls"):
                print(
                    "STAGE controls: differential (+1e-4 bias, off-by-one shift) "
                    "and candidate-vs-mutant CUDA --fmad=true...",
                    flush=True,
                )
                report["planted_controls"] = run_planted_controls(
                    worker, tmp_dir, has_cuda=has_cuda, abs_tol=args.abs_tol
                )
                print(
                    "STAGE_DONE controls",
                    json.dumps(report["planted_controls"]["summary"]),
                    flush=True,
                )

            if args.mode in ("all", "adversarial"):
                print("STAGE adversarial: hop boundaries, DTW plateaus, stereo asymmetry, 815999/816000...", flush=True)
                report["adversarial"] = run_adversarial_suite(
                    worker, tmp_dir, has_cuda=has_cuda, abs_tol=args.abs_tol
                )
                print(
                    "STAGE_DONE adversarial",
                    f"cases={report['adversarial']['cases']} "
                    f"non_bit_exact={report['adversarial']['non_bit_exact_count']} "
                    f"above_thresh={len(report['adversarial']['above_threshold_divergences'])}",
                    flush=True,
                )

            if args.mode in ("all", "short"):
                print(f"STAGE short: {args.short_examples} Hypothesis differential cases...", flush=True)
                report["short"] = run_hypothesis_campaign(
                    worker,
                    tmp_dir,
                    tier="short",
                    num_examples=args.short_examples,
                    seed=args.seed,
                    has_cuda=has_cuda,
                    abs_tol=args.abs_tol,
                    eager_max_samples=args.eager_max_samples,
                    eager_stride=args.eager_stride,
                )
                print(
                    "STAGE_DONE short",
                    f"cases={report['short']['cases']} "
                    f"seconds={report['short']['seconds']} "
                    f"non_bit_exact={report['short']['non_bit_exact_count']} "
                    f"above_thresh={len(report['short']['above_threshold_divergences'])}",
                    flush=True,
                )

            if args.mode in ("all", "long"):
                print(f"STAGE long: {args.long_examples} Hypothesis 1s-17s differential cases...", flush=True)
                report["long"] = run_hypothesis_campaign(
                    worker,
                    tmp_dir,
                    tier="long",
                    num_examples=args.long_examples,
                    seed=args.seed + 1,
                    has_cuda=has_cuda,
                    abs_tol=args.abs_tol,
                    eager_max_samples=0,
                    eager_stride=0,
                )
                print(
                    "STAGE_DONE long",
                    f"cases={report['long']['cases']} "
                    f"seconds={report['long']['seconds']} "
                    f"non_bit_exact={report['long']['non_bit_exact_count']} "
                    f"above_thresh={len(report['long']['above_threshold_divergences'])}",
                    flush=True,
                )

            report["worker_metrics"] = {
                "eval_count": worker.eval_count,
                "restart_count": worker.restart_count,
                "restart_reasons": worker.restart_reasons,
                "stderr_bytes_peak": worker.stderr_bytes_peak,
            }

    top_witnesses: list[dict[str, Any]] = []
    total_evals = 0
    total_non_bit_exact = 0
    for stage in ("adversarial", "short", "long"):
        stage_data = report.get(stage)
        if not isinstance(stage_data, dict):
            continue
        total_non_bit_exact += int(stage_data.get("non_bit_exact_count", 0))
        total_evals += sum(
            int(b.get("channel_evals", 0))
            for b in stage_data.get("by_backend", {}).values()
        )
        for w in stage_data.get("non_bit_exact_witnesses", []):
            if len(top_witnesses) < DEFAULT_MAX_NON_BIT_EXACT_WITNESSES:
                top_witnesses.append({"stage": stage, **w})
    report["total_channel_evals"] = total_evals
    report["non_bit_exact_count"] = total_non_bit_exact
    report["non_bit_exact_witnesses"] = top_witnesses

    report["total_wall_seconds"] = round(time.perf_counter() - t_total, 3)
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(serialized + "\n", encoding="utf-8")
    print("PYOHRLI_FUZZ_REPORT_BEGIN", flush=True)
    print(serialized, flush=True)
    print("PYOHRLI_FUZZ_REPORT_END", flush=True)

    above_threshold_divs = sum(
        len(report.get(k, {}).get("above_threshold_divergences", []))
        for k in ("adversarial", "short", "long")
    )
    return 1 if above_threshold_divs > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
