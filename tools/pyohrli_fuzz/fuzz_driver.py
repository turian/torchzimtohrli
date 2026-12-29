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
from contextlib import nullcontext, suppress
from dataclasses import replace
from functools import partial
import hashlib
import importlib.metadata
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
from types import SimpleNamespace
from typing import Any, Callable, Sequence

HERE = Path(__file__).resolve().parent


def _load_sibling(module_name, filename):
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, HERE / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_protocol = _load_sibling("_pyohrli_fuzz_protocol", "protocol.py")
saved_cases = _load_sibling("saved_cases", "saved_cases.py")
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
write_private_text = _protocol.write_private_text

DEFAULT_PATH_CHECK_STRIDE = 10
DETERMINISTIC_BOUNDARY_LENGTHS = (
    1,
    2,
    3,
    31,
    32,
    33,
    563,
    564,
    565,
    1127,
    1128,
    1129,
    4095,
    4096,
    4097,
)


class _PlantedControlDetected(Exception):
    """Raised only when a planted control produces a verified structured witness."""

    def __init__(self, message: str, witness: dict[str, Any]) -> None:
        self.witness = witness
        super().__init__(message)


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


def exact_tie(reference, estimate) -> bool:
    """Return whether two lowest alignment costs tie anywhere on one scaled pair's path."""
    from torchzimtohrli import _alignment

    trace = _alignment.alignment_trace(reference, estimate)
    steps = int(trace.lengths[0]) - 1
    best, margin = trace.successors[0, :steps].amin(-1), trace.margins[0, :steps]
    return bool(((margin == 0) & (best < _alignment._BORDER)).any())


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
        tied = exact_tie(trace.scaled_reference, trace.scaled_estimate)
        return EvalSnapshot(public_val, path_len, path_sha, tied)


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
    baseline_torch: EvalSnapshot | None = None,
) -> tuple[DivergenceClassification, EvalSnapshot]:
    """Run path extraction and ±1 ULP probes whenever |torch - cpp| > abs_tol."""
    baseline_cpp = EvalSnapshot(
        distance=cpp_res.distance,
        path_len=cpp_res.path_len,
        path_sha256=cpp_res.path_sha256,
    )
    if baseline_torch is None:
        if torch_eval_fn is None:
            baseline_torch = _torch_eval_channel_with_path(
                ref_1d, est_1d, device=device, backend=backend
            )
        else:
            baseline_torch = torch_eval_fn(ref_1d, est_1d)

    # Fast check: if same path or non-finite, no need to run ±1 ULP probes. A replay
    # against saved results has no worker to probe, so different paths stay a failure.
    if isinstance(worker, saved_cases.SavedGoogle) or (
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
# Near ties: rounding in the spectrograms picks another alignment path
# ---------------------------------------------------------------------------

# We saw a near tie about once in 3,000 branch cases, so we do not excuse a second one in a campaign.
NEAR_TIES_ALLOWED = 1
# Spectrogram values run from 6 to about 64. In 77,000 cases ours differed from Google's by at most 7.8e-4.
SPECTROGRAM_TOL = 1e-3


def _spectrograms(ref_1d, est_1d, *, device: str = "cpu", backend: str = "torch"):
    """Return the scorer's own [steps, 128] spectrograms of two clips of equal length."""
    import torch
    from torchzimtohrli import _api

    with torch.no_grad():
        pair = (torch.from_numpy(x).to(device)[None, None] for x in (ref_1d, est_1d))
        _, stages = _api._score(*pair, diagnostics=True, backend=backend)
    return [side[0].cpu().numpy() for side in (stages.reference, stages.estimate)]


def native(worker, directory):
    """Return a call of Google's program that also compares spectrograms and can prove a near tie."""
    import numpy as np

    directory = Path(directory)

    def write(pair):
        files = directory / "native_ref.f32", directory / "native_est.f32"
        for file, values in zip(files, pair):
            _write_f32(file, values.ravel())
        return files

    def google(ref, est, spectrograms=_spectrograms):
        """Return Google's result, our spectrograms and their largest difference from Google's."""
        files = write((ref, est))
        given = worker.analyze_f32_files(*files, len(ref), len(est))
        ours = spectrograms(ref, est)
        theirs = [np.fromfile(f"{file}.spectrogram", dtype="<f4").reshape(-1, side.shape[1]) for file, side in zip(files, ours)]
        # np.max keeps a NaN from either side.
        apart = np.max([np.abs(a - b).max() if a.shape == b.shape else np.inf for a, b in zip(ours, theirs)])
        return SimpleNamespace(distance=given.distance, path_len=given.path_len, path_sha256=given.path_sha256,
                               spectrograms=ours, spectrogram_difference=float(apart))

    def near_tie(expected, value, length, path):
        """Return whether Google's alignment takes our path from our spectrograms, and its result.

        A mistake in our scaling, alignment or final score would prevent that. A mistake in our
        spectrograms would move them from Google's by more than rounding does.
        """
        given = worker.eval_spectra_files(*write(expected.spectrograms), *map(len, expected.spectrograms))
        same = (given.path_len, given.path_sha256) == (length, path) and abs(given.distance - value) <= DEFAULT_ABS_TOL
        return same and expected.spectrogram_difference <= SPECTROGRAM_TOL, given

    google.near_tie = near_tie
    google.compiler, google.worker = worker.ready_info.compiler_version, worker
    return google


class NearTies:
    """Excuse another path only with a proof, and only on the first few distinct inputs."""

    def __init__(self, worker, directory, allowed: int = NEAR_TIES_ALLOWED) -> None:
        self.worker, self.directory, self.allowed = worker, directory, allowed
        # Hypothesis may repeat an input under another recipe, so we compare the samples of its channels.
        self.excused: set[frozenset[str]] = set()

    def excuse(
        self, reference, estimate, channel: int, theirs, ours, spectrograms=_spectrograms
    ) -> tuple[bool, dict[str, Any]]:
        """Return whether a near tie explains our other path on one channel of an input, and what we measured.

        verifyzimtohrli judges the measurements again, so they hold every result as Google gave it.
        """
        pairs = frozenset(map(_pair_sha256, reference, estimate))
        known = any(pairs <= excused for excused in self.excused)
        if not (math.isfinite(theirs.distance) and math.isfinite(ours.distance)) or (
            not known and len(self.excused) >= self.allowed
        ):
            return False, {}
        ref, est = reference[channel], estimate[channel]
        google = native(self.worker, self.directory)
        again = google(ref, est, spectrograms)
        near, aligned = google.near_tie(again, ours.distance, ours.path_len, ours.path_sha256)
        measured = {name: saved_cases.result(float32_to_hex(given.distance), given.path_len, given.path_sha256)
                    for name, given in (("google_again", again), ("google_from_our_spectrograms", aligned))}
        measured["spectrogram_difference"] = again.spectrogram_difference
        # Google must also repeat the result that we are explaining.
        near = near and (again.distance, again.path_len, again.path_sha256) == (
            theirs.distance, theirs.path_len, theirs.path_sha256)
        if near:
            self.excused.add(pairs)
        return near, measured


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
        elif family == "tied_clicks":
            # Quiet clicks on frame boundaries tie alignment steps exactly. Later loud
            # clicks turn a wrong choice between tied steps into a wrong score.
            ref, est = np.zeros((2, samples))
            half = samples // FRAME_HOP // 2
            quiet = 2.0 ** -int(ch_rng.integers(12, 22)) * ch_rng.uniform(1.0, 2.0)
            if ch_rng.random() < 0.5:
                first = int(ch_rng.integers(3, half))
                ref[[first * FRAME_HOP, (first + 1) * FRAME_HOP]] = quiet
                est[(first - 1) * FRAME_HOP] = 2 * quiet
            else:
                for clip in (ref, est):
                    blocks = ch_rng.choice(np.arange(2, half + 1), int(ch_rng.integers(1, 4)), replace=False)
                    clip[blocks * FRAME_HOP] = quiet * ch_rng.choice([1.0, 2.0], len(blocks))
            ref[(half + 1) * FRAME_HOP + 31] = est[(half + 1) * FRAME_HOP + 31] = amp
            ref[(half + 2) * FRAME_HOP + 31 :: FRAME_HOP] = amp / 4
            if ch_rng.random() < 0.5:
                ref, est = est, ref
            ref, est = ref.astype(np.float32), est.astype(np.float32)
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
    elif asymmetric_right_mode == "copy":
        r1, e1 = r0.copy(), e0.copy()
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


WAVEFORM_GENERATOR = {
    "name": "waveform",
    "sha256": saved_cases.source_sha256(_make_waveform_pair, _perturb_array_1ulp),
}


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

def _patch_nvrtc_fmad_flags(flags: Sequence[bytes]) -> tuple[list[bytes], int]:
    """Replace b'--fmad=false' with b'--fmad=true' and return (patched_flags, replaced_count)."""
    patched: list[bytes] = []
    replaced = 0
    for flag in flags:
        if flag == b"--fmad=false":
            patched.append(b"--fmad=true")
            replaced += 1
        else:
            patched.append(flag)
    return patched, replaced


def _evaluate_fmad_control_step(
    *,
    clean_val: float,
    mutated_val: float,
    cpp_dist: float,
    samples: int,
    seed: int,
    amp: float,
    nvrtc_compile_calls: int,
    nvrtc_fmad_flags_replaced: int,
    require_flag_substitution: bool = True,
) -> dict[str, Any] | None:
    """Return a structured witness ONLY when FMAD contraction actually changed the score.

    Never credits a pre-existing Torch-vs-C++ gap when mutated_val == clean_val.
    """
    if require_flag_substitution:
        if nvrtc_compile_calls < 1 or nvrtc_fmad_flags_replaced < 1:
            raise RuntimeError(
                "Planted FMAD control did not observe NVRTC --fmad=false -> --fmad=true "
                f"substitution (compile_calls={nvrtc_compile_calls}, "
                f"replaced={nvrtc_fmad_flags_replaced})"
            )

    clean_finite = math.isfinite(clean_val)
    mutated_finite = math.isfinite(mutated_val)
    contraction_changed = (not clean_finite) or (not mutated_finite) or (mutated_val != clean_val)
    if not contraction_changed:
        return None

    clean_hex = float32_to_hex(clean_val)
    mutated_hex = float32_to_hex(mutated_val)
    return {
        "observation_origin": "executed_public_call",
        "samples": int(samples),
        "seed": int(seed),
        "amp": float(amp),
        "cpp_dist": _json_float(cpp_dist),
        "clean_cuda_fused_dist": _json_float(clean_val),
        "clean_cuda_fused_hex": clean_hex,
        "fmad_true_cuda_fused_dist": _json_float(mutated_val),
        "fmad_true_cuda_fused_hex": mutated_hex,
        "fmad_vs_clean_abs_diff": _json_float(abs(mutated_val - clean_val))
        if (clean_finite and mutated_finite)
        else None,
        "fmad_vs_cpp_abs_diff": _json_float(abs(mutated_val - cpp_dist))
        if (mutated_finite and math.isfinite(cpp_dist))
        else None,
        "clean_vs_cpp_abs_diff": _json_float(abs(clean_val - cpp_dist))
        if (clean_finite and math.isfinite(cpp_dist))
        else None,
        "nvrtc_compile_calls": int(nvrtc_compile_calls),
        "nvrtc_fmad_flags_replaced": int(nvrtc_fmad_flags_replaced),
    }


def _validate_fmad_witness(witness: dict[str, Any]) -> None:
    """Verify a planted FMAD control witness is non-empty, structured, and proved contraction."""
    required_keys = (
        "samples",
        "seed",
        "amp",
        "clean_cuda_fused_hex",
        "fmad_true_cuda_fused_hex",
        "nvrtc_compile_calls",
        "nvrtc_fmad_flags_replaced",
    )
    if not isinstance(witness, dict) or not all(k in witness for k in required_keys):
        raise AssertionError("Planted FMAD control produced an empty or malformed witness")
    if witness["clean_cuda_fused_hex"] == witness["fmad_true_cuda_fused_hex"]:
        raise AssertionError("Planted FMAD control witness has identical clean and mutated hashes")
    if int(witness["nvrtc_compile_calls"]) < 1 or int(witness["nvrtc_fmad_flags_replaced"]) < 1:
        raise AssertionError("Planted FMAD control witness lacks verified NVRTC flag substitution")


def _run_fmad_noop_meta_control(
    eval_pair_fn: Callable[[int, int, float], tuple[float, float, float, int, int]],
    cases: Sequence[tuple[int, int, float]] = ((1128, 7, 0.7), (4096, 19, 0.85)),
) -> dict[str, Any]:
    """Verify an unchanged (--fmad=false) kernel NEVER falsely passes the FMAD control."""
    checked = 0
    total_compile_calls = 0
    for samples, seed, amp in cases:
        clean_val, noop_val, cpp_dist, compile_calls, flags_replaced = eval_pair_fn(
            samples, seed, amp
        )
        if compile_calls < 1:
            raise AssertionError(
                "FMAD no-op meta-control did not recompile the unchanged kernel"
            )
        if flags_replaced != 0:
            raise AssertionError(
                f"FMAD no-op meta-control unexpectedly replaced {flags_replaced} flags"
            )
        witness = _evaluate_fmad_control_step(
            clean_val=clean_val,
            mutated_val=noop_val,
            cpp_dist=cpp_dist,
            samples=samples,
            seed=seed,
            amp=amp,
            nvrtc_compile_calls=compile_calls,
            nvrtc_fmad_flags_replaced=flags_replaced,
            require_flag_substitution=False,
        )
        if witness is not None:
            raise AssertionError(
                "FMAD no-op meta-control falsely triggered on an unchanged kernel"
            )
        checked += 1
        total_compile_calls += compile_calls
    return {
        "passed": True,
        "cases_checked": checked,
        "compile_calls_observed": total_compile_calls,
    }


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
                baseline_torch=snap,
            )
            witness = {
                "observation_origin": "diagnostic_replay",
                "samples": samples,
                "seed": seed,
                "amp": amp,
                "cpp_dist": cpp_res.distance,
                "biased_torch_dist": snap.distance,
                "abs_diff": cls.abs_diff,
                "classification": cls.classification,
            }
            bias_witness.clear()
            bias_witness.update(witness)
            raise _PlantedControlDetected(
                f"Planted +1e-4 bias detected: {cls.classification}", witness
            )

    try:
        check_planted_bias()
    except _PlantedControlDetected:
        if not bias_witness or bias_witness.get("classification") != "same_path_divergence":
            raise AssertionError(
                f"Expected same_path_divergence for planted bias, got {bias_witness.get('classification')!r}"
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
                baseline_torch=snap,
            )
            witness = {
                "observation_origin": "diagnostic_replay",
                "samples": samples,
                "seed": seed,
                "amp": amp,
                "cpp_dist": cpp_res.distance,
                "shifted_torch_dist": snap.distance,
                "abs_diff": cls.abs_diff,
                "classification": cls.classification,
            }
            shift_witness.clear()
            shift_witness.update(witness)
            raise _PlantedControlDetected(
                f"Planted off-by-one shift detected: {cls.classification}", witness
            )

    try:
        check_planted_shift()
    except _PlantedControlDetected:
        if not shift_witness or shift_witness.get("classification") not in (
            "same_path_divergence",
            "path_divergence",
            "unresolved_path_sensitive",
        ):
            raise AssertionError(
                "Expected genuine divergence for planted shift, "
                f"got {shift_witness.get('classification')!r}"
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

        def eval_noop_pair(samples: int, seed: int, amp: float) -> tuple[float, float, float, int, int]:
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
            cpp_res = _eval_cpp_channel(worker, tmp_dir, ref[0], est[0], tag="ctrl_fmad_noop")
            clean_val = _torch_eval_channel_public(ref[0], est[0], device="cuda", backend="cuda_fused")
            noop_stats = {"calls": 0, "replaced": 0}

            def compile_unchanged(nvrtc, program, flags):
                if b"--fmad=false" not in flags or b"--fmad=true" in flags:
                    raise RuntimeError(f"Expected unchanged --fmad=false NVRTC flags, got {flags!r}")
                noop_stats["calls"] += 1
                return orig_compile(nvrtc, program, flags)

            _cuda_fused._compile = compile_unchanged
            _cuda_fused._kernels.cache_clear()
            try:
                noop_val = _torch_eval_channel_public(
                    ref[0], est[0], device="cuda", backend="cuda_fused"
                )
            finally:
                _cuda_fused._compile = orig_compile
                _cuda_fused._kernels.cache_clear()
            return clean_val, noop_val, cpp_res.distance, noop_stats["calls"], noop_stats["replaced"]

        noop_meta = _run_fmad_noop_meta_control(eval_noop_pair)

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

            compile_stats = {"calls": 0, "replaced": 0}

            def compile_with_fmad_true(nvrtc, program, flags):
                patched, replaced = _patch_nvrtc_fmad_flags(flags)
                if replaced < 1 or b"--fmad=true" not in patched or b"--fmad=false" in patched:
                    raise RuntimeError(
                        f"Expected at least one --fmad=false NVRTC flag to replace, got {flags!r}"
                    )
                compile_stats["calls"] += 1
                compile_stats["replaced"] += replaced
                return orig_compile(nvrtc, program, patched)

            _cuda_fused._compile = compile_with_fmad_true
            _cuda_fused._kernels.cache_clear()
            try:
                fmad_val = _torch_eval_channel_public(ref[0], est[0], device="cuda", backend="cuda_fused")
            finally:
                _cuda_fused._compile = orig_compile
                _cuda_fused._kernels.cache_clear()

            witness = _evaluate_fmad_control_step(
                clean_val=clean_val,
                mutated_val=fmad_val,
                cpp_dist=cpp_res.distance,
                samples=samples,
                seed=seed,
                amp=amp,
                nvrtc_compile_calls=compile_stats["calls"],
                nvrtc_fmad_flags_replaced=compile_stats["replaced"],
                require_flag_substitution=True,
            )
            if witness is not None:
                fmad_witness.clear()
                fmad_witness.update(witness)
                raise _PlantedControlDetected("Planted --fmad=true drift detected", witness)

        try:
            check_planted_fmad()
        except _PlantedControlDetected:
            _validate_fmad_witness(fmad_witness)
            results["planted_cuda_fmad_true"] = {
                "control_kind": "candidate_vs_unmodified_candidate",
                "caught_and_shrunk": True,
                "noop_meta_control": noop_meta,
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
            "noop_meta_control_passed": bool(
                results.get("planted_cuda_fmad_true", {})
                .get("noop_meta_control", {})
                .get("passed", False)
            )
            if has_cuda
            else None,
        },
    }
    return results


# ---------------------------------------------------------------------------
# Pair evaluation helper across CPU torch, CUDA torch, CUDA cuda_fused vs C++
# ---------------------------------------------------------------------------

def _f32_round(value: float) -> float:
    return struct.unpack(">f", struct.pack(">f", float(value)))[0]


def _expected_public_backend(dev: str, samples: int, *, has_cuda_fused: bool) -> str:
    """Return the backend selected by torchzimtohrli's public backend='auto'."""
    if dev == "cuda" and samples >= 4096 and has_cuda_fused:
        return "cuda_fused"
    return "torch"


def _check_stereo_and_backend_parity(
    *,
    case_label: str,
    family: str,
    dev: str,
    bkn: str,
    samples: int,
    channels: int,
    got_vals: Sequence[float],
    public_none_vals: Sequence[float] | None,
    public_mean: float | None,
    public_rms: float | None,
    expected_public_backend: str,
    abs_tol: float,
    exp_mean: float | None = None,
    exp_rms: float | None = None,
) -> list[dict[str, Any]]:
    """Verify stereo reduction consistency separately from eager-vs-cuda_fused backend parity.

    Never mislabels forced eager ('torch') vs auto ('cuda_fused') drift as
    'stereo_reduction_mismatch'.
    """
    if public_none_vals is None:
        return []
    bkey = f"{dev}/{bkn}"
    findings: list[dict[str, Any]] = []

    if len(public_none_vals) != channels or len(got_vals) != channels:
        findings.append(
            {
                "observation_origin": "executed_public_call",
                "case": case_label,
                "family": family,
                "backend": bkey,
                "classification": "stereo_reduction_mismatch",
                "reason": "channel_count_mismatch",
                "samples": samples,
                "channels": channels,
                "d_none": [_json_float(x) for x in public_none_vals],
                "got_t": [_json_float(x) for x in got_vals],
            }
        )
        return findings

    # 1. Verify internal consistency of public_distance reductions (none vs mean vs rms).
    all_pub_finite = all(math.isfinite(x) for x in public_none_vals)
    if exp_mean is None:
        exp_mean = _f32_round(sum(public_none_vals) / len(public_none_vals)) if all_pub_finite else math.nan
    if exp_rms is None:
        exp_rms = (
            _f32_round(math.sqrt(sum(_f32_round(x * x) for x in public_none_vals) / len(public_none_vals)))
            if all_pub_finite
            else math.nan
        )
    mean_ok = (
        public_mean is not None
        and math.isfinite(public_mean)
        and math.isfinite(exp_mean)
        and float32_to_hex(public_mean) == float32_to_hex(exp_mean)
    )
    rms_ok = (
        public_rms is not None
        and math.isfinite(public_rms)
        and math.isfinite(exp_rms)
        and abs(public_rms - exp_rms) <= 1e-6
    )
    # Forced eager CUDA reuses the public calls of the dispatched backend, which reports them.
    if bkn == expected_public_backend and not (all_pub_finite and mean_ok and rms_ok):
        findings.append(
            {
                "observation_origin": "executed_public_call",
                "public_backend_origin": "predicted_dispatch",
                "case": case_label,
                "family": family,
                "backend": bkey,
                "public_backend": f"{dev}/{expected_public_backend}",
                "classification": "stereo_reduction_mismatch",
                "reason": "reduction_formula_mismatch",
                "samples": samples,
                "channels": channels,
                "d_none": [_json_float(x) for x in public_none_vals],
                "got_t": [_json_float(x) for x in got_vals],
                "d_mean": _json_float(public_mean),
                "exp_mean": _json_float(exp_mean),
                "d_rms": _json_float(public_rms),
                "exp_rms": _json_float(exp_rms),
            }
        )

    # 2. Compare channelwise zimtohrli (got_vals) against public_distance(reduction='none'):
    #    - Same backend -> exact bit equality (else stereo_reduction_mismatch).
    #    - Distinct backend (forced eager 'torch' vs auto 'cuda_fused') -> distinct
    #      eager_vs_fused_backend_mismatch check (NEVER stereo_reduction_mismatch!).
    if bkn == expected_public_backend:
        exact_match = all(
            float32_to_hex(g) == float32_to_hex(p)
            for g, p in zip(got_vals, public_none_vals, strict=True)
        )
        if not exact_match:
            findings.append(
                {
                    "observation_origin": "executed_public_call",
                    "public_backend_origin": "predicted_dispatch",
                    "case": case_label,
                    "family": family,
                    "backend": bkey,
                    "public_backend": f"{dev}/{expected_public_backend}",
                    "classification": "stereo_reduction_mismatch",
                    "reason": "public_none_vs_functional_mismatch",
                    "samples": samples,
                    "channels": channels,
                    "d_none": [_json_float(x) for x in public_none_vals],
                    "got_t": [_json_float(x) for x in got_vals],
                    "d_none_hex": [float32_to_hex(x) for x in public_none_vals],
                    "got_t_hex": [float32_to_hex(x) for x in got_vals],
                }
            )
    else:
        diffs = [
            abs(g - p) if (math.isfinite(g) and math.isfinite(p)) else math.inf
            for g, p in zip(got_vals, public_none_vals, strict=True)
        ]
        max_diff = max(diffs) if diffs else 0.0
        if not math.isfinite(max_diff) or max_diff > abs_tol:
            findings.append(
                {
                    "observation_origin": "executed_public_call",
                    "public_backend_origin": "predicted_dispatch",
                    "case": case_label,
                    "family": family,
                    "backend": bkey,
                    "public_backend": f"{dev}/{expected_public_backend}",
                    "compared_backends": [bkey, f"{dev}/{expected_public_backend}"],
                    "classification": "eager_vs_fused_backend_mismatch",
                    "samples": samples,
                    "channels": channels,
                    "eager_vals": [_json_float(x) for x in got_vals],
                    "fused_vals": [_json_float(x) for x in public_none_vals],
                    "eager_hex": [float32_to_hex(x) for x in got_vals],
                    "fused_hex": [float32_to_hex(x) for x in public_none_vals],
                    "max_abs_diff": _json_float(max_diff),
                }
            )

    return findings


def _verify_stereo_mono_replay_parity(
    *,
    case_label: str,
    family: str,
    backend: str,
    channel: int,
    channels: int,
    samples: int,
    stereo_val: float,
    mono_snap: EvalSnapshot,
) -> dict[str, Any] | None:
    """Verify batched stereo channel score matches standalone mono replay bit-for-bit."""
    if channels <= 1:
        return None
    stereo_hex = float32_to_hex(stereo_val)
    mono_hex = float32_to_hex(mono_snap.distance)
    if stereo_hex == mono_hex:
        return None
    both_finite = math.isfinite(stereo_val) and math.isfinite(mono_snap.distance)
    abs_diff = abs(stereo_val - mono_snap.distance) if both_finite else math.inf
    return {
        "observation_origin": "diagnostic_replay",
        "case": case_label,
        "family": family,
        "backend": backend,
        "channel": int(channel),
        "channels": int(channels),
        "samples": int(samples),
        "classification": "stereo_mono_replay_mismatch",
        "stereo_dist": _json_float(stereo_val),
        "stereo_f32_hex": stereo_hex,
        "mono_replay_dist": _json_float(mono_snap.distance),
        "mono_replay_f32_hex": mono_hex,
        "abs_diff": _json_float(abs_diff),
        "mono_replay_path_len": int(mono_snap.path_len),
        "mono_replay_path_sha256": mono_snap.path_sha256[:16],
    }


def _new_backend_stats() -> dict[str, Any]:
    return {
        "channel_evals": 0,
        "bit_exact_f32": 0,
        "non_bit_exact_f32": 0,
        "within_tol": 0,
        "paths_checked": 0,
        "paths_matched": 0,
        "within_tol_path_mismatches": 0,
        "paths_skipped": 0,
        "dtw_tie_flips": 0,
        "near_ties": 0,
        "same_path_divergences": 0,
        "path_divergences": 0,
        "unresolved_path_sensitive": 0,
        "stereo_reduction_mismatches": 0,
        "eager_vs_fused_backend_mismatches": 0,
        "stereo_mono_replay_mismatches": 0,
        "max_within_tol_abs_diff": 0.0,
        "max_tie_flip_abs_diff": 0.0,
        "max_above_threshold_abs_diff": 0.0,
    }


def _evaluate_channel_comparison(
    *,
    case_label: str,
    family: str,
    bkey: str,
    ch: int,
    channels: int,
    samples: int,
    val: float,
    cpp_r: CppEvalResult,
    abs_tol: float,
    verify_path: bool,
    verify_paths_enabled: bool,
    mono_path_eval_fn: Callable[[], EvalSnapshot],
    classify_fn: Callable[[EvalSnapshot], tuple[DivergenceClassification, EvalSnapshot]],
    input_hashes_fn: Callable[[], tuple[str, str, str]],
    bstat: dict[str, Any],
    stats: dict[str, Any],
    near_tie_fn: Callable[[EvalSnapshot], bool] = lambda snap: False,
) -> None:
    """Compare one channel's Torch result vs C++ with path coverage and stereo-mono checks."""
    bstat["channel_evals"] += 1
    val_hex = float32_to_hex(val)
    is_bit_exact = val_hex == cpp_r.dist_f32_hex
    if is_bit_exact:
        bstat["bit_exact_f32"] += 1
    else:
        bstat["non_bit_exact_f32"] += 1
        stats["non_bit_exact_count"] += 1

    abs_diff = (
        abs(val - cpp_r.distance)
        if math.isfinite(val) and math.isfinite(cpp_r.distance)
        else math.inf
    )

    need_path = (
        verify_path
        or (verify_paths_enabled and not is_bit_exact)
        or (abs_diff > abs_tol)
        or (
            not is_bit_exact
            and len(stats["non_bit_exact_witnesses"]) < DEFAULT_MAX_NON_BIT_EXACT_WITNESSES
        )
    )

    if not need_path:
        bstat["paths_skipped"] += 1
        stats["paths_skipped"] += 1
        bstat["within_tol"] += 1
        if abs_diff > bstat["max_within_tol_abs_diff"]:
            bstat["max_within_tol_abs_diff"] = abs_diff
        return

    torch_snap = mono_path_eval_fn()

    # Verify batched stereo score matches standalone mono replay BEFORE associating
    # torch_snap with any non-bit-exact, path, or divergence witness.
    replay_err = _verify_stereo_mono_replay_parity(
        case_label=case_label,
        family=family,
        backend=bkey,
        channel=ch,
        channels=channels,
        samples=samples,
        stereo_val=val,
        mono_snap=torch_snap,
    )
    if replay_err is not None:
        bstat["stereo_mono_replay_mismatches"] += 1
        stats["stereo_mono_replay_mismatches"] += 1
        # The replayed path is not comparable with Google's, so the channel was skipped.
        bstat["paths_skipped"] += 1
        stats["paths_skipped"] += 1
        if len(stats["above_threshold_divergences"]) < 50:
            stats["above_threshold_divergences"].append(replay_err)
        return

    same_path = (
        torch_snap.path_sha256 == cpp_r.path_sha256
        and torch_snap.path_len == cpp_r.path_len
    )
    bstat["paths_checked"] += 1
    stats["paths_checked"] += 1
    if same_path:
        bstat["paths_matched"] += 1
        stats["paths_matched"] += 1

    cached_hashes: tuple[str, str, str] | None = None

    def get_hashes() -> tuple[str, str, str]:
        nonlocal cached_hashes
        if cached_hashes is None:
            cached_hashes = input_hashes_fn()
        return cached_hashes

    if (
        not is_bit_exact
        and len(stats["non_bit_exact_witnesses"]) < DEFAULT_MAX_NON_BIT_EXACT_WITNESSES
    ):
        input_sha, ref_sha, est_sha = get_hashes()
        stats["non_bit_exact_witnesses"].append(
            {
                "observation_origin": "diagnostic_replay",
                **build_non_bit_exact_witness(
                    case_label=case_label,
                    family=family,
                    backend=bkey,
                    channel=ch,
                    samples=samples,
                    input_sha256=input_sha,
                    ref_sha256=ref_sha,
                    est_sha256=est_sha,
                    torch_f32_hex=val_hex,
                    cpp_f32_hex=cpp_r.dist_f32_hex,
                    torch_path_len=torch_snap.path_len,
                    torch_path_sha256=torch_snap.path_sha256,
                    cpp_path_len=cpp_r.path_len,
                    cpp_path_sha256=cpp_r.path_sha256,
                ),
            }
        )

    # The proof uses the score of the diagnostic call, so the public score must equal it.
    if not same_path and val_hex == float32_to_hex(torch_snap.distance) and near_tie_fn(torch_snap):
        bstat["near_ties"] += 1
        bstat["max_tie_flip_abs_diff"] = max(bstat["max_tie_flip_abs_diff"], abs_diff)
        return

    if abs_diff <= abs_tol:
        bstat["within_tol"] += 1
        if abs_diff > bstat["max_within_tol_abs_diff"]:
            bstat["max_within_tol_abs_diff"] = abs_diff
        if not same_path:
            bstat["within_tol_path_mismatches"] += 1
            stats["within_tol_path_mismatches"] += 1
            input_sha, ref_sha, est_sha = get_hashes()
            if len(stats["above_threshold_divergences"]) < 50:
                stats["above_threshold_divergences"].append(
                    {
                        "observation_origin": "diagnostic_replay",
                        "case": case_label,
                        "family": family,
                        "backend": bkey,
                        "channel": ch,
                        "channels": channels,
                        "samples": samples,
                        "input_sha256": input_sha,
                        "ref_sha256": ref_sha[:16],
                        "est_sha256": est_sha[:16],
                        "cpp_dist": _json_float(cpp_r.distance),
                        "cpp_hex": cpp_r.dist_f32_hex,
                        "torch_dist": _json_float(torch_snap.distance),
                        "torch_hex": float32_to_hex(torch_snap.distance),
                        "abs_diff": _json_float(abs_diff),
                        "is_bit_exact": is_bit_exact,
                        "classification": "within_tol_path_mismatch",
                        "same_path": False,
                        "cpp_path_len": cpp_r.path_len,
                        "cpp_path_sha256": cpp_r.path_sha256[:16],
                        "torch_path_len": torch_snap.path_len,
                        "torch_path_sha256": torch_snap.path_sha256[:16],
                    }
                )
        return

    # Exceeded discovery triage threshold: run ±1 ULP tie-flip classifier.
    cls, torch_snap = classify_fn(torch_snap)
    safe_probes = [
        {
            **p,
            "cpp_dist": _json_float(p["cpp_dist"]),
            "torch_dist": _json_float(p["torch_dist"]),
            "abs_diff": _json_float(p["abs_diff"]),
        }
        for p in cls.probes
    ]
    input_sha, ref_sha, est_sha = get_hashes()
    witness = {
        "observation_origin": "diagnostic_replay",
        "case": case_label,
        "family": family,
        "backend": bkey,
        "channel": ch,
        "channels": channels,
        "samples": samples,
        "input_sha256": input_sha,
        "ref_sha256": ref_sha[:16],
        "est_sha256": est_sha[:16],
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
        "torch_path_flipped_on_1ulp": cls.torch_path_flipped_on_1ulp,
        "cpp_1ulp_matched_torch_path": cls.cpp_1ulp_matched_torch_path,
        "torch_1ulp_matched_cpp_path": cls.torch_1ulp_matched_cpp_path,
        "any_nonfinite_probe": cls.any_nonfinite_probe,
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
    elif cls.classification == "unresolved_path_sensitive":
        bstat["unresolved_path_sensitive"] += 1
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


def _score_pair(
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
    verify_path: bool = True,
    verify_paths_enabled: bool = True,
    has_cuda_fused: bool | None = None,
    excuse_tie_flips: bool = True,
    near_ties: NearTies | None = None,
) -> tuple[list[dict[str, Any]], list[float]]:
    """Return a result row per backend and channel, and every score taken for this input."""
    import torch
    from torchzimtohrli._api import distance as public_distance
    from torchzimtohrli.functional import zimtohrli

    channels, samples = int(ref_ct.shape[0]), int(ref_ct.shape[1])
    cuda_fused_ready = has_cuda if has_cuda_fused is None else bool(has_cuda_fused)
    backends: list[tuple[str, str]] = []
    if has_cuda:
        backends.append(("cuda", "cuda_fused"))
        if run_eager:
            backends.append(("cuda", "torch"))
    if run_eager or not has_cuda:
        backends.append(("cpu", "torch"))

    cases = stats["cases_log"]
    scores: list[float] = []
    rows: list[dict[str, Any]] = []
    cpp_results: list[CppEvalResult] = []
    for ch in range(channels):
        cpp_results.append(
            _eval_cpp_channel(worker, tmp_dir, ref_ct[ch], est_ct[ch], tag=f"ch{ch}")
        )
        scores.append(cpp_results[-1].distance)

    for dev, bkn in backends:
        bkey = f"{dev}/{bkn}"
        bstat = stats["by_backend"].setdefault(bkey, _new_backend_stats())
        with torch.no_grad():
            ref_t = torch.from_numpy(ref_ct).to(device=dev, dtype=torch.float32)
            est_t = torch.from_numpy(est_ct).to(device=dev, dtype=torch.float32)
            if channels == 1:
                got_vec = [float(zimtohrli(est_t[0], ref_t[0], backend=bkn).item())]
            else:
                # Exercise both functional zimtohrli and public stereo distance reductions.
                got_t = zimtohrli(est_t, ref_t, backend=bkn)
                got_vec = [float(got_t[0].item()), float(got_t[1].item())]
                expected_pub_bkn = _expected_public_backend(
                    dev, samples, has_cuda_fused=cuda_fused_ready
                )
                if bkn == expected_pub_bkn or (
                    dev == "cuda" and bkn == "torch" and expected_pub_bkn == "cuda_fused"
                ):
                    d_none = public_distance(ref_t, est_t, reduction="none")
                    d_mean = public_distance(ref_t, est_t, reduction="mean")
                    d_rms = public_distance(ref_t, est_t, reduction="rms")
                    exp_mean = float(d_none.mean().item())
                    exp_rms = float((d_none.square().mean()).double().sqrt().float().item())
                    public_none = [float(x) for x in d_none.cpu().tolist()]
                    scores += [*public_none, float(d_mean.item()), float(d_rms.item()), exp_mean, exp_rms]
                    parity_findings = _check_stereo_and_backend_parity(
                        case_label=case_label,
                        family=family,
                        dev=dev,
                        bkn=bkn,
                        samples=samples,
                        channels=channels,
                        got_vals=got_vec,
                        public_none_vals=public_none,
                        public_mean=float(d_mean.item()),
                        public_rms=float(d_rms.item()),
                        expected_public_backend=expected_pub_bkn,
                        abs_tol=abs_tol,
                        exp_mean=exp_mean,
                        exp_rms=exp_rms,
                    )
                    for finding in parity_findings:
                        cls_name = finding["classification"]
                        if cls_name == "stereo_reduction_mismatch":
                            bstat["stereo_reduction_mismatches"] += 1
                            stats["stereo_reduction_mismatches"] += 1
                        elif cls_name == "eager_vs_fused_backend_mismatch":
                            bstat["eager_vs_fused_backend_mismatches"] += 1
                            stats["eager_vs_fused_backend_mismatches"] += 1
                        if len(stats["above_threshold_divergences"]) < 50:
                            stats["above_threshold_divergences"].append(finding)

        scores += got_vec
        for ch in range(channels):
            cpp_r = cpp_results[ch]
            val = got_vec[ch]

            row = {
                "backend": bkey,
                "channel": ch,
                "google": saved_cases.result(cpp_r.dist_f32_hex, cpp_r.path_len, cpp_r.path_sha256),
                "torch": saved_cases.result(float32_to_hex(val)),
            }
            rows.append(row)

            def _mono_eval(
                c: int = ch, d: str = dev, b: str = bkn, r: dict[str, Any] = row
            ) -> EvalSnapshot:
                snap = _torch_eval_channel_with_path(ref_ct[c], est_ct[c], device=d, backend=b)
                scores.append(snap.distance)
                r["torch"].update(path_length=snap.path_len, path_sha256=snap.path_sha256)
                if cases is not None:
                    cases.ties(snap.tied, bool(snap.tied and ref_ct[c].any() and est_ct[c].any()))
                return snap

            def _classify(
                snap: EvalSnapshot,
                c: int = ch,
                d: str = dev,
                b: str = bkn,
                cr: CppEvalResult = cpp_r,
            ) -> tuple[DivergenceClassification, EvalSnapshot]:
                result, snap = _classify_channel_divergence(
                    worker,
                    tmp_dir,
                    ref_ct[c],
                    est_ct[c],
                    cr,
                    device=d,
                    backend=b,
                    abs_tol=abs_tol,
                    baseline_torch=snap,
                )
                scores.extend(p[name] for p in result.probes for name in ("cpp_dist", "torch_dist"))
                if result.classification == "dtw_tie_flip" and not excuse_tie_flips:
                    result = replace(result, classification="path_divergence")
                return result, snap

            def _near_tie(
                snap: EvalSnapshot,
                c: int = ch,
                d: str = dev,
                b: str = bkn,
                cr: CppEvalResult = cpp_r,
            ) -> bool:
                if near_ties is None:
                    return False
                near, measured = near_ties.excuse(
                    ref_ct, est_ct, c, cr, snap, partial(_spectrograms, device=d, backend=b)
                )
                scores.extend(saved_cases.number(x["score"]) if isinstance(x, dict) else x for x in measured.values())
                return near

            def _hashes(c: int = ch) -> tuple[str, str, str]:
                return (
                    _pair_sha256(ref_ct[c], est_ct[c]),
                    _array_sha256(ref_ct[c]),
                    _array_sha256(est_ct[c]),
                )

            _evaluate_channel_comparison(
                case_label=case_label,
                family=family,
                bkey=bkey,
                ch=ch,
                channels=channels,
                samples=samples,
                val=val,
                cpp_r=cpp_r,
                abs_tol=abs_tol,
                verify_path=verify_path,
                verify_paths_enabled=verify_paths_enabled,
                mono_path_eval_fn=_mono_eval,
                classify_fn=_classify,
                input_hashes_fn=_hashes,
                bstat=bstat,
                stats=stats,
                near_tie_fn=_near_tie,
            )

    return rows, scores


def _evaluate_pair(
    worker: PersistentPyohrliWorker,
    tmp_dir: Path,
    ref_ct,
    est_ct,
    *,
    stats: dict[str, Any],
    recipe: dict[str, Any] | None = None,
    **options: Any,
) -> None:
    """Compare one input with Google and record it only if every comparison ended normally."""
    cases = stats["cases_log"]
    failures_before, excused_before = _count_stage_failures(stats), _count_tie_flips(stats)
    near_before = _count_near_ties(stats)
    with nullcontext() if cases is None else cases.scoring(worker, ref_ct, est_ct):
        rows, scores = _score_pair(worker, tmp_dir, ref_ct, est_ct, stats=stats, **options)
    if cases is not None:
        cases.add(
            WAVEFORM_GENERATOR,
            recipe,
            ref_ct,
            est_ct,
            rows,
            failed=_count_stage_failures(stats) > failures_before,
            scores=scores,
            excused=_count_tie_flips(stats) - excused_before,
            ranked=_count_near_ties(stats) == near_before,
        )


def _new_stats(cases=None) -> dict[str, Any]:
    return {
        "cases": 0,
        "non_bit_exact_count": 0,
        "non_bit_exact_witnesses": [],
        "paths_checked": 0,
        "paths_matched": 0,
        "within_tol_path_mismatches": 0,
        "paths_skipped": 0,
        "stereo_reduction_mismatches": 0,
        "eager_vs_fused_backend_mismatches": 0,
        "stereo_mono_replay_mismatches": 0,
        "by_family": {},
        "by_backend": {},
        "tie_flip_samples": [],
        "above_threshold_divergences": [],
        "cases_log": cases,
    }


def _start_cases(stage: str, worker: PersistentPyohrliWorker, scorer_commit: str):
    return saved_cases.Cases(
        stage, scorer_commit, GOOGLE_ZIMTOHRLI_COMMIT, HIGHWAY_COMMIT, worker.ready_info.compiler_version
    )


# ---------------------------------------------------------------------------
# Stage 3: Deterministic boundary, DTW-plateau, stereo, and 815,999/816,000 suite
# ---------------------------------------------------------------------------

def run_adversarial_suite(
    worker: PersistentPyohrliWorker,
    tmp_dir: Path,
    *,
    has_cuda: bool,
    abs_tol: float,
    scorer_commit: str = "local",
) -> dict[str, Any]:
    stats = _new_stats(_start_cases("adversarial", worker, scorer_commit))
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

    with stats["cases_log"]:
        for label, fam, n, ch, sd, asym, eager in cases:
            recipe = dict(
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
            ref, est = _make_waveform_pair(**recipe)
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
                verify_path=True,
                verify_paths_enabled=True,
                recipe=recipe,
            )

    stats["comparisons"] = stats.pop("cases_log").finish()
    stats["seconds"] = round(time.perf_counter() - t0, 3)
    return stats


# ---------------------------------------------------------------------------
# Tied alignment costs
# ---------------------------------------------------------------------------

# With AVX2 or AVX-512, published 0.9.0 to 0.9.5 score these wrongly, because equal costs
# differed by tensor position.
KNOWN_TIED_SEEDS = (5135, 10862, 11432, 14276, 14440, 18345)
# A rare fresh tie can follow a last-bit difference in the loudness frames, so we search on request.
DEFAULT_TIED_EXAMPLES = 0


def tied_recipe(seed: int) -> dict[str, Any]:
    """Return one short input whose alignment usually ties exactly, scored as two equal channels.

    Equal channels sit at different positions in the scorer's tensors. In published
    0.9.0 to 0.9.5 that position could decide a tie.
    """
    return dict(
        family="tied_clicks",
        samples=FRAME_HOP * (10 + seed % 8),
        channels=2,
        seed=seed,
        amp=1.0,
        freq_hz=0.0,
        shift=0,
        noise_level=0.0,
        asymmetric_right_mode="copy",
    )


def run_tied_suite(
    worker: PersistentPyohrliWorker,
    tmp_dir: Path,
    *,
    seed: int,
    num_examples: int,
    has_cuda: bool,
    abs_tol: float,
    scorer_commit: str = "local",
) -> dict[str, Any]:
    """Compare the known tied inputs and `num_examples` fresh ones."""
    import numpy as np

    stats = _new_stats(_start_cases("tied", worker, scorer_commit))
    t0 = time.perf_counter()
    fresh = np.random.default_rng([seed, FRAME_HOP]).integers(2**31, size=num_examples).tolist()
    with stats["cases_log"]:
        for number in (*KNOWN_TIED_SEEDS, *fresh):
            recipe = tied_recipe(number)
            stats["cases"] += 1
            _evaluate_pair(
                worker,
                tmp_dir,
                *_make_waveform_pair(**recipe),
                case_label=f"tied_{number}",
                family="tied_clicks",
                has_cuda=has_cuda,
                run_eager=True,
                abs_tol=abs_tol,
                stats=stats,
                recipe=recipe,
                excuse_tie_flips=number not in KNOWN_TIED_SEEDS,
            )
    stats["by_family"]["tied_clicks"] = stats["cases"]
    stats["comparisons"] = stats.pop("cases_log").finish()
    if not stats["comparisons"]["tied_with_sound_in_both"]:
        raise AssertionError("The tied inputs reached no exact tie")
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
    path_check_stride: int = DEFAULT_PATH_CHECK_STRIDE,
    scorer_commit: str = "local",
    excuse_near_tie: bool = False,
) -> dict[str, Any]:
    import hypothesis
    from hypothesis import HealthCheck, Phase, Verbosity, given, settings, strategies as st

    stats = _new_stats(_start_cases(tier, worker, scorer_commit))
    near_ties = NearTies(worker, tmp_dir) if excuse_near_tie else None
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

        recipe = dict(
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
        ref, est = _make_waveform_pair(**recipe)
        stats["cases"] += 1
        stats["by_family"][fam] = stats["by_family"].get(fam, 0) + 1
        run_eager = (n <= eager_max_samples) or (eager_stride > 0 and (idx % eager_stride == 0) and n <= 48_000)
        verify_path = (
            (path_check_stride > 0 and (idx % path_check_stride == 0))
            or (n in DETERMINISTIC_BOUNDARY_LENGTHS)
        )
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
            verify_path=verify_path,
            verify_paths_enabled=True,
            recipe=recipe,
            near_ties=near_ties,
        )
        if (idx + 1) % (250 if tier == "short" else 20) == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"PROGRESS tier={tier} done={idx + 1}/{num_examples} "
                f"elapsed={elapsed:.1f}s non_bit_exact={stats['non_bit_exact_count']} "
                f"paths_checked={stats['paths_checked']} "
                f"path_mismatches={stats['within_tol_path_mismatches']} "
                f"above_thresh={len(stats['above_threshold_divergences'])} "
                f"tie_flips={_count_tie_flips(stats)}",
                flush=True,
            )

    with stats["cases_log"]:
        run_one()
    stats["comparisons"] = stats.pop("cases_log").finish()
    stats["seconds"] = round(time.perf_counter() - t0, 3)
    stats["seed"] = seed
    stats["requested_examples"] = num_examples
    stats["min_samples"] = sample_bounds["min"]
    stats["max_samples"] = sample_bounds["max"]
    stats["stereo_cases"] = stereo_count["n"]
    return stats


def collect_environment(worker_bin: Path) -> dict[str, Any]:
    import numpy as np
    import torch
    from torchzimtohrli import _cuda_fused

    def first_line(cmd: list[str]) -> str:
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=15)
            return out.splitlines()[0].strip() if out.splitlines() else ""
        except Exception as exc:
            return f"unavailable ({exc})"

    # The tied suite needs no Hypothesis.
    has_hypothesis = importlib.util.find_spec("hypothesis") is not None
    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "gcc": first_line(["g++", "--version"]),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "hypothesis": importlib.metadata.version("hypothesis") if has_hypothesis else None,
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


def _count_near_ties(stage_data: dict[str, Any]) -> int:
    return sum(int(b.get("near_ties", 0)) for b in stage_data.get("by_backend", {}).values())


def _count_tie_flips(stage_data: dict[str, Any]) -> int:
    """Count every excused comparison, whichever rule excused it."""
    flips = sum(int(b.get("dtw_tie_flips", 0)) for b in stage_data.get("by_backend", {}).values())
    return flips + _count_near_ties(stage_data)


def _count_stage_failures(stage_data: dict[str, Any]) -> int:
    by_backend = stage_data.get("by_backend", {})
    uncapped = 0
    for bstat in by_backend.values():
        uncapped += int(bstat.get("same_path_divergences", 0))
        uncapped += int(bstat.get("path_divergences", 0))
        uncapped += int(bstat.get("unresolved_path_sensitive", 0))
        uncapped += int(bstat.get("within_tol_path_mismatches", 0))
        uncapped += int(bstat.get("stereo_reduction_mismatches", 0))
        uncapped += int(bstat.get("eager_vs_fused_backend_mismatches", 0))
        uncapped += int(bstat.get("stereo_mono_replay_mismatches", 0))
    return max(uncapped, len(stage_data.get("above_threshold_divergences", [])))


def build_public_summary(
    report: dict[str, Any],
    *,
    private_report_written: bool = False,
    private_report_sha256: str | None = None,
) -> dict[str, Any]:
    """Build a confidentiality-safe stdout summary omitting all per-case witness payloads."""
    summary: dict[str, Any] = {
        "harness_role": report.get("harness_role"),
        "observation_origin": report.get("observation_origin"),
        "witnesses_redacted": True,
        "private_report_written": bool(private_report_written),
        "private_report_sha256": private_report_sha256,
        "environment": report.get("environment"),
        "mode": report.get("mode"),
        "triage_abs_threshold": report.get("triage_abs_threshold"),
        "abs_tol": report.get("abs_tol"),
        "total_channel_evals": report.get("total_channel_evals", 0),
        "non_bit_exact_count": report.get("non_bit_exact_count", 0),
        "paths_checked": report.get("paths_checked", 0),
        "paths_matched": report.get("paths_matched", 0),
        "within_tol_path_mismatches": report.get("within_tol_path_mismatches", 0),
        "paths_skipped": report.get("paths_skipped", 0),
        "total_wall_seconds": report.get("total_wall_seconds"),
    }
    if "gates" in report and isinstance(report["gates"], dict):
        gates = report["gates"]
        summary["gates"] = {
            "ready": gates.get("ready"),
            "verify_distance_exact_matches": gates.get("verify_distance_exact_matches"),
            "order_permutation": gates.get("order_permutation"),
            "limit_816001_rejection": {
                dev: {"rejected": bool(info.get("rejected"))}
                for dev, info in (gates.get("limit_816001_rejection") or {}).items()
                if isinstance(info, dict)
            },
        }
    if "planted_controls" in report and isinstance(report["planted_controls"], dict):
        controls = report["planted_controls"]
        ctrl_summary: dict[str, Any] = {"summary": controls.get("summary")}
        for key, val in controls.items():
            if key == "summary" or not isinstance(val, dict):
                continue
            entry: dict[str, Any] = {
                "control_kind": val.get("control_kind"),
                "caught_and_shrunk": bool(val.get("caught_and_shrunk")),
                "witness_present": bool(val.get("witness")),
            }
            if "noop_meta_control" in val:
                entry["noop_meta_control"] = val["noop_meta_control"]
            ctrl_summary[key] = entry
        summary["planted_controls"] = ctrl_summary
    for stage in ("adversarial", "tied", "short", "long"):
        stage_data = report.get(stage)
        if not isinstance(stage_data, dict):
            continue
        stage_summary: dict[str, Any] = {
            "cases": stage_data.get("cases", 0),
            "non_bit_exact_count": stage_data.get("non_bit_exact_count", 0),
            "paths_checked": stage_data.get("paths_checked", 0),
            "paths_matched": stage_data.get("paths_matched", 0),
            "within_tol_path_mismatches": stage_data.get("within_tol_path_mismatches", 0),
            "paths_skipped": stage_data.get("paths_skipped", 0),
            "stereo_reduction_mismatches": stage_data.get("stereo_reduction_mismatches", 0),
            "eager_vs_fused_backend_mismatches": stage_data.get(
                "eager_vs_fused_backend_mismatches", 0
            ),
            "stereo_mono_replay_mismatches": stage_data.get("stereo_mono_replay_mismatches", 0),
            "above_threshold_divergence_count": _count_stage_failures(stage_data),
            "tie_flip_count": _count_tie_flips(stage_data),
            "comparisons": stage_data.get("comparisons"),
            "by_family": stage_data.get("by_family", {}),
            "by_backend": stage_data.get("by_backend", {}),
            "seconds": stage_data.get("seconds"),
        }
        for meta_key in ("requested_examples", "min_samples", "max_samples", "stereo_cases"):
            if meta_key in stage_data:
                stage_summary[meta_key] = stage_data[meta_key]
        summary[stage] = stage_summary
    if "worker_metrics" in report and isinstance(report["worker_metrics"], dict):
        wm = report["worker_metrics"]
        summary["worker_metrics"] = {
            "eval_count": wm.get("eval_count", 0),
            "restart_count": wm.get("restart_count", 0),
            "unexpected_restart_count": wm.get("unexpected_restart_count", 0),
            "stderr_bytes_peak": wm.get("stderr_bytes_peak", 0),
        }
    return summary


def _write_report_and_print_summary(
    report: dict[str, Any],
    *,
    output_json: Path | None,
    print_witnesses_unsafe: bool = False,
    stream=None,
) -> dict[str, Any]:
    """Write full witnesses only to a private 0o600 file and print summary-only stdout by default."""
    out_stream = sys.stdout if stream is None else stream
    full_serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    private_sha256: str | None = None
    if output_json is not None:
        write_private_text(output_json, full_serialized)
        private_sha256 = hashlib.sha256(full_serialized.encode("utf-8")).hexdigest()

    public_summary = build_public_summary(
        report,
        private_report_written=output_json is not None,
        private_report_sha256=private_sha256,
    )
    payload = report if print_witnesses_unsafe else public_summary
    out_stream.write("PYOHRLI_FUZZ_REPORT_BEGIN\n")
    out_stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    out_stream.write("PYOHRLI_FUZZ_REPORT_END\n")
    out_stream.flush()
    return public_summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-bin", type=Path, required=True, help="Compiled pyohrli_worker binary")
    parser.add_argument("--scorer-commit", default="local", help="torchzimtohrli commit SHA")
    parser.add_argument(
        "--staged-source-sha256",
        default=None,
        help="Optional staged-source SHA-256 digest from modal_fuzz.py provenance",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "gates", "controls", "adversarial", "tied", "short", "long"),
        default="all",
    )
    parser.add_argument("--short-examples", type=int, default=2000)
    parser.add_argument("--long-examples", type=int, default=100)
    parser.add_argument("--tied-examples", type=int, default=DEFAULT_TIED_EXAMPLES,
                        help="Fresh exactly tied cases, beside the known ones")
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
    parser.add_argument(
        "--path-check-stride",
        type=int,
        default=DEFAULT_PATH_CHECK_STRIDE,
        help="Verify DTW paths on every Nth bit-exact Hypothesis case (1=every case, 0=non-bit-exact & boundaries only)",
    )
    parser.add_argument(
        "--excuse-near-tie",
        action="store_true",
        help="Excuse one proven near tie in each of the short and long stages",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Write full detailed witness JSON to a private (0o600) file",
    )
    parser.add_argument(
        "--print-witnesses-unsafe",
        action="store_true",
        help="Opt-in local debug only: print full witness payloads to stdout instead of summary-only",
    )
    args = parser.parse_args(argv)
    if args.output_json is not None:
        # We empty the report before we start the worker.
        with suppress(OSError):
            if os.path.samefile(args.output_json, args.worker_bin):
                parser.error("--output-json is the --worker-bin file")
    return args


def main(argv: list[str] | None = None) -> int:
    if Path.cwd() == Path("/"):
        os.chdir(tempfile.gettempdir())
    args = parse_args(argv)
    if args.output_json is not None:
        # Empty an older report, so that a run that fails cannot leave it as its result.
        write_private_text(args.output_json, "")

    import torch

    torch.set_num_threads(1)
    has_cuda = torch.cuda.is_available()
    env = collect_environment(args.worker_bin)
    env["scorer_commit"] = args.scorer_commit
    if args.staged_source_sha256 is not None:
        env["staged_source_sha256"] = args.staged_source_sha256
    if has_cuda and not env.get("cuda_fused_available"):
        raise RuntimeError("CUDA is available but torchzimtohrli cuda_fused backend is unavailable")

    report: dict[str, Any] = {
        "harness_role": "discovery_tooling",
        "observation_origin": "executed_public_call",
        "environment": env,
        "mode": args.mode,
        "triage_abs_threshold": args.abs_tol,
        "abs_tol": args.abs_tol,
        "total_channel_evals": 0,
        "non_bit_exact_count": 0,
        "paths_checked": 0,
        "paths_matched": 0,
        "within_tol_path_mismatches": 0,
        "paths_skipped": 0,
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
                    worker, tmp_dir, has_cuda=has_cuda, abs_tol=args.abs_tol,
                    scorer_commit=args.scorer_commit,
                )
                print(
                    "STAGE_DONE adversarial",
                    f"cases={report['adversarial']['cases']} "
                    f"non_bit_exact={report['adversarial']['non_bit_exact_count']} "
                    f"paths_checked={report['adversarial']['paths_checked']} "
                    f"path_mismatches={report['adversarial']['within_tol_path_mismatches']} "
                    f"above_thresh={_count_stage_failures(report['adversarial'])}",
                    flush=True,
                )

            # The short mode compares the known tied inputs too.
            if args.mode in ("all", "tied", "short"):
                print("STAGE tied: exactly tied alignment costs...", flush=True)
                report["tied"] = run_tied_suite(
                    worker,
                    tmp_dir,
                    seed=args.seed,
                    num_examples=args.tied_examples,
                    has_cuda=has_cuda,
                    abs_tol=args.abs_tol,
                    scorer_commit=args.scorer_commit,
                )
                print(
                    "STAGE_DONE tied",
                    f"cases={report['tied']['cases']} above_thresh={_count_stage_failures(report['tied'])}",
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
                    path_check_stride=args.path_check_stride,
                    scorer_commit=args.scorer_commit,
                    excuse_near_tie=args.excuse_near_tie,
                )
                print(
                    "STAGE_DONE short",
                    f"cases={report['short']['cases']} "
                    f"seconds={report['short']['seconds']} "
                    f"non_bit_exact={report['short']['non_bit_exact_count']} "
                    f"paths_checked={report['short']['paths_checked']} "
                    f"path_mismatches={report['short']['within_tol_path_mismatches']} "
                    f"above_thresh={_count_stage_failures(report['short'])}",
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
                    path_check_stride=1 if args.path_check_stride > 0 else 0,
                    scorer_commit=args.scorer_commit,
                    excuse_near_tie=args.excuse_near_tie,
                )
                print(
                    "STAGE_DONE long",
                    f"cases={report['long']['cases']} "
                    f"seconds={report['long']['seconds']} "
                    f"non_bit_exact={report['long']['non_bit_exact_count']} "
                    f"paths_checked={report['long']['paths_checked']} "
                    f"path_mismatches={report['long']['within_tol_path_mismatches']} "
                    f"above_thresh={_count_stage_failures(report['long'])}",
                    flush=True,
                )

            report["worker_metrics"] = {
                "eval_count": worker.eval_count,
                "restart_count": worker.restart_count,
                "restart_reasons": list(worker.restart_reasons),
                "unexpected_restart_count": worker.unexpected_restart_count,
                "unexpected_restart_reasons": list(worker.unexpected_restart_reasons),
                "stderr_bytes_peak": worker.stderr_bytes_peak,
            }

    top_witnesses: list[dict[str, Any]] = []
    total_evals = 0
    total_non_bit_exact = 0
    total_paths_checked = 0
    total_paths_matched = 0
    total_within_tol_path_mismatches = 0
    total_paths_skipped = 0
    for stage in ("adversarial", "tied", "short", "long"):
        stage_data = report.get(stage)
        if not isinstance(stage_data, dict):
            continue
        total_non_bit_exact += int(stage_data.get("non_bit_exact_count", 0))
        total_paths_checked += int(stage_data.get("paths_checked", 0))
        total_paths_matched += int(stage_data.get("paths_matched", 0))
        total_within_tol_path_mismatches += int(stage_data.get("within_tol_path_mismatches", 0))
        total_paths_skipped += int(stage_data.get("paths_skipped", 0))
        total_evals += sum(
            int(b.get("channel_evals", 0))
            for b in stage_data.get("by_backend", {}).values()
        )
        for w in stage_data.get("non_bit_exact_witnesses", []):
            if len(top_witnesses) < DEFAULT_MAX_NON_BIT_EXACT_WITNESSES:
                top_witnesses.append({"stage": stage, **w})
    report["total_channel_evals"] = total_evals
    report["non_bit_exact_count"] = total_non_bit_exact
    report["paths_checked"] = total_paths_checked
    report["paths_matched"] = total_paths_matched
    report["within_tol_path_mismatches"] = total_within_tol_path_mismatches
    report["paths_skipped"] = total_paths_skipped
    report["non_bit_exact_witnesses"] = top_witnesses

    report["total_wall_seconds"] = round(time.perf_counter() - t_total, 3)
    _write_report_and_print_summary(
        report,
        output_json=args.output_json,
        print_witnesses_unsafe=args.print_witnesses_unsafe,
    )

    for tier, wanted in (("short", args.short_examples), ("long", args.long_examples)):
        if tier in report and report[tier]["cases"] < wanted:
            raise AssertionError(f"Ran {report[tier]['cases']} of {wanted} {tier} cases")
    if args.mode not in ("gates", "controls") and not total_evals:
        raise AssertionError("No comparison with Google ran")

    total_failures = sum(
        _count_stage_failures(report[k])
        for k in ("adversarial", "tied", "short", "long")
        if isinstance(report.get(k), dict)
    )
    unexpected_restarts = int(report.get("worker_metrics", {}).get("unexpected_restart_count", 0))
    withheld = sum(
        report[k]["comparisons"]["withheld"]
        for k in ("adversarial", "tied", "short", "long")
        if isinstance(report.get(k), dict)
    )
    if withheld:
        print(f"Withheld inputs: {withheld}. Investigate privately.", file=sys.stderr)
    return 1 if (total_failures > 0 or unexpected_restarts > 0 or withheld > 0) else 0


if __name__ == "__main__":
    with saved_cases.stopped_cleanly():
        raise SystemExit(main())
