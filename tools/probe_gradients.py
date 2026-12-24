"""Development-only directional and descent probes on fixed mono waveforms."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import platform
import re
import struct
import subprocess

import torch
from torch import Tensor

from torchzimtohrli import _api, _cuda_fused, zimtohrli
from torchzimtohrli._alignment import alignment_trace
from torchzimtohrli._inputs import prepare_pair
from torchzimtohrli._nsim import STRUCTURE_FLOOR, nsim
from torchzimtohrli._perceptual import scale_fingerprint

EPS = torch.finfo(torch.float32).eps
STEPS = (2**-8, 2**-9, 2**-10, 2**-11)
CASES = {
    "gain-1137": ("gain", 1137),
    "shifted-5640": ("gain", 5640),
    "signs-1137": ("splitmix64", 1137),
    "signs-96": ("splitmix64", 96),
}


def clamp_boundary_zero() -> bool:
    """Probe torch.clamp(0, 1) subgradient at 1.0 and assert it matches the PyTorch version range."""
    match = re.match(r"^(\d+)\.(\d+)", torch.__version__)
    if match is None:
        raise AssertionError(f"cannot parse PyTorch version {torch.__version__!r}")
    version = (int(match.group(1)), int(match.group(2)))
    with torch.enable_grad():
        probe = torch.tensor(1.0, dtype=torch.float32, device="cpu", requires_grad=True)
        grad = torch.autograd.grad(probe.clamp(0, 1), probe)[0].item()
    expected = 0.0 if version >= (2, 14) else 1.0
    if grad != expected:
        raise AssertionError(
            f"torch {torch.__version__}: expected clamp(0, 1) boundary subgradient "
            f"{expected} at x=1.0, got {grad}"
        )
    return expected == 0.0


def waveform_pair(samples: int) -> tuple[Tensor, Tensor]:
    # Integer arithmetic fixes both signed waveforms before device transfer.
    t = torch.arange(samples)
    reference = ((t * 7) % 31 - 15).float() / 32
    estimate = ((t * 5) % 23 - 11).float() / 64
    estimate[samples // 3] = 0.5
    return reference, estimate


def seeded_signs(samples: int) -> list[float]:
    """Derivative-check SplitMix64, seed zero, one high bit per sample in time order."""
    mask = (1 << 64) - 1
    state = 0
    signs = []
    for _ in range(samples):
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        signs.append(1.0 if (z ^ (z >> 31)) >> 63 else -1.0)
    return signs


def shifted_pair() -> tuple[Tensor, Tensor]:
    """Ten full frames with a one-frame circular delay and a 16:1 peak ratio."""
    signs = torch.tensor(seeded_signs(5640), dtype=torch.float32)
    frames = torch.arange(5640) // 564
    reference = signs * (1 + (7 * frames + 3) % 8) / 16
    return reference, reference.roll(564) / 16


def _digest(x: Tensor) -> str:
    return hashlib.sha256(struct.pack(f"<{x.numel()}f", *x.tolist())).hexdigest()


def valid_path(path: list[list[int]], rows: int, columns: int) -> bool:
    """Check progress and the first-edge stop even when every sweep agrees."""
    if not path or path[0] != [0, 0] or min(rows, columns) < 1:
        return False
    for (i, j), (u, v) in zip(path, path[1:]):
        if i >= rows - 1 or j >= columns - 1 or (u - i, v - j) not in ((1, 1), (1, 0), (0, 1)):
            return False
    return path[-1][0] == rows - 1 or path[-1][1] == columns - 1


@contextmanager
def _capture_public_execution():
    """Observe backend dispatch and the exact NSIM operands during a public call."""
    captured: dict = {"fused_frontend": 0, "nsim_calls": []}
    real_frontend = _cuda_fused.frontend
    real_nsim = _api.nsim

    def observe_frontend(pcm: Tensor):
        captured["fused_frontend"] += 1
        return real_frontend(pcm)

    def observe_nsim(a: Tensor, b: Tensor, paths: Tensor, lengths: Tensor, *args, **kwargs):
        captured["nsim_calls"].append(
            {
                "scaled_a": a.detach().clone(),
                "scaled_b": b.detach().clone(),
                "paths": paths.detach().clone(),
                "lengths": lengths.detach().clone(),
            }
        )
        return real_nsim(a, b, paths, lengths, *args, **kwargs)

    _cuda_fused.frontend = observe_frontend
    _api.nsim = observe_nsim
    try:
        yield captured
    finally:
        _cuda_fused.frontend = real_frontend
        _api.nsim = real_nsim


def _diagnose_backend(reference: Tensor, estimate: Tensor, *, backend: str):
    """Run diagnostic replay on an explicit backend and report the backend that executed."""
    a, b = prepare_pair(
        reference, estimate, batched=True, sample_rate=48_000, reduction="none"
    )
    with _capture_public_execution() as diag_captured:
        _, trace = _api._score(a, b, diagnostics=True, backend=backend)
    assert trace is not None
    diag_backend = "cuda_fused" if diag_captured["fused_frontend"] else "torch"
    return trace, diag_backend


@torch.no_grad()
def observe(
    reference: Tensor,
    x: Tensor,
    score: Tensor | None = None,
    *,
    backend: str | None = None,
    live: dict | None = None,
) -> dict:
    """Replay the exact public result with inspectable decisions on one channel."""
    if score is None:
        with _capture_public_execution() as captured:
            score = (
                zimtohrli(x, reference)
                if backend is None
                else zimtohrli(x, reference, backend=backend)
            )
        if len(captured["nsim_calls"]) != 1:
            raise RuntimeError(
                f"expected one NSIM call during public scoring, got {len(captured['nsim_calls'])}"
            )
        live = {
            "backend": "cuda_fused" if captured["fused_frontend"] else "torch",
            **captured["nsim_calls"][0],
        }
    # Inputs may require gradients even when the scored call ran under no_grad.
    score_requires_grad = score.requires_grad
    score = score.detach()

    if backend is not None:
        if live is not None and live["backend"] != backend:
            raise RuntimeError(
                f"observed public backend {live['backend']!r} differs from requested {backend!r}"
            )
        requested_backend = backend
    elif live is not None:
        requested_backend = live["backend"]
    elif score_requires_grad:
        # Nothing observed the call. The eager replay must give the same bits on either backend.
        requested_backend = "torch"
    else:
        requested_backend = "auto"

    trace, diag_backend = _diagnose_backend(
        reference[None, None], x[None, None], backend=requested_backend
    )
    if live is not None and diag_backend != live["backend"]:
        raise RuntimeError(
            f"diagnostic replay backend {diag_backend!r} differs from observed {live['backend']!r}"
        )
    scale = scale_fingerprint(trace.reference, trace.estimate)
    # A consistently wrong in-range winner would survive every branch comparison.
    # Stable sorting retains the first frame-major index on ties.
    magnitudes = torch.stack((trace.reference[0], trace.estimate[0])).flatten(1).abs()
    peaks, indices = magnitudes.sort(descending=True, stable=True)
    if (
        not torch.equal(scale.indices[0], indices[:, 0])
        or not torch.equal(scale.maxima[0], peaks[:, 0])
        or not torch.equal(scale.margins[0], peaks[:, 0] - peaks[:, 1])
    ):
        raise RuntimeError("maximum index, value or margin differs from unscaled spectrogram")
    a, b = trace.scaled_reference, trace.scaled_estimate
    n = int(trace.lengths[0])
    path = trace.paths[0, :n]
    if live is not None:
        live_n = int(live["lengths"][0])
        if (
            live_n != n
            or not torch.equal(live["paths"][0, :live_n], path)
            or not torch.equal(live["scaled_a"], a)
            or not torch.equal(live["scaled_b"], b)
        ):
            raise RuntimeError("live NSIM alignment or scaled inputs differ from diagnostic replay")
    route = alignment_trace(a, b)
    stats = {}
    similarity = nsim(
        a, b, trace.paths, trace.lengths, trace=stats, validate_operands=True
    )
    coordinates = path.tolist()
    winners = scale.indices[0].tolist()
    if (
        len(coordinates) != n
        or not valid_path(coordinates, a.shape[1], b.shape[1])
        or not (0 <= winners[0] < a[0].numel() and 0 <= winners[1] < b[0].numel())
    ):
        raise RuntimeError("invalid alignment path or maximum index")
    if (
        int(route.lengths[0]) != n
        or not torch.equal(path, route.paths[0, :n])
        or not torch.equal(score, 1 - similarity[0])
        or not torch.isfinite(score)
    ):
        raise RuntimeError("public score or path differs from diagnostic replay")

    # Padded rows and the terminal node do not make branch decisions.
    base = stats["structure_base"][0, :n]
    variances = torch.stack([stats[k][0, :n] for k in ("var_a", "var_b")])
    raw = float(stats["pre_clamp"][0])
    maxima = scale.maxima[0]
    margins = {
        "maxima": scale.margins[0].tolist(),
        "scale": float((maxima[0] - maxima[1]).abs()),
        "walk": route.margins[0, : n - 1].tolist(),
        "structure": float((base - STRUCTURE_FLOOR).abs().amin()),
        "variance": float(variances.amin()),
        "clamp": min(abs(raw), abs(1 - raw)),
    }
    gaps = [v for vs in margins.values() for v in (vs if isinstance(vs, list) else [vs])]
    if not all(math.isfinite(v) and v >= 0 for v in gaps):
        raise RuntimeError("invalid or nonfinite decision margin")

    def relative(gap: Tensor, *operands: Tensor) -> list[float]:
        """Divide each gap by the larger of one and its operands' magnitudes."""
        size = torch.stack([v.double().abs() for v in operands]).amax(0).clamp_min(1)
        return (gap.double() / size).flatten().tolist()

    # Each maximum and each cheapest successor bounds its own runner-up.
    normalized = {
        "maxima": min(relative(scale.margins[0], maxima)),
        "scale": min(relative((maxima[0] - maxima[1]).abs(), maxima[0], maxima[1])),
        "structure": min(relative((base - STRUCTURE_FLOOR).abs(), base)),
        "variance": min(relative(variances, variances)),
        # Both clamp thresholds are at most one, so only the score can exceed one.
        "clamp": margins["clamp"] / max(1.0, abs(raw)),
    }
    if n > 1:  # A one-step path chooses no successor.
        lowest = route.successors[0, : n - 1].sort(-1).values[:, :2].unbind(-1)
        normalized["walk"] = min(relative(route.margins[0, : n - 1], *lowest))
    return {
        "distance": float(score),
        "backend": diag_backend,
        "live_nsim_verified": live is not None,
        "observation_origin": (
            "executed_public_call" if live is not None else "diagnostic_replay"
        ),
        "maxima": maxima.tolist(),
        "margins": margins,
        "normalized_margins": normalized,
        "strict": min(gaps) > 0 and bool((maxima > 0).all()),
        "branch": {
            "frames": [a.shape[1], b.shape[1]],
            "bands": a.shape[2],
            "winners": winners,
            "scale": int(scale.branch[0]),
            "path": coordinates,
            "structure_floor": (base < STRUCTURE_FLOOR).nonzero().tolist(),
            "zero_variances": (variances == 0).nonzero().tolist(),
            "clamp": -1 if raw < 0 else int(raw > 1),
        },
    }


def stable(a: dict, b: dict) -> bool:
    return a["strict"] and b["strict"] and a["branch"] == b["branch"]


def gradient_at(reference: Tensor, x: Tensor) -> tuple[dict, Tensor]:
    estimate = x.detach().requires_grad_()
    with _capture_public_execution() as captured:
        score = zimtohrli(estimate, reference)
    # Gradients launch the kernels once, on CUDA only and from 256 samples.
    if captured["fused_frontend"] > int(x.is_cuda and x.numel() >= _api._MIN_GRADIENT_SAMPLES):
        raise RuntimeError("gradient-bearing call unexpectedly executed cuda_fused frontend")
    if len(captured["nsim_calls"]) != 1:
        raise RuntimeError(
            f"expected one NSIM call during gradient pass, got {len(captured['nsim_calls'])}"
        )
    backend = "cuda_fused" if captured["fused_frontend"] else "torch"
    live = {"backend": backend, **captured["nsim_calls"][0]}
    (g,) = torch.autograd.grad(score, estimate)
    return observe(reference, estimate, score, backend=backend, live=live), g


def conditioning(g: Tensor) -> dict:
    finite = torch.isfinite(g)
    zeros = int((g == 0).sum())
    nonfinite = int((~finite).sum())
    return {
        "samples": g.numel(),
        "zeros": zeros, "nonfinite": nonfinite,
        "zero_fraction": zeros / g.numel(),
        "nonfinite_fraction": nonfinite / g.numel(),
        "first_nonfinite": None if finite.all() else int((~finite).nonzero()[0, 0]),
        "l2": float(g.double().norm()) if finite.all() else None,
        "linf": float(g.abs().amax()) if finite.all() else None,
    }


def exact_step(x: Tensor, step: float, direction: Tensor, moved: Tensor) -> bool:
    """Whether moved is exactly x + step * direction, with no float32 rounding."""
    x, moved = x.double(), moved.double()
    change = step * direction.double()
    # When one comparison rounds in float64, the other is exact.
    return bool(((moved - x == change) & (moved - change == x)).all())


def difference(h: float, minus: dict, plus: dict, projection: float, exact: bool) -> dict:
    slope = (plus["distance"] - minus["distance"]) / (2 * h)
    return {
        "h": h, "minus": minus, "plus": plus, "exact": exact,
        "slope": slope, "projection": projection,
        "budget": 2 * EPS / h + 0.005 * abs(slope),
    }


def difference_rows(reference: Tensor, x: Tensor, direction: Tensor, g: Tensor) -> list[dict]:
    """Project onto the chord actually representable in float32."""
    rows = []
    for h in STEPS:
        lo, hi = x - h * direction, x + h * direction
        # Score the neighbours eagerly, so on CUDA they do not share the gradient's kernels.
        minus = observe(reference, lo, backend="torch")
        plus = observe(reference, hi, backend="torch")
        projection = float(g.double().dot(hi.double() - lo.double())) / (2 * h)
        exact = exact_step(x, -h, direction, lo) and exact_step(x, h, direction, hi)
        rows.append(difference(h, minus, plus, projection, exact))
    return rows


def one_sided_check(original: dict, rows: list[dict]) -> dict:
    """Anchor both secants to the actual unperturbed public score."""
    if tuple(r["h"] for r in rows) != STEPS:
        raise ValueError("incomplete or reordered step sweep")
    center = original["distance"]
    gaps = [
        ((r["plus"]["distance"] - center) - (center - r["minus"]["distance"])) / r["h"]
        for r in rows
    ]
    # Cancel the O(h) term from smooth curvature without canceling a kink.
    return {
        "gaps": gaps,
        "extrapolated": 2 * gaps[-1] - gaps[-2],
        "budget": 2 * (2 * rows[-1]["budget"] + rows[-2]["budget"]),
    }


def assess_sweep(original: dict, rows: list[dict]) -> dict:
    """Retain each failed comparison without treating unstable slopes as derivatives."""
    check = one_sided_check(original, rows)
    reasons = []

    def result(status: str) -> dict:
        return {"directional_verdict": status, "directional_reasons": reasons, "one_sided": check}

    for row, gap in zip(rows, check["gaps"]):
        fields = [key for key in ("slope", "projection", "budget") if not math.isfinite(row[key])]
        if not math.isfinite(gap):
            fields.append("one_sided_gap")
        if fields:
            reasons.append({"gate": "nonfinite", "h": row["h"], "fields": fields})
    if reasons:
        return result("NONFINITE")

    if not original["strict"]:
        reasons.append({
            "gate": "branch", "h": 0.0, "side": "original",
            "strict": False, "branch_changed": False, "distance_delta": 0.0,
        })
    for row in rows:
        for side in ("minus", "plus"):
            sample = row[side]
            changed = sample["branch"] != original["branch"]
            if changed or not sample["strict"]:
                reasons.append({
                    "gate": "branch", "h": row["h"], "side": side,
                    "strict": sample["strict"], "branch_changed": changed,
                    "distance_delta": sample["distance"] - original["distance"],
                })
    if reasons:
        return result("BRANCH_UNSTABLE")

    coarse, fine = rows[-2:]
    delta = fine["slope"] - coarse["slope"]
    budget = coarse["budget"] + fine["budget"]
    if abs(delta) > budget:
        reasons.append({
            "gate": "convergence", "h": fine["h"], "coarse_h": coarse["h"],
            "residual": delta, "budget": budget,
        })
    if abs(check["extrapolated"]) > check["budget"]:
        reasons.append({
            "gate": "one_sided", "h": fine["h"],
            "residual": check["extrapolated"], "budget": check["budget"],
        })
    for row in (coarse, fine):
        floor = 4 * row["budget"]
        if abs(row["slope"]) <= floor:
            reasons.append({
                "gate": "resolution_floor", "h": row["h"], "slope": row["slope"], "floor": floor,
            })
    unresolved = bool(reasons)
    for row in (coarse, fine):
        error = row["projection"] - row["slope"]
        if abs(error) > row["budget"]:
            reasons.append({
                "gate": "projection", "h": row["h"], "residual": error, "budget": row["budget"],
            })
    status = "UNRESOLVED" if unresolved else "MISMATCH" if reasons else "AGREEMENT"
    # Rounded steps add a linear term to the gap that can cancel a real kink, so
    # neither agreement nor a mismatch means anything.
    rounded = [row["h"] for row in (coarse, fine) if not row["exact"]]
    if rounded:
        reasons.extend({"gate": "inexact_step", "h": h} for h in rounded)
        status = "INEXACT_DISPLACEMENT"
    return result(status)


def verdict(original: dict, rows: list[dict]) -> str:
    return assess_sweep(original, rows)["directional_verdict"]


def residual(a: dict, g: Tensor, b: dict, other: Tensor) -> dict | None:
    if not stable(a, b) or not torch.isfinite(other).all() or not torch.isfinite(g).all():
        return None
    delta = (g.cpu().double() - other.cpu().double()).abs()
    return {"l2": float(delta.norm()), "linf": float(delta.amax()), "first_worst": int(delta.argmax())}


def replay_settings(device: str) -> dict:
    """Observe the active settings without changing the process or its kernels."""
    settings = {
        "device": device,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "autocast_enabled": torch.is_autocast_enabled(device),
        "fp32_precision": getattr(torch.backends, "fp32_precision", None),
        "intraop_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
    }
    if device == "cuda":
        settings.update(
            cuda_matmul_fp32_precision=getattr(torch.backends.cuda.matmul, "fp32_precision", None),
            cudnn_fp32_precision=getattr(torch.backends.cudnn, "fp32_precision", None),
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_benchmark=torch.backends.cudnn.benchmark,
        )
    return settings


def replay_gradient(reference: Tensor, x: Tensor) -> tuple[dict, Tensor, dict]:
    device = x.device.type
    before = replay_settings(device)
    observation, gradient = gradient_at(reference, x)
    return observation, gradient, {"settings": before, "settings_after": replay_settings(device)}


def _cuda_driver_versions() -> list[str] | None:
    """Only record a single consistent numeric release across the reported GPUs."""
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None
    versions = [line.strip() for line in raw.splitlines()]
    if len(set(versions)) != 1 or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}", versions[0]):
        return None
    return versions


def run(device: str, case: str = "gain-1137") -> dict:
    name, samples = CASES[case]
    pair = shifted_pair() if case == "shifted-5640" else waveform_pair(samples)
    a, x = (v.to(device) for v in pair)
    direction = x / x.abs().amax() if name == "gain" else x.new_tensor(seeded_signs(samples))
    settings = replay_settings(device)
    original, g = gradient_at(a, x)
    stats = conditioning(g)
    report = {
        "protocol": "directional-f32-v4",
        "observation_origin": "executed_public_call",
        "case": case, "direction": name, "device": device,
        "direction_sha256": _digest(direction), "gradient_sha256": _digest(g),
        "torch": torch.__version__,
        "python": platform.python_version(), "dtype": str(x.dtype), "rate": 48000,
        "cpu_dispatch": torch.backends.cpu.get_cpu_capability(), "machine": platform.machine(),
        "reference_sha256": _digest(a), "estimate_sha256": _digest(x),
        "deterministic": settings["deterministic_algorithms"], "settings": settings,
        "original": original, "conditioning": stats,
    }
    if name == "splitmix64":
        report["seed"] = 0
    if device == "cuda":
        torch.cuda.synchronize()
        report["cuda"] = {
            "gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
            "runtime": torch.version.cuda, "driver_versions": _cuda_driver_versions(),
            "matmul_precision": torch.get_float32_matmul_precision(),
        }
    if not stats["linf"]:
        report["directional_verdict"] = "NONFINITE" if stats["nonfinite_fraction"] else "STATIONARY"
        return report

    rows = difference_rows(a, x, direction, g)
    report.update(steps=rows, **assess_sweep(original, rows))
    for key, sample in (("perturbed", x + STEPS[-1] * direction), ("quieter", x * (1 - STEPS[0]))):
        obs, other = gradient_at(a, sample)
        report[key] = {
            "observation": obs, "conditioning": conditioning(other),
            "residual": residual(original, g, obs, other),
        }
    if device == "cuda":
        cpu, cpu_gradient, cpu_settings = replay_gradient(a.cpu(), x.cpu())
        report["cpu"] = {
            **cpu_settings,
            "observation": cpu, "conditioning": conditioning(cpu_gradient),
            "residual": residual(original, g, cpu, cpu_gradient),
        }
    control, repeated, repeat_settings = replay_gradient(a, x)
    report["repeat"] = {
        **repeat_settings,
        "conditioning": conditioning(repeated),
        "residual": residual(original, g, control, repeated),
        "identical": torch.equal(g, repeated),
    }
    updated = (x - (g / g.abs().amax()) / 512).clamp(-1, 1)
    after = observe(a, updated, backend="torch")
    decrease = original["distance"] - after["distance"]
    report["descent"] = {
        "no_update": control, "updated": after, "decrease": decrease,
        "start_peak": float(x.abs().amax()), "end_peak": float(updated.abs().amax()),
        "step_peak": float((updated - x).abs().amax()), "updated_sha256": _digest(updated),
        "decreased": (
            stable(original, control) and stable(original, after)
            and struct.pack("<f", original["distance"]) == struct.pack("<f", control["distance"])
            and not torch.equal(updated, x) and decrease > 8 * EPS
        ),
    }
    return report


def outcome(report: dict) -> tuple[str, str]:
    paired = [report[k] for k in ("repeat", "perturbed", "quieter", "cpu") if k in report]
    if any(row["conditioning"]["nonfinite"] for row in paired):
        return "FAIL", "nonfinite gradient on a comparison waveform"
    result = report["directional_verdict"]
    if result not in ("AGREEMENT", "BRANCH_UNSTABLE", "UNRESOLVED", "INEXACT_DISPLACEMENT"):
        return "FAIL", result
    if result == "AGREEMENT" and not report["descent"]["decreased"]:
        return "FAIL", "bounded decrease or unchanged replay failed"
    repeat = report["repeat"]
    if not report["settings"] == repeat["settings"] == repeat["settings_after"]:
        return "BLOCKED", "same-device settings changed on replay"
    if "cpu" in report and report["cpu"]["settings"] != report["cpu"]["settings_after"]:
        return "BLOCKED", "CPU settings changed on cross-device replay"
    if not repeat["identical"]:
        return "BLOCKED", "same-device gradient changed on replay"
    if report["device"] == "cuda" and not report["cuda"]["driver_versions"]:
        return "BLOCKED", "CUDA driver version unavailable"
    if result != "AGREEMENT":
        return "BLOCKED", result
    if any(row["residual"] is None for row in paired):
        return "BLOCKED", "gradient comparison crossed a branch"
    return "PASS", f"development {report['direction']} probe only"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--case", choices=CASES, default="gain-1137")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        print(json.dumps({
            "device": "cuda", "case": args.case, "verdict": "BLOCKED", "reason": "CUDA unavailable"
        }, allow_nan=False))
        return 2
    report = run(args.device, args.case)
    report["verdict"], report["reason"] = outcome(report)
    print(json.dumps(report, allow_nan=False))
    return {"PASS": 0, "FAIL": 1, "BLOCKED": 2}[report["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
