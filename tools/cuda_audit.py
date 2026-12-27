# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Compact Modal L4 CUDA qualification: sanitizer controls, sanitizer passes, and differential parity.

This is self-qualification, not an independent observer: the script holds its own
tolerances and verdicts inside this repository. Paired verification lives in
verifyzimtohrli. It runs outside the installed torchzimtohrli package. Without ``--run``, host mode
only stages the requested commit archive and prints the plan without allocating
a GPU. Inside a CUDA environment, ``--worker`` executes the full qualification
suite directly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import sysconfig
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

if __package__:
    from . import modal_cuda
else:
    # The documented worker runs with -I, which drops the script's directory.
    sys.path.append(str(Path(__file__).resolve().parent))
    import modal_cuda

IMAGE, stage = modal_cuda.IMAGE, modal_cuda.stage
# modal_cuda.PACKAGES plus setuptools for the Pyohrli build. The dependency
# inventory needs a literal list in each launcher.
PACKAGES = (
    "torchmetrics==1.9.0",
    "pytest==9.2.0",
    "packaging==26.4",
    "numpy==2.5.5",
    "scipy==1.18.1",
    "uv-build==0.13.13",
    "setuptools==84.2.1",
)
GOOGLE_ZIMTOHRLI_COMMIT = "bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94"
GOOGLE_ZIMTOHRLI_URL = (
    f"https://codeload.github.com/google/zimtohrli/tar.gz/{GOOGLE_ZIMTOHRLI_COMMIT}"
)
GOOGLE_ZIMTOHRLI_SHA256 = "1b0c4aa97f306eab1d8773e1e9aaa201a713e4436aa0dee70e0b9a9e7b8a5e91"
HIGHWAY_COMMIT = "7fff3c667fb62475cdfb2b6c441452c8223c1a67"
HIGHWAY_URL = f"https://codeload.github.com/google/highway/tar.gz/{HIGHWAY_COMMIT}"
HIGHWAY_SHA256 = "609c611e6445bb7bf80a6c426a771ecb34b91fbc9cc207b21f81df31af93cc56"
PYOHRLI_CXXFLAGS = "-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC"
PYOHRLI_DIR = "/opt/pyohrli"
# NVIDIA's repository key package and Compute Sanitizer, checked by digest so
# an image rebuild cannot change either silently.
_CUDA_REPO = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64"
CUDA_KEYRING_SHA256 = "d2a6b11c096396d868758b86dab1823b25e14d70333f1dfa74da5ddaf6a06dba"
SANITIZER_VERSION = "13.0.85-1"
SANITIZER_SHA256 = "5913520009ecc86be1c62b5793b032f81fdffdfcd4493da6212e14c3dc1f35a4"
_SANITIZER_DEB = f"cuda-sanitizer-13-0_{SANITIZER_VERSION}_amd64.deb"
_SANITIZER_CMD = (
    "set -eu; "
    "apt-get update && apt-get install -y --no-install-recommends "
    "g++ python3-dev curl ca-certificates && "
    f"curl -fsSL --proto =https -o /tmp/cuda-keyring.deb {_CUDA_REPO}/cuda-keyring_1.1-1_all.deb && "
    f"echo '{CUDA_KEYRING_SHA256}  /tmp/cuda-keyring.deb' | sha256sum -c - && "
    "dpkg -i /tmp/cuda-keyring.deb && rm -f /tmp/cuda-keyring.deb && "
    "apt-get update && cd /tmp && "
    f"apt-get download cuda-sanitizer-13-0={SANITIZER_VERSION} && "
    f"echo '{SANITIZER_SHA256}  {_SANITIZER_DEB}' | sha256sum -c - && "
    f"apt-get install -y --no-install-recommends ./{_SANITIZER_DEB} && rm -f {_SANITIZER_DEB} && "
    "ln -sf /usr/local/cuda-13.0/bin/compute-sanitizer /usr/local/bin/compute-sanitizer && "
    "rm -rf /var/lib/apt/lists/*"
)
# Spend bounds for one Modal allocation.
GPUS = ("L4",)
MAX_TIMEOUT = 900

_BUILD_PYOHRLI_CMD = (
    "set -eu; "
    "mkdir -p /tmp/pyohrli_build/src/third_party/highway; "
    f"curl -fsSL --proto =https -o /tmp/pyohrli_build/zimt.tgz {shlex.quote(GOOGLE_ZIMTOHRLI_URL)}; "
    f"echo '{GOOGLE_ZIMTOHRLI_SHA256}  /tmp/pyohrli_build/zimt.tgz' | sha256sum -c -; "
    f"curl -fsSL --proto =https -o /tmp/pyohrli_build/hwy.tgz {shlex.quote(HIGHWAY_URL)}; "
    f"echo '{HIGHWAY_SHA256}  /tmp/pyohrli_build/hwy.tgz' | sha256sum -c -; "
    "tar -xzf /tmp/pyohrli_build/zimt.tgz -C /tmp/pyohrli_build/src --strip-components=1; "
    "tar -xzf /tmp/pyohrli_build/hwy.tgz -C /tmp/pyohrli_build/src/third_party/highway --strip-components=1; "
    f"cd /tmp/pyohrli_build/src && CC=gcc CXX=g++ CXXFLAGS={shlex.quote(PYOHRLI_CXXFLAGS)} "
    f"python setup.py build --build-lib {PYOHRLI_DIR}; "
    "rm -rf /tmp/pyohrli_build"
)

# Tiny isolated CUDA kernels for the 3 planted compute-sanitizer positive controls
# (plus an explicit scope probe for uninitialized __shared__ memory under initcheck).
_PLANTED_OOB_SOURCE = r"""
extern "C" __global__ void planted_oob_read(const float* src, float* dst, int oob_idx) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        dst[0] = src[oob_idx];
    }
}
"""

_PLANTED_UNINIT_GLOBAL_SOURCE = r"""
extern "C" __global__ void planted_uninit_global(const float* uninit_src, float* dst, int idx) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        dst[0] = uninit_src[idx];
    }
}
"""

_PLANTED_UNINIT_SHARED_SOURCE = r"""
extern "C" __global__ void planted_uninit_shared(float* dst, int idx, int write_flag) {
    __shared__ float smem[32];
    if (write_flag != 0 && threadIdx.x == 1) {
        smem[0] = 1.0f;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        dst[0] = smem[idx];
    }
}
"""

_PLANTED_RACE_SOURCE = r"""
extern "C" __global__ void planted_missing_barrier(float* dst, int offset) {
    __shared__ float smem[64];
    int t = threadIdx.x;
    if (t < 32) {
        smem[t] = (float)(t + offset);
    }
    if (t >= 32 && t < 64) {
        dst[t - 32] = smem[t - 32];
    }
}
"""

_PLANTED_SYNC_SOURCE = r"""
extern "C" __global__ void planted_invalid_syncwarp(float* dst) {
    __shared__ volatile float smem[64];
    int t = threadIdx.x;
    smem[t] = (float)t;
    if (t <= 16) {
        __syncwarp(0x0000ffffu);
        dst[t] = smem[t ^ 1];
    }
}
"""

_PLANTED_DIVERGENT_SYNCTHREADS_SOURCE = r"""
extern "C" __global__ void planted_divergent_syncthreads(float* dst) {
    __shared__ volatile float smem[64];
    int t = threadIdx.x;
    smem[t] = (float)t;
    if (t < 16) {
        __syncthreads();
        dst[t] = smem[t ^ 1];
    }
}
"""


def modal_image(archive: Path, system_setup: str):
    """Return the pinned image with the Google build and the staged commit."""
    import modal

    return (
        modal.Image.from_registry(IMAGE)
        .env({"PIP_BREAK_SYSTEM_PACKAGES": "1", "DEBIAN_FRONTEND": "noninteractive"})
        .run_commands(system_setup)
        .pip_install(*PACKAGES)
        .run_commands(_BUILD_PYOHRLI_CMD)
        .add_local_file(archive, remote_path="/inputs/source.tar.gz")
    )


def modal_exec(image, app_name: str, gpu: str, timeout: int, banner, command: list[str]) -> int:
    """Install the staged commit in one bounded sandbox, run ``command`` there and terminate it."""
    import modal

    script = (
        "set -eu; exec 2>&1; "
        "mkdir -p /tmp/repo; cd /tmp/repo; tar xzf /inputs/source.tar.gz; "
        "python -m pip install -q --no-deps --no-build-isolation --no-index -e .; "
        f"exec {shlex.join(command)}"
    )
    return modal_cuda.run_in_sandbox(modal, app_name, image, gpu=gpu, cpus=4, seconds=timeout,
                                     banner=banner, command=("sh", "-c", script))


def modal_run(args: argparse.Namespace, archive: Path) -> int:
    import modal

    image = modal_image(archive, _SANITIZER_CMD)
    command = ["python", "-u", "tools/cuda_audit.py", "--worker", "--pyohrli-dir", PYOHRLI_DIR]
    if args.skip_cpp:
        command.append("--skip-cpp")
    return modal_exec(
        image, "torchzimtohrli-cuda-audit", args.gpu, args.timeout,
        lambda ids: f"CUDA_AUDIT_MODAL {ids} modal={modal.__version__} gpu={args.gpu} "
                    f"image={IMAGE} commit={args.commit}",
        command,
    )


def _nvrtc_compile_module(source: str, filename: bytes, names: list[str], extra_flags: list[bytes]):
    import torch
    from cuda.bindings import nvrtc
    from torch.cuda._utils import _cuda_load_module
    from torchzimtohrli import _cuda_fused

    device = torch.device("cuda", torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(device)
    use_cubin = _cuda_fused._supports_cubin(nvrtc)
    arch = f"sm_{major}{minor}" if use_cubin else f"compute_{major}{minor}"
    program = _cuda_fused._checked(nvrtc.nvrtcCreateProgram(source.encode(), filename, 0, [], []))
    try:
        flags = [f"--gpu-architecture={arch}".encode(), *extra_flags]
        _cuda_fused._compile(nvrtc, program, flags)
        if use_cubin:
            size = _cuda_fused._checked(nvrtc.nvrtcGetCUBINSize(program))
            binary = bytearray(size)
            _cuda_fused._checked(nvrtc.nvrtcGetCUBIN(program, binary))
        else:
            size = _cuda_fused._checked(nvrtc.nvrtcGetPTXSize(program))
            binary = bytearray(size)
            _cuda_fused._checked(nvrtc.nvrtcGetPTX(program, binary))
    finally:
        _cuda_fused._checked(nvrtc.nvrtcDestroyProgram(program))
    torch.cuda.Event().record(torch.cuda.current_stream(device))
    return _cuda_load_module(bytes(binary), names)


def _run_sanitizer_control_child(tool: str) -> int:
    import torch

    assert torch.cuda.is_available(), "CUDA required for sanitizer control"
    if tool == "memcheck":
        mod = _nvrtc_compile_module(
            _PLANTED_OOB_SOURCE,
            b"planted_oob.cu",
            ["planted_oob_read"],
            [b"--fmad=false", b"-lineinfo"],
        )
        src = torch.ones(16, dtype=torch.float32, device="cuda")
        dst = torch.zeros(1, dtype=torch.float32, device="cuda")
        mod["planted_oob_read"](grid=(1, 1, 1), block=(1, 1, 1), args=[src, dst, 16])
        torch.cuda.synchronize()
        return 0
    if tool == "initcheck":
        mod = _nvrtc_compile_module(
            _PLANTED_UNINIT_GLOBAL_SOURCE,
            b"planted_uninit_global.cu",
            ["planted_uninit_global"],
            [b"--fmad=false", b"-lineinfo"],
        )
        # PYTORCH_NO_CUDA_MEMORY_CACHING=1 ensures torch.empty calls cudaMalloc directly.
        uninit_src = torch.empty(16, dtype=torch.float32, device="cuda")
        dst = torch.zeros(1, dtype=torch.float32, device="cuda")
        mod["planted_uninit_global"](grid=(1, 1, 1), block=(1, 1, 1), args=[uninit_src, dst, 7])
        torch.cuda.synchronize()
        return 0
    if tool == "initcheck_shared_probe":
        mod = _nvrtc_compile_module(
            _PLANTED_UNINIT_SHARED_SOURCE,
            b"planted_uninit_shared.cu",
            ["planted_uninit_shared"],
            [b"--fmad=false", b"-lineinfo"],
        )
        dst = torch.zeros(1, dtype=torch.float32, device="cuda")
        mod["planted_uninit_shared"](grid=(1, 1, 1), block=(32, 1, 1), args=[dst, 7, 0])
        torch.cuda.synchronize()
        return 0
    if tool == "racecheck":
        mod = _nvrtc_compile_module(
            _PLANTED_RACE_SOURCE,
            b"planted_race.cu",
            ["planted_missing_barrier"],
            [b"--fmad=false", b"-lineinfo"],
        )
        dst = torch.zeros(32, dtype=torch.float32, device="cuda")
        mod["planted_missing_barrier"](grid=(1, 1, 1), block=(64, 1, 1), args=[dst, 3])
        torch.cuda.synchronize()
        return 0
    if tool == "synccheck":
        # -G preserves un-inlined __cuda_sm70_warpsync and full source line info so
        # compute-sanitizer --tool synccheck catches the invalid active-lane mask.
        mod = _nvrtc_compile_module(
            _PLANTED_SYNC_SOURCE,
            b"planted_synccheck.cu",
            ["planted_invalid_syncwarp"],
            [b"--fmad=false", b"-G"],
        )
        dst = torch.zeros(64, dtype=torch.float32, device="cuda")
        mod["planted_invalid_syncwarp"](grid=(1, 1, 1), block=(64, 1, 1), args=[dst])
        torch.cuda.synchronize()
        return 0
    if tool == "synccheck_divergent_probe":
        mod = _nvrtc_compile_module(
            _PLANTED_DIVERGENT_SYNCTHREADS_SOURCE,
            b"planted_divergent_syncthreads.cu",
            ["planted_divergent_syncthreads"],
            [b"--fmad=false", b"-lineinfo"],
        )
        dst = torch.zeros(64, dtype=torch.float32, device="cuda")
        mod["planted_divergent_syncthreads"](grid=(1, 1, 1), block=(64, 1, 1), args=[dst])
        torch.cuda.synchronize()
        return 0
    raise ValueError(f"unknown sanitizer control: {tool}")


def _run_sanitizer_workload_child(tool: str) -> int:
    import torch
    from torchzimtohrli import _alignment, _cuda_fused
    from torchzimtohrli.functional import zimtohrli

    assert torch.cuda.is_available(), "CUDA required for sanitizer workload"
    observed_flags: list[list[str]] = []
    original_compile = _cuda_fused._compile

    def compile_with_lineinfo(nvrtc, program, flags):
        patched = list(flags)
        if b"-lineinfo" not in patched:
            patched.append(b"-lineinfo")
        observed_flags.append([f.decode("utf-8", errors="replace") for f in patched])
        return original_compile(nvrtc, program, patched)

    _cuda_fused._compile = compile_with_lineinfo
    _cuda_fused._kernels.cache_clear()

    gen = torch.Generator(device="cpu").manual_seed(2026)
    if tool == "memcheck":
        lengths = (1, 31, 32, 33, 563, 564, 565, 1128, 4096, 4097, 48000)
        walk_frames = (2, 31, 32, 33, 257)
    else:
        lengths = (1, 32, 33, 563, 564, 565, 4096, 4097)
        walk_frames = (2, 31, 32, 33)

    stream = torch.cuda.Stream()
    with torch.no_grad(), torch.cuda.stream(stream):
        assert torch.cuda.current_stream() != torch.cuda.default_stream()
        for length in lengths:
            pair = (torch.rand((2, length), generator=gen, dtype=torch.float32) * 2.0 - 1.0).cuda()
            drive, energy = _cuda_fused.frontend(pair)
            assert torch.isfinite(drive).all() and torch.isfinite(energy).all()
            if length in (33, 565, 4097):
                dist = zimtohrli(pair[1], pair[0], backend="cuda_fused")
                assert torch.isfinite(dist).all()

        # Non-contiguous view via public API + .neg() view directly on frontend.
        base = (torch.rand((2, 2, 1137 * 2), generator=gen, dtype=torch.float32) - 0.5).cuda()
        view_a, view_b = base[0, :, ::2], base[1, :, ::2]
        assert not view_a.is_contiguous()
        dist_view = zimtohrli(view_b, view_a, backend="cuda_fused")
        assert torch.isfinite(dist_view).all()
        neg_pair = base[0, :, :565].contiguous()._neg_view()
        assert neg_pair.is_neg()
        neg_drive, neg_energy = _cuda_fused.frontend(neg_pair)
        assert torch.isfinite(neg_drive).all() and torch.isfinite(neg_energy).all()

        # Exercise _alignment._WALK_SOURCE shared-memory ring buffer.
        for frames in walk_frames:
            local = torch.rand((1 if frames == 2 else 2, frames, frames), generator=gen, dtype=torch.float64).cuda()
            paths, out_lengths, audit_grid = _alignment._cuda_walk(local, audit=(frames <= 33))
            assert (out_lengths >= 1).all() and (paths >= 0).all()
            if audit_grid is not None:
                assert audit_grid.shape == local.shape

        # Replay the real long-input schedule on a bounded grid under each
        # sanitizer. The full-sized public dispatch is tested separately.
        chunks = _alignment._walk_chunks(28, 1447)
        assert chunks == (14, 14)
        frames = torch.rand((28, 6, 128), generator=gen).cuda()
        paths, sizes = _alignment._chunked_walk(frames, frames, chunks)
        assert (sizes == 6).all() and (paths[:, :6, 0] == paths[:, :6, 1]).all()

    torch.cuda.synchronize()
    assert len(observed_flags) >= 2, f"expected frontend and walk NVRTC compiles, got {observed_flags}"
    assert all("-lineinfo" in fl for fl in observed_flags), f"missing -lineinfo in {observed_flags}"
    print("LINEINFO_VERIFIED " + serialize_audit_json({
        "lengths": lengths, "walk_frames": walk_frames, "chunks": chunks, "chunk_frames": 6,
        "non_default": stream != torch.cuda.default_stream(), "flags": observed_flags,
    }), flush=True)
    return 0


def _detect_initcheck_scope() -> str:
    """Record compute-sanitizer --tool initcheck's documented scope line."""
    proc = subprocess.run(
        ["compute-sanitizer", "--tool", "initcheck", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    help_text = proc.stdout + "\n" + proc.stderr
    for line in help_text.splitlines():
        if "initcheck :" in line:
            return line.strip()
    return "initcheck scope line not found in --help"


def _run_sanitizer_cmd(
    tool: str,
    extra_sanitizer_args: list[str],
    child_args: list[str],
) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
    cmd = [
        "compute-sanitizer",
        "--tool",
        tool,
        "--error-exitcode=42",
        *extra_sanitizer_args,
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        *child_args,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    elapsed = round(time.perf_counter() - t0, 3)
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    summary_lines = [
        line.strip()
        for line in combined.splitlines()
        if any(
            marker in line
            for marker in (
                "ERROR SUMMARY:",
                "RACECHECK SUMMARY:",
                "Invalid __global__",
                "Uninitialized",
                "Barrier error",
                "Divergent thread",
                "Hazard",
                "RAW",
                "WAR",
                "WAW",
                "planted_",
                "LINEINFO_VERIFIED",
            )
        )
    ]
    return {
        "tool": tool,
        "cmd": cmd[:6],
        "returncode": proc.returncode,
        "seconds": elapsed,
        "summary_lines": summary_lines[:20],
        "tail": combined.splitlines()[-25:],
        "full_output": combined,
    }


def _waveform_sha(tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def serialize_audit_json(payload: Any) -> str:
    """Serialize audit records as strict JSON, rejecting NaN and +/-inf."""
    return json.dumps(payload, allow_nan=False)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _json_safe_float(value: float) -> float | str:
    val = float(value)
    return val if math.isfinite(val) else repr(val)


def _sanitize_bitwise_diff(diff: dict[str, Any] | None) -> dict[str, Any] | None:
    if diff is None:
        return None
    sanitized: dict[str, Any] = {}
    for key, val in diff.items():
        if isinstance(val, float) and not math.isfinite(val):
            sanitized[key] = repr(val)
        else:
            sanitized[key] = val
    return sanitized


def update_finite_max(current: float | None, candidate: float | None) -> float | None:
    """Update a running maximum while explicitly rejecting NaN and +/-inf."""
    if current is not None and not _is_finite_number(current):
        raise ValueError(f"running maximum must be finite, got {current!r}")
    if candidate is None:
        return current
    if not _is_finite_number(candidate):
        raise ValueError(f"cannot aggregate nonfinite residual {candidate!r}")
    cand = float(candidate)
    return cand if current is None or cand > current else current


def finite_max_abs_diff_scalar(
    lhs: float,
    rhs: float,
    *,
    lhs_name: str = "lhs",
    rhs_name: str = "rhs",
) -> tuple[float | None, list[str]]:
    """Return finite ``abs(lhs - rhs)`` or ``(None, nonfinite_field_names)``."""
    nonfinite: list[str] = []
    lhs_val = float(lhs)
    rhs_val = float(rhs)
    if not math.isfinite(lhs_val):
        nonfinite.append(lhs_name)
    if not math.isfinite(rhs_val):
        nonfinite.append(rhs_name)
    if nonfinite:
        return None, nonfinite
    diff = abs(lhs_val - rhs_val)
    if not math.isfinite(diff):
        return None, [f"{lhs_name}_minus_{rhs_name}"]
    return diff, []


def finite_max_abs_diff_tensor(
    lhs: Any,
    rhs: Any,
    *,
    lhs_name: str = "lhs",
    rhs_name: str = "rhs",
) -> tuple[float | None, list[str]]:
    """Return finite max ``abs(lhs - rhs)`` across tensors or ``(None, nonfinite_field_names)``."""
    import torch

    nonfinite: list[str] = []
    if not torch.isfinite(lhs).all():
        nonfinite.append(lhs_name)
    if not torch.isfinite(rhs).all():
        nonfinite.append(rhs_name)
    if nonfinite:
        return None, nonfinite
    if lhs.shape != rhs.shape:
        raise ValueError(f"shape mismatch between {lhs_name} {tuple(lhs.shape)} and {rhs_name} {tuple(rhs.shape)}")
    if lhs.numel() == 0:
        return 0.0, []
    residual = (lhs.detach().cpu() - rhs.detach().cpu()).abs()
    if not torch.isfinite(residual).all():
        return None, [f"{lhs_name}_minus_{rhs_name}"]
    max_val = float(residual.max().item())
    if not math.isfinite(max_val):
        return None, [f"{lhs_name}_minus_{rhs_name}"]
    return max_val, []


def evaluate_cpu_cuda_differential_case(
    label: str,
    *,
    cpu_drive: Any,
    gpu_drive: Any,
    cpu_energy: Any,
    gpu_energy: Any,
    cpu_distances: Any,
    gpu_distances: Any,
    cpu_paths: Any,
    gpu_paths: Any,
    cpu_lengths: Any,
    gpu_lengths: Any,
    bitwise_diff_fn: Any,
) -> dict[str, Any]:
    """Compare one CPU vs CUDA diagnostic pair with explicit finiteness checks."""
    import torch

    nonfinite_fields: list[str] = []
    for name, tensor in (
        ("cpu_drive", cpu_drive),
        ("gpu_drive", gpu_drive),
        ("cpu_energy", cpu_energy),
        ("gpu_energy", gpu_energy),
        ("cpu_distances", cpu_distances),
        ("gpu_distances", gpu_distances),
    ):
        if not torch.isfinite(tensor).all():
            nonfinite_fields.append(name)

    dist_abs, dist_nf = finite_max_abs_diff_tensor(
        cpu_distances, gpu_distances, lhs_name="cpu_distances", rhs_name="gpu_distances"
    )
    for name in dist_nf:
        if name not in nonfinite_fields:
            nonfinite_fields.append(name)

    drive_diff = _sanitize_bitwise_diff(bitwise_diff_fn(cpu_drive, gpu_drive))
    energy_diff = _sanitize_bitwise_diff(bitwise_diff_fn(cpu_energy, gpu_energy))
    dist_diff = _sanitize_bitwise_diff(bitwise_diff_fn(cpu_distances, gpu_distances))

    path_mismatches = 0
    if not torch.equal(cpu_lengths, gpu_lengths.cpu()):
        path_mismatches += 1
    else:
        for lane, plen in enumerate(cpu_lengths.tolist()):
            if not torch.equal(cpu_paths[lane, :plen], gpu_paths[lane, :plen].cpu()):
                path_mismatches += 1

    return {
        "case": label,
        "finite": len(nonfinite_fields) == 0,
        "nonfinite_fields": nonfinite_fields,
        "drive_ulp": 0 if drive_diff is None else int(drive_diff.get("max_ulp", 1)),
        "energy_ulp": 0 if energy_diff is None else int(energy_diff.get("max_ulp", 1)),
        "energy_diff": energy_diff,
        "distance_abs": dist_abs,
        "distance_ulp": 0 if dist_diff is None else int(dist_diff.get("max_ulp", 1)),
        "path_mismatches": path_mismatches,
    }


def aggregate_cpu_cuda_differential(
    case_results: list[dict[str, Any]],
    *,
    max_dist_tol: float = 1e-6,
) -> dict[str, Any]:
    """Aggregate CPU vs CUDA differential results without swallowing nonfinite residuals."""
    worst_drive_ulp = 0
    worst_energy_ulp = 0
    worst_energy_witness: dict[str, Any] | None = None
    worst_dist_abs: float | None = None
    worst_dist_ulp = 0
    path_mismatches = 0
    nonfinite_cases: list[dict[str, Any]] = []

    for entry in case_results:
        drive_ulp = int(entry.get("drive_ulp", 0))
        if drive_ulp > worst_drive_ulp:
            worst_drive_ulp = drive_ulp
        energy_ulp = int(entry.get("energy_ulp", 0))
        if energy_ulp > worst_energy_ulp:
            worst_energy_ulp = energy_ulp
            energy_diff = entry.get("energy_diff")
            if isinstance(energy_diff, dict):
                worst_energy_witness = {"case": entry.get("case"), **energy_diff}
        dist_ulp = int(entry.get("distance_ulp", 0))
        if dist_ulp > worst_dist_ulp:
            worst_dist_ulp = dist_ulp
        path_mismatches += int(entry.get("path_mismatches", 0))

        nf = list(entry.get("nonfinite_fields", []))
        raw_dist_abs = entry.get("distance_abs")
        if not entry.get("finite", True) or nf or not _is_finite_number(raw_dist_abs):
            if not _is_finite_number(raw_dist_abs) and "distance_abs" not in nf:
                nf.append("distance_abs")
            nonfinite_cases.append({"case": entry.get("case"), "fields": nf or ["unknown"]})
            continue
        worst_dist_abs = update_finite_max(worst_dist_abs, float(raw_dist_abs))

    ok = (
        len(case_results) > 0
        and len(nonfinite_cases) == 0
        and worst_drive_ulp == 0
        and worst_energy_ulp == 0
        and path_mismatches == 0
        and worst_dist_abs is not None
        and math.isfinite(worst_dist_abs)
        and worst_dist_abs <= max_dist_tol
    )
    return {
        "ok": ok,
        "cases": len(case_results),
        "worst_drive_ulp": worst_drive_ulp,
        "worst_energy_ulp": worst_energy_ulp,
        "worst_energy_witness": worst_energy_witness,
        "worst_distance_abs": worst_dist_abs,
        "worst_distance_ulp": worst_dist_ulp,
        "path_mismatches": path_mismatches,
        "nonfinite_count": len(nonfinite_cases),
        "nonfinite_cases": nonfinite_cases,
    }


def evaluate_backward_case(
    label: str,
    *,
    d_gpu: Any,
    ga_gpu: Any,
    gb_gpu: Any,
    d_cpu: Any | None = None,
    ga_cpu: Any | None = None,
    gb_cpu: Any | None = None,
) -> dict[str, Any]:
    """Check GPU/CPU forward and gradient finiteness and finite CPU-vs-GPU residual."""
    import torch

    nonfinite_fields: list[str] = []
    for name, tensor in (("d_gpu", d_gpu), ("ga_gpu", ga_gpu), ("gb_gpu", gb_gpu)):
        if not torch.isfinite(tensor).all():
            nonfinite_fields.append(name)

    grad_abs_diff: float | None = None
    has_cpu = any(t is not None for t in (d_cpu, ga_cpu, gb_cpu))
    if has_cpu:
        if d_cpu is None or ga_cpu is None or gb_cpu is None:
            raise ValueError("d_cpu, ga_cpu, and gb_cpu must all be supplied together")
        if not torch.isfinite(d_cpu).all():
            nonfinite_fields.append("d_cpu")
        diff_a, nf_a = finite_max_abs_diff_tensor(
            ga_gpu, ga_cpu, lhs_name="ga_gpu", rhs_name="ga_cpu"
        )
        diff_b, nf_b = finite_max_abs_diff_tensor(
            gb_gpu, gb_cpu, lhs_name="gb_gpu", rhs_name="gb_cpu"
        )
        for name in (*nf_a, *nf_b):
            if name not in nonfinite_fields:
                nonfinite_fields.append(name)
        if diff_a is not None and diff_b is not None:
            grad_abs_diff = update_finite_max(diff_a, diff_b)

    return {
        "case": label,
        "compared_cpu": has_cpu,
        "finite": len(nonfinite_fields) == 0,
        "nonfinite_fields": nonfinite_fields,
        "grad_abs_diff": grad_abs_diff,
    }


def aggregate_backward_finiteness(
    case_results: list[dict[str, Any]],
    *,
    reverse_refused: bool,
    forward_refused: bool,
    grad_abs_tol: float = 1e-4,
) -> dict[str, Any]:
    """Aggregate backward finiteness and CPU-vs-GPU gradient parity without NaN swallowing."""
    nonfinite_cases: list[dict[str, Any]] = []
    worst_grad_abs: float | None = None
    compared_cases = 0

    for entry in case_results:
        nf = list(entry.get("nonfinite_fields", []))
        if not entry.get("finite", True) or nf:
            nonfinite_cases.append({"case": entry.get("case"), "fields": nf or ["unknown"]})
            continue
        if entry.get("compared_cpu", False):
            compared_cases += 1
            raw_diff = entry.get("grad_abs_diff")
            if not _is_finite_number(raw_diff):
                nonfinite_cases.append({"case": entry.get("case"), "fields": ["grad_abs_diff"]})
                continue
            worst_grad_abs = update_finite_max(worst_grad_abs, float(raw_diff))

    grad_parity_ok = compared_cases == 0 or (
        worst_grad_abs is not None
        and math.isfinite(worst_grad_abs)
        and worst_grad_abs < grad_abs_tol
    )
    ok = (
        len(case_results) > 0
        and reverse_refused
        and forward_refused
        and len(nonfinite_cases) == 0
        and grad_parity_ok
    )
    return {
        "ok": ok,
        "cases": len(case_results),
        "compared_cpu_cases": compared_cases,
        "reverse_refused": reverse_refused,
        "forward_refused": forward_refused,
        "nonfinite_grads": len(nonfinite_cases),
        "nonfinite_cases": nonfinite_cases,
        "worst_cuda_vs_cpu_grad_abs": worst_grad_abs,
    }


def evaluate_cpp_crosscheck_case(
    label: str,
    *,
    samples: int,
    sha: str,
    cuda_fused: float,
    google_cpp: float,
    cpu_f32: float | None = None,
) -> dict[str, Any]:
    """Evaluate one pinned Google C++ cross-check case with explicit finiteness checks."""
    abs_diff, nonfinite = finite_max_abs_diff_scalar(
        cuda_fused, google_cpp, lhs_name="cuda_fused", rhs_name="google_cpp"
    )
    row: dict[str, Any] = {
        "case": label,
        "samples": samples,
        "sha": sha,
        "cuda_fused": _json_safe_float(cuda_fused),
        "google_cpp": _json_safe_float(google_cpp),
        "abs_diff": abs_diff,
    }
    if cpu_f32 is not None:
        cpu_diff, cpu_nonfinite = finite_max_abs_diff_scalar(
            cuda_fused, cpu_f32, lhs_name="cuda_fused", rhs_name="cpu_f32"
        )
        for name in cpu_nonfinite:
            if name not in nonfinite:
                nonfinite.append(name)
        row["cpu_f32"] = _json_safe_float(cpu_f32)
        row["fused_vs_cpu_abs"] = cpu_diff
    row["finite"] = len(nonfinite) == 0
    if nonfinite:
        row["nonfinite_fields"] = nonfinite
    return row


def aggregate_cpp_crosscheck(
    rows: list[dict[str, Any]],
    *,
    max_abs_tol: float = 1e-6,
) -> dict[str, Any]:
    """Aggregate Google C++ cross-check rows without letting NaN pass ``<= tol``."""
    max_cpp_abs: float | None = None
    nonfinite_cases: list[dict[str, Any]] = []

    for row in rows:
        nf = list(row.get("nonfinite_fields", []))
        raw_diff = row.get("abs_diff")
        diff_ok = _is_finite_number(raw_diff)
        cpu_diff_ok = True
        if "fused_vs_cpu_abs" in row:
            cpu_diff_ok = _is_finite_number(row["fused_vs_cpu_abs"])
        if not row.get("finite", True) or nf or not diff_ok or not cpu_diff_ok:
            if not diff_ok and "abs_diff" not in nf:
                nf.append("abs_diff")
            if not cpu_diff_ok and "fused_vs_cpu_abs" not in nf:
                nf.append("fused_vs_cpu_abs")
            nonfinite_cases.append({"case": row.get("case"), "fields": nf or ["unknown"]})
            continue
        max_cpp_abs = update_finite_max(max_cpp_abs, float(raw_diff))

    ok = (
        len(rows) > 0
        and len(nonfinite_cases) == 0
        and max_cpp_abs is not None
        and math.isfinite(max_cpp_abs)
        and max_cpp_abs <= max_abs_tol
    )
    return {
        "ok": ok,
        "cases": len(rows),
        "max_abs_diff": max_cpp_abs,
        "nonfinite_count": len(nonfinite_cases),
        "nonfinite_cases": nonfinite_cases,
        "rows": rows,
    }


def _check_installed(wheel: Path, pin: str) -> None:
    """Bind the exact archive and imported source modules before running probes."""
    import torchzimtohrli

    if hashlib.sha256(wheel.read_bytes()).hexdigest() != pin:
        raise ValueError("wheel digest differs")
    root = Path(sysconfig.get_path("purelib")).resolve()
    package = root / "torchzimtohrli"
    if Path(torchzimtohrli.__file__).resolve() != package / "__init__.py":
        raise ValueError("expected installed torchzimtohrli")
    with zipfile.ZipFile(wheel) as archive:
        names = [n for n in archive.namelist() if n.startswith("torchzimtohrli/") and n.endswith(".py")]
        actual = {p.relative_to(root).as_posix() for p in package.rglob("*.py")}
        if not names or len(names) != len(actual) or set(names) != actual:
            raise ValueError("installed package inventory differs from wheel")
        for name in names:
            if (root / name).read_bytes() != archive.read(name):
                raise ValueError(f"installed module differs from wheel: {name}")


def _print_environment(args: argparse.Namespace) -> None:
    import torch
    from torchzimtohrli import _cuda_fused

    if not torch.cuda.is_available():
        raise SystemExit("BLOCKED: CUDA device unavailable")
    device = torch.device("cuda", torch.cuda.current_device())

    # 1. Environment receipt
    san_ver = subprocess.run(
        ["compute-sanitizer", "--version"], capture_output=True, text=True, check=False
    )
    nvsmi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        import cuda.bindings

        cuda_bindings_ver = cuda.bindings.__version__
    except ImportError as exc:
        cuda_bindings_ver = repr(exc)

    try:
        cpu_isa = torch.backends.cpu.get_cpu_capability()
    except Exception:
        cpu_isa = "unknown"

    from cuda.bindings import nvrtc

    env_info = {
        "wheel_sha256": args.wheel_sha256,
        "observer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "nvrtc": _cuda_fused._nvrtc_version(nvrtc),
        "driver_api": _cuda_fused._driver_cuda_version(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_bindings": cuda_bindings_ver,
        "cpu_isa": cpu_isa,
        "gpu": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "nvidia_smi": nvsmi.stdout.strip(),
        "compute_sanitizer": " | ".join(
            line.strip() for line in san_ver.stdout.splitlines() if line.strip()
        ),
    }
    print("CUDA_AUDIT_ENV " + serialize_audit_json(env_info), flush=True)


def _suite_sections(record: Any) -> None:
    """Record the section that runs unit tests. A skipped test is not a pass."""
    import torch
    from test_constants_parity import compare_device_constants

    # 2. Device-independent constants parity (CPU vs CUDA, 0 ULP)
    t0 = time.perf_counter()
    inventory, const_mismatches = compare_device_constants(
        torch.device("cpu"), torch.device("cuda", torch.cuda.current_device()))
    pytest_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "--color=no", "tests/test_constants_parity.py"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    tail = pytest_proc.stdout.strip().splitlines()[-4:]
    all_ran = bool(tail) and re.match(r"[1-9]\d* passed(, \d+ warnings?)? in ", tail[-1]) is not None
    record(
        "constants_parity",
        len(const_mismatches) == 0 and pytest_proc.returncode == 0 and all_ran,
        {
            "seconds": round(time.perf_counter() - t0, 3),
            "total_constants": len(inventory),
            "mismatch_count": len(const_mismatches),
            "mismatches": const_mismatches,
            "pytest_returncode": pytest_proc.returncode,
            "pytest_tail": tail,
        },
    )


def _gpu_sections(args: argparse.Namespace, record: Any) -> None:
    """Record the sections that measure on the GPU."""
    import numpy as np
    import torch
    from test_constants_parity import bitwise_diff
    from torchzimtohrli import _cuda_fused, _filterbank, _resonator
    from torchzimtohrli._api import _score
    from torchzimtohrli.functional import zimtohrli

    device = torch.device("cuda", torch.cuda.current_device())

    # 3. Planted compute-sanitizer positive controls (4/4) under PYTORCH_NO_CUDA_MEMORY_CACHING=1
    initcheck_scope = _detect_initcheck_scope()
    control_specs = [
        ("memcheck", [], ("Invalid __global__ read",), "planted_oob.cu:"),
        ("initcheck", [], ("Uninitialized __global__ memory read",), "planted_uninit_global.cu:"),
        ("racecheck", ["--racecheck-report", "hazard"], ("Hazard",), "planted_race.cu:"),
        ("synccheck", [], ("Barrier error detected",), "planted_synccheck.cu:"),
    ]
    controls_report: dict[str, Any] = {"initcheck_documented_scope": initcheck_scope, "controls": {}}
    controls_caught = 0
    for tool, extra_args, markers, lineinfo_marker in control_specs:
        res = _run_sanitizer_cmd(tool, extra_args, ["--sanitizer-control", tool])
        out = res["full_output"]
        marker_hit = all(m.lower() in out.lower() for m in markers)
        lineinfo_hit = lineinfo_marker in out
        caught = (
            res["returncode"] != 0
            and marker_hit
            and lineinfo_hit
            and ("ERROR SUMMARY: 0 errors" not in out)
        )
        if caught:
            controls_caught += 1
        entry: dict[str, Any] = {
            "caught": caught,
            "returncode": res["returncode"],
            "seconds": res["seconds"],
            "marker_hit": marker_hit,
            "lineinfo_hit": lineinfo_hit,
            "summary_lines": res["summary_lines"][:8],
        }
        if not caught:
            entry["tail"] = res["tail"]
        controls_report["controls"][tool] = entry

    # Also probe uninitialized __shared__ memory under initcheck and divergent __syncthreads()
    # under synccheck on Volta+ ITS to document tool scope empirically.
    shared_probe = _run_sanitizer_cmd("initcheck", [], ["--sanitizer-control", "initcheck_shared_probe"])
    shared_out = shared_probe["full_output"]
    controls_report["initcheck_shared_scope_probe"] = {
        "detected": shared_probe["returncode"] != 0 and ("ERROR SUMMARY: 0 errors" not in shared_out),
        "returncode": shared_probe["returncode"],
        "seconds": shared_probe["seconds"],
        "summary_lines": shared_probe["summary_lines"][:8],
    }
    sync_div_probe = _run_sanitizer_cmd("synccheck", [], ["--sanitizer-control", "synccheck_divergent_probe"])
    sync_div_out = sync_div_probe["full_output"]
    controls_report["synccheck_divergent_syncthreads_scope_probe"] = {
        "detected": sync_div_probe["returncode"] != 0 and ("ERROR SUMMARY: 0 errors" not in sync_div_out),
        "returncode": sync_div_probe["returncode"],
        "seconds": sync_div_probe["seconds"],
        "summary_lines": sync_div_probe["summary_lines"][:8],
    }
    controls_report["caught_count"] = controls_caught
    controls_report["total_controls"] = len(control_specs)
    record("planted_sanitizer_controls", controls_caught == len(control_specs), controls_report)

    # 4. Real _cuda_fused.py & _alignment._WALK_SOURCE compute-sanitizer passes (4/4)
    workload_specs = [
        ("memcheck", []),
        ("initcheck", []),
        ("racecheck", ["--racecheck-report", "hazard"]),
        ("synccheck", []),
    ]
    workload_report: dict[str, Any] = {}
    workloads_clean = 0
    for tool, extra_args in workload_specs:
        flags = ["--sanitizer-workload", tool]
        if args.wheel:
            flags.extend(["--wheel", str(args.wheel), "--wheel-sha256", args.wheel_sha256])
        res = _run_sanitizer_cmd(tool, extra_args, flags)
        out = res["full_output"]
        zero_errors = (
            "ERROR SUMMARY: 0 errors" in out
            or "RACECHECK SUMMARY: 0 hazards" in out
        )
        lineinfo_ok = "LINEINFO_VERIFIED" in out
        clean = res["returncode"] == 0 and zero_errors and lineinfo_ok
        if clean:
            workloads_clean += 1
        w_entry: dict[str, Any] = {
            "clean": clean,
            "returncode": res["returncode"],
            "seconds": res["seconds"],
            "lineinfo_verified": lineinfo_ok,
            "summary_lines": res["summary_lines"][:8],
        }
        if not clean:
            w_entry["tail"] = res["tail"]
        workload_report[tool] = w_entry
    record(
        "sanitizer_workloads",
        workloads_clean == len(workload_specs),
        {"clean_count": workloads_clean, "total": len(workload_specs), "tools": workload_report},
    )

    # 5. Planted kernel controls (--fmad=true and off-by-one _FIR stride)
    t0 = time.perf_counter()
    with torch.no_grad():
        t_4096 = torch.arange(4096, dtype=torch.float32)
        sine_1k = torch.sin(t_4096 * (math.tau * 1000.0 / 48000.0)) * 0.5
        pcm_fmad = torch.stack((sine_1k, sine_1k.flip(0))).cuda()
        good_drive, good_energy = _cuda_fused.frontend(pcm_fmad)
        unfused_drive = _resonator.drive(pcm_fmad)
        unfused_energy = _filterbank.frame_energy(unfused_drive)
        clean_fmad_diff = bitwise_diff(good_energy, unfused_energy)

        fmad_mod = _nvrtc_compile_module(
            _cuda_fused._FIR + _cuda_fused._RESONATE + _cuda_fused._BANK,
            b"frontend_fmad_true.cu",
            ["fir", "resonate", "bank"],
            [b"--fmad=true"],
        )
        taps = pcm_fmad.new_tensor((_resonator._RESONATOR, _resonator._LINEAR))
        feedback = pcm_fmad.new_tensor((_resonator._MUL0, _resonator._MUL1))
        coeff = _filterbank._coefficients(device)
        lanes, samples = pcm_fmad.shape
        filtered = pcm_fmad.new_empty(2, lanes, samples)
        fmad_mod["fir"](
            grid=((pcm_fmad.numel() + 127) // 128, 1, 1),
            block=(128, 1, 1),
            args=[pcm_fmad, taps, filtered, samples, lanes],
        )
        packed = filtered.transpose(1, 2).contiguous()
        bad_drive = pcm_fmad.new_empty(samples, lanes)
        fmad_mod["resonate"](
            grid=((lanes + 31) // 32, 1, 1),
            block=(32, 1, 1),
            args=[packed, bad_drive, feedback, samples, lanes],
        )
        bad_energy = pcm_fmad.new_empty(lanes, (samples + 563) // 564, 128)
        fmad_mod["bank"](
            grid=(lanes, 1, 1),
            block=(128, 1, 1),
            args=[bad_drive, bad_energy, *coeff, samples, lanes],
        )
        fmad_diff = bitwise_diff(good_energy, bad_energy)

        # Control B: off-by-one right-padding stride in _FIR
        assert "t + j < samples ? pcm[index + j] : 0.0f" in _cuda_fused._FIR
        bad_fir_src = _cuda_fused._FIR.replace(
            "t + j < samples ? pcm[index + j] : 0.0f",
            "t + j < samples - 1 ? pcm[index + j] : 0.0f",
            1,
        )
        bad_fir_mod = _nvrtc_compile_module(
            bad_fir_src + _cuda_fused._RESONATE,
            b"fir_stride_bug.cu",
            ["fir", "resonate"],
            [b"--fmad=false"],
        )
        gen = torch.Generator().manual_seed(77)
        pcm_33 = (torch.rand((2, 33), generator=gen, dtype=torch.float32) * 2.0 - 1.0).cuda()
        pcm_33[:, -1] = 1.0
        ref_drive_33, _ = _cuda_fused.frontend(pcm_33)
        filt_33 = pcm_33.new_empty(2, 2, 33)
        bad_fir_mod["fir"](
            grid=((pcm_33.numel() + 127) // 128, 1, 1),
            block=(128, 1, 1),
            args=[pcm_33, taps, filt_33, 33, 2],
        )
        packed_33 = filt_33.transpose(1, 2).contiguous()
        bad_drive_33 = pcm_33.new_empty(33, 2)
        bad_fir_mod["resonate"](
            grid=(1, 1, 1),
            block=(32, 1, 1),
            args=[packed_33, bad_drive_33, feedback, 33, 2],
        )
        stride_diff = bitwise_diff(ref_drive_33, bad_drive_33.T)

    fmad_caught = clean_fmad_diff is None and fmad_diff is not None and fmad_diff["max_ulp"] > 0
    stride_caught = stride_diff is not None and stride_diff["max_ulp"] > 0
    record(
        "planted_kernel_controls",
        fmad_caught and stride_caught,
        {
            "seconds": round(time.perf_counter() - t0, 3),
            "clean_fused_vs_unfused_ulp": 0 if clean_fmad_diff is None else clean_fmad_diff["max_ulp"],
            "fmad_true_caught": fmad_caught,
            "fmad_true_diff": fmad_diff,
            "fir_stride_caught": stride_caught,
            "fir_stride_diff": stride_diff,
        },
    )

    # 6A. Fused vs unfused CUDA (0 ULP across boundary lengths)
    t0 = time.perf_counter()
    fused_lengths = (1, 31, 32, 33, 63, 64, 563, 564, 565, 1128, 4096, 4097)
    fused_failures: list[dict[str, Any]] = []
    gen = torch.Generator().manual_seed(101)
    with torch.no_grad():
        for length in fused_lengths:
            ref = (torch.rand((1, 2, length), generator=gen, dtype=torch.float32) * 2.0 - 1.0).cuda()
            est = (torch.rand((1, 2, length), generator=gen, dtype=torch.float32) * 2.0 - 1.0).cuda()
            _, fused_tr = _score(ref, est, diagnostics=True, backend="cuda_fused")
            _, eager_tr = _score(ref, est, diagnostics=True, backend="torch")
            assert fused_tr is not None and eager_tr is not None
            for field in (
                "drive",
                "energy",
                "reference",
                "estimate",
                "scaled_reference",
                "scaled_estimate",
                "lengths",
                "similarity",
                "distances",
            ):
                lhs = getattr(fused_tr, field)
                rhs = getattr(eager_tr, field)
                if lhs.is_floating_point() and not (
                    torch.isfinite(lhs).all() and torch.isfinite(rhs).all()
                ):
                    fused_failures.append({"length": length, "field": field, "reason": "nonfinite"})
                    continue
                diff = _sanitize_bitwise_diff(bitwise_diff(lhs, rhs))
                if diff is not None:
                    fused_failures.append({"length": length, "field": field, "diff": diff})
            for lane, path_len in enumerate(eager_tr.lengths.tolist()):
                if not torch.equal(
                    fused_tr.paths[lane, :path_len], eager_tr.paths[lane, :path_len]
                ):
                    fused_failures.append({"length": length, "field": f"paths[{lane}]"})
    record(
        "fused_vs_unfused_cuda",
        len(fused_failures) == 0,
        {
            "seconds": round(time.perf_counter() - t0, 3),
            "cases": len(fused_lengths),
            "max_ulp": 0 if not fused_failures else "nonzero",
            "failures": fused_failures[:5],
        },
    )

    # 6B. CPU vs CUDA energy, drive, path, and distance (including filterbank window offset-119 witness)
    t0 = time.perf_counter()
    cpu_cases: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    gen = torch.Generator().manual_seed(202)
    for length in (1, 31, 32, 33, 63, 563, 564, 565, 1137, 4096):
        r = torch.rand((1, 1, length), generator=gen, dtype=torch.float32) * 2.0 - 1.0
        e = torch.rand((1, 1, length), generator=gen, dtype=torch.float32) * 2.0 - 1.0
        cpu_cases.append((f"rand_T{length}", r, e))
    # Deterministic filterbank window offset-119 witness (T=4097 Nyquist-decay + spike at 1284)
    t4097 = torch.arange(4097, dtype=torch.float32)
    w_ref = ((-1.0) ** t4097) * torch.exp(-t4097 / 600.0) * 0.5
    w_ref[1284] = 0.9
    w_est = w_ref.clone()
    w_est[2000:] += 1e-4 * torch.sin(t4097[2000:] * 0.3)
    cpu_cases.append(("filterbank_window_offset119_T4097", w_ref[None, None], w_est[None, None]))

    diff_case_results: list[dict[str, Any]] = []
    with torch.no_grad():
        for label, r_cpu, e_cpu in cpu_cases:
            _, cpu_tr = _score(r_cpu, e_cpu, diagnostics=True, backend="torch")
            _, gpu_tr = _score(r_cpu.cuda(), e_cpu.cuda(), diagnostics=True, backend="cuda_fused")
            assert cpu_tr is not None and gpu_tr is not None
            diff_case_results.append(
                evaluate_cpu_cuda_differential_case(
                    label,
                    cpu_drive=cpu_tr.drive,
                    gpu_drive=gpu_tr.drive,
                    cpu_energy=cpu_tr.energy,
                    gpu_energy=gpu_tr.energy,
                    cpu_distances=cpu_tr.distances,
                    gpu_distances=gpu_tr.distances,
                    cpu_paths=cpu_tr.paths,
                    gpu_paths=gpu_tr.paths,
                    cpu_lengths=cpu_tr.lengths,
                    gpu_lengths=gpu_tr.lengths,
                    bitwise_diff_fn=bitwise_diff,
                )
            )

    diff_summary = aggregate_cpu_cuda_differential(diff_case_results, max_dist_tol=1e-6)
    record(
        "cpu_vs_cuda_differential",
        diff_summary["ok"],
        {
            "seconds": round(time.perf_counter() - t0, 3),
            **{k: v for k, v in diff_summary.items() if k != "ok"},
        },
    )

    # 6C. 6 Non-contiguous / special views (0 ULP vs contiguous CUDA)
    t0 = time.perf_counter()
    gen = torch.Generator().manual_seed(303)
    raw_ref = (torch.rand((2, 1137), generator=gen, dtype=torch.float32) * 1.8 - 0.9).cuda()
    raw_est = (torch.rand((2, 1137), generator=gen, dtype=torch.float32) * 1.8 - 0.9).cuda()
    # Construct all 6 view families
    step2_buf_r = torch.empty((2, 1137 * 2), device=device, dtype=torch.float32)
    step2_buf_r[:, ::2] = raw_ref
    step2_buf_r[:, 1::2] = 0.25
    step2_buf_e = torch.empty((2, 1137 * 2), device=device, dtype=torch.float32)
    step2_buf_e[:, ::2] = raw_est
    step2_buf_e[:, 1::2] = -0.25

    padded_t_r = torch.empty((1137, 4), device=device, dtype=torch.float32)
    padded_t_r[:, :2] = raw_ref.T
    padded_t_r[:, 2:] = 0.5
    padded_t_e = torch.empty((1137, 4), device=device, dtype=torch.float32)
    padded_t_e[:, :2] = raw_est.T
    padded_t_e[:, 2:] = -0.5

    neg_ref = raw_ref._neg_view()
    neg_est = raw_est._neg_view()
    assert neg_ref.is_neg() and neg_ref.is_contiguous()

    views: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
        "slice_step2": (step2_buf_r[:, ::2], step2_buf_e[:, ::2]),
        "transpose_contig_roundtrip": (raw_ref.T.contiguous().T, raw_est.T.contiguous().T),
        "transposed_noncontig": (padded_t_r[:, :2].T, padded_t_e[:, :2].T),
        "flip": (raw_ref.flip(-1), raw_est.flip(-1)),
        "neg": (neg_ref, neg_est),
        "expanded": (raw_ref[:1].expand(2, -1), raw_est[:1].expand(2, -1)),
    }
    view_results: dict[str, Any] = {}
    views_ok = True
    with torch.no_grad():
        # Verify _cuda_fused.frontend rejects non-contiguous and resolves lazy _neg_view to 0 ULP.
        try:
            _cuda_fused.frontend(step2_buf_r[:, ::2])
            noncontig_rejected = False
        except ValueError:
            noncontig_rejected = True
        neg_d1, neg_e1 = _cuda_fused.frontend(neg_ref)
        neg_d2, neg_e2 = _cuda_fused.frontend((-raw_ref).contiguous())
        neg_frontend_ok = (
            torch.isfinite(neg_d1).all().item()
            and torch.isfinite(neg_d2).all().item()
            and torch.isfinite(neg_e1).all().item()
            and torch.isfinite(neg_e2).all().item()
            and bitwise_diff(neg_d1, neg_d2) is None
            and bitwise_diff(neg_e1, neg_e2) is None
        )
        views_ok = noncontig_rejected and neg_frontend_ok

        for vname, (vr, ve) in views.items():
            got = zimtohrli(ve, vr, backend="cuda_fused")
            exp = zimtohrli(ve.clone().contiguous(), vr.clone().contiguous(), backend="cuda_fused")
            finite = bool(torch.isfinite(got).all().item() and torch.isfinite(exp).all().item())
            diff = _sanitize_bitwise_diff(bitwise_diff(got, exp))
            ok = finite and diff is None
            if not ok:
                views_ok = False
            view_results[vname] = {
                "is_contiguous": vr.is_contiguous(),
                "finite": finite,
                "ulp": 0 if diff is None else diff["max_ulp"],
                "ok": ok,
            }
    record(
        "non_contiguous_views",
        views_ok,
        {
            "seconds": round(time.perf_counter() - t0, 3),
            "frontend_rejects_noncontig": noncontig_rejected,
            "frontend_neg_0ulp": neg_frontend_ok,
            "views": view_results,
        },
    )

    # 6D. 8-lane heterogeneous batch (0 ULP cross-lane isolation)
    t0 = time.perf_counter()
    t4k = torch.arange(4096, dtype=torch.float32)
    het_lanes = torch.stack(
        [
            torch.zeros(4096, dtype=torch.float32),
            torch.full((4096,), -0.0, dtype=torch.float32),
            torch.full((4096,), 1.4e-45, dtype=torch.float32),
            torch.full((4096,), 1e-38, dtype=torch.float32),
            torch.full((4096,), 1e-20, dtype=torch.float32),
            torch.full((4096,), 1e-6, dtype=torch.float32),
            ((-1.0) ** t4k),
            torch.sin(t4k * (math.tau * 1001.0 / 48000.0)) * 0.8,
        ]
    ).cuda()
    het_target = het_lanes.roll(1, dims=0).contiguous()
    with torch.no_grad():
        batch_drive, batch_energy = _cuda_fused.frontend(het_lanes)
        batch_dist = zimtohrli(het_lanes, het_target, backend="cuda_fused")
        lane_failures: list[dict[str, Any]] = []
        for idx in range(8):
            pair_lane = torch.stack((het_lanes[idx], het_lanes[idx]))
            s_drive, s_energy = _cuda_fused.frontend(pair_lane)
            d_diff = _sanitize_bitwise_diff(bitwise_diff(batch_drive[idx], s_drive[0]))
            e_diff = _sanitize_bitwise_diff(bitwise_diff(batch_energy[idx], s_energy[0]))
            s_dist = zimtohrli(het_lanes[idx], het_target[idx], backend="cuda_fused")
            dist_diff = _sanitize_bitwise_diff(bitwise_diff(batch_dist[idx], s_dist))
            lane_finite = bool(
                torch.isfinite(batch_drive[idx]).all().item()
                and torch.isfinite(s_drive[0]).all().item()
                and torch.isfinite(batch_energy[idx]).all().item()
                and torch.isfinite(s_energy[0]).all().item()
                and torch.isfinite(batch_dist[idx]).all().item()
                and torch.isfinite(s_dist).all().item()
            )
            if not lane_finite or d_diff is not None or e_diff is not None or dist_diff is not None:
                lane_failures.append(
                    {
                        "lane": idx,
                        "finite": lane_finite,
                        "drive": d_diff,
                        "energy": e_diff,
                        "dist": dist_diff,
                    }
                )
    record(
        "heterogeneous_8lane_isolation",
        len(lane_failures) == 0,
        {
            "seconds": round(time.perf_counter() - t0, 3),
            "lanes": 8,
            "samples": 4096,
            "max_ulp": 0 if not lane_failures else "nonzero",
            "failures": lane_failures,
        },
    )

    # 6E. Backward finiteness & autograd refusal
    t0 = time.perf_counter()
    p33 = torch.linspace(-0.5, 0.5, 33, device=device, dtype=torch.float32)
    t33 = p33.roll(3) * 0.8
    reverse_refused = False
    try:
        zimtohrli(p33.clone().requires_grad_(True), t33, backend="cuda_fused")
    except RuntimeError:
        reverse_refused = True
    forward_refused = False
    with torch.no_grad(), torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(t33, torch.ones_like(t33))
        try:
            zimtohrli(p33, dual, backend="cuda_fused")
        except RuntimeError:
            forward_refused = True

    gen = torch.Generator().manual_seed(404)
    bwd_specs = [
        ("rand_64", torch.rand(64, generator=gen) * 1.6 - 0.8, torch.rand(64, generator=gen) * 1.6 - 0.8),
        ("identical_64", torch.sin(torch.arange(64, dtype=torch.float32) * 0.2) * 0.5, None),
        ("zeros_64", torch.zeros(64), torch.zeros(64)),
        ("subnormal_64", torch.full((64,), 1e-40), torch.full((64,), -1e-40)),
        ("rand_565", torch.rand(565, generator=gen) * 1.6 - 0.8, torch.rand(565, generator=gen) * 1.6 - 0.8),
        ("burst_2048", torch.cat((torch.ones(64) * 0.9, torch.full((1984,), 1e-6))), torch.zeros(2048)),
        ("nyquist_4096", ((-1.0) ** torch.arange(4096, dtype=torch.float32)) * 0.5, torch.zeros(4096)),
        ("sine_4096", torch.sin(torch.arange(4096, dtype=torch.float32) * 0.13) * 0.7, torch.sin(torch.arange(4096, dtype=torch.float32) * 0.14) * 0.6),
    ]
    bwd_case_results: list[dict[str, Any]] = []
    for label, a_cpu, b_cpu in bwd_specs:
        if b_cpu is None:
            b_cpu = a_cpu.clone()
        a_g = a_cpu.cuda().detach().requires_grad_(True)
        b_g = b_cpu.cuda().detach().requires_grad_(True)
        d_g = zimtohrli(a_g, b_g, backend="auto")
        ga, gb = torch.autograd.grad(d_g, (a_g, b_g))
        d_c = gca = gcb = None
        if a_cpu.numel() <= 565:
            a_c = a_cpu.detach().clone().requires_grad_(True)
            b_c = b_cpu.detach().clone().requires_grad_(True)
            d_c = zimtohrli(a_c, b_c, backend="torch")
            gca, gcb = torch.autograd.grad(d_c, (a_c, b_c))
        bwd_case_results.append(
            evaluate_backward_case(
                label,
                d_gpu=d_g,
                ga_gpu=ga,
                gb_gpu=gb,
                d_cpu=d_c,
                ga_cpu=gca,
                gb_cpu=gcb,
            )
        )

    bwd_summary = aggregate_backward_finiteness(
        bwd_case_results,
        reverse_refused=reverse_refused,
        forward_refused=forward_refused,
        grad_abs_tol=1e-4,
    )
    record(
        "backward_finiteness",
        bwd_summary["ok"],
        {
            "seconds": round(time.perf_counter() - t0, 3),
            **{k: v for k, v in bwd_summary.items() if k != "ok"},
        },
    )

    # 6F. Pinned Google C++ Pyohrli cross-check
    if not args.skip_cpp:
        t0 = time.perf_counter()
        sys.path.insert(0, args.pyohrli_dir)
        import pyohrli

        metric = pyohrli.Pyohrli()
        gen = torch.Generator().manual_seed(505)
        t48k = torch.arange(48000, dtype=torch.float32)
        cpp_cases = [
            ("rand_63", torch.rand(63, generator=gen) * 1.8 - 0.9, torch.rand(63, generator=gen) * 1.8 - 0.9),
            ("rand_65", torch.rand(65, generator=gen) * 1.8 - 0.9, torch.rand(65, generator=gen) * 1.8 - 0.9),
            ("sine_565", torch.sin(torch.arange(565, dtype=torch.float32) * 0.1) * 0.5, torch.sin(torch.arange(565, dtype=torch.float32) * 0.105) * 0.5),
            ("nyquist_vs_dc_4096", ((-1.0) ** torch.arange(4096, dtype=torch.float32)) * 0.5, torch.full((4096,), 0.25)),
            ("filterbank_window_offset119_T4097", w_ref, w_est),
            ("burst_tail_48k", torch.cat((torch.sin(t48k[:2000] * 0.13) * 0.9, torch.full((46000,), 1e-6))), torch.zeros(48000)),
            ("subnormal_48k", torch.full((48000,), 1e-40), torch.full((48000,), -1e-40)),
        ]
        cpp_rows: list[dict[str, Any]] = []
        with torch.no_grad():
            for label, ref_cpu, est_cpu in cpp_cases:
                fused_val = float(
                    zimtohrli(est_cpu.cuda(), ref_cpu.cuda(), backend="cuda_fused").item()
                )
                cpp_val = float(
                    metric.distance(
                        np.ascontiguousarray(ref_cpu.numpy(), dtype=np.float32),
                        np.ascontiguousarray(est_cpu.numpy(), dtype=np.float32),
                    )
                )
                cpu_val = (
                    float(zimtohrli(est_cpu, ref_cpu, backend="torch").item())
                    if ref_cpu.numel() <= 4097
                    else None
                )
                cpp_rows.append(
                    evaluate_cpp_crosscheck_case(
                        label,
                        samples=ref_cpu.numel(),
                        sha=_waveform_sha(ref_cpu),
                        cuda_fused=fused_val,
                        google_cpp=cpp_val,
                        cpu_f32=cpu_val,
                    )
                )

        cpp_summary = aggregate_cpp_crosscheck(cpp_rows, max_abs_tol=1e-6)
        record(
            "google_cpp_crosscheck",
            cpp_summary["ok"],
            {
                "seconds": round(time.perf_counter() - t0, 3),
                "google_commit": GOOGLE_ZIMTOHRLI_COMMIT,
                "highway_commit": HIGHWAY_COMMIT,
                **{k: v for k, v in cpp_summary.items() if k != "ok"},
            },
        )


def _worker_run(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    total_t0 = time.perf_counter()
    _print_environment(args)
    sections: dict[str, dict[str, Any]] = {}
    all_ok = True

    def record(name: str, ok: bool, detail: dict[str, Any]) -> None:
        nonlocal all_ok
        if not ok:
            all_ok = False
        payload = {"section": name, "ok": ok, **detail}
        sections[name] = payload
        print("CUDA_AUDIT_SECTION " + serialize_audit_json(payload), flush=True)

    _suite_sections(record)
    _gpu_sections(args, record)

    total_seconds = round(time.perf_counter() - total_t0, 3)
    summary = {
        "ok": all_ok,
        "total_seconds": total_seconds,
        "sections": {k: v["ok"] for k, v in sections.items()},
    }
    print("CUDA_AUDIT_SUMMARY " + serialize_audit_json(summary), flush=True)
    return 0 if all_ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", help="Full 40-character commit SHA (host Modal launcher mode)")
    parser.add_argument("--gpu", choices=GPUS, default="L4", help="Modal GPU SKU (default: L4)")
    parser.add_argument("--timeout", type=int, default=900, help=f"Modal sandbox timeout seconds, at most {MAX_TIMEOUT}")
    parser.add_argument("--run", action="store_true", help="Allocate Modal GPU and run the suite")
    parser.add_argument("--skip-cpp", action="store_true", help="Skip pinned Google C++ Pyohrli check")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--wheel", type=Path, help="Installed archive for --worker")
    parser.add_argument("--wheel-sha256", help="Expected digest of the installed archive")
    parser.add_argument("--pyohrli-dir", default=PYOHRLI_DIR, help=argparse.SUPPRESS)
    parser.add_argument(
        "--sanitizer-control",
        choices=(
            "memcheck",
            "initcheck",
            "initcheck_shared_probe",
            "racecheck",
            "synccheck",
            "synccheck_divergent_probe",
        ),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--sanitizer-workload",
        choices=("memcheck", "initcheck", "racecheck", "synccheck"),
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)

    if args.wheel is not None or args.wheel_sha256 is not None:
        if not (args.worker or args.sanitizer_workload) or not args.wheel or not args.wheel_sha256:
            parser.error("supply both wheel options on the CUDA worker")
        args.wheel = args.wheel.resolve()
        _check_installed(args.wheel, args.wheel_sha256)

    if args.sanitizer_control:
        return _run_sanitizer_control_child(args.sanitizer_control)
    if args.sanitizer_workload:
        return _run_sanitizer_workload_child(args.sanitizer_workload)
    if args.worker:
        return _worker_run(args)

    if not args.commit or not re.fullmatch("[0-9a-f]{40}", args.commit):
        parser.error("--commit must be a full 40-character lowercase commit SHA")
    if not 0 < args.timeout <= MAX_TIMEOUT:
        parser.error(f"--timeout must be between 1 and {MAX_TIMEOUT} seconds")
    if args.run:
        modal_cuda.require_public_commit(args.commit)

    with tempfile.TemporaryDirectory() as tmp:
        archive = stage(args.commit, Path(tmp))
        print(
            f"Staged {args.commit} ({archive.stat().st_size} bytes) for Modal {args.gpu} "
            f"(timeout={args.timeout}s, skip_cpp={args.skip_cpp})",
            flush=True,
        )
        return modal_run(args, archive) if args.run else 0


if __name__ == "__main__":
    sys.exit(main())
