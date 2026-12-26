# Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from google/zimtohrli bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94,
# cpp/zimt/zimtohrli.{h,cc}. We fuse the forward recurrences within each
# independent lane and reuse the PyTorch parameter tables.
"""CUDA scoring and gradient kernels and per-device NVRTC loader."""

import ctypes
from functools import wraps
import os
import sys
import threading
from typing import NamedTuple
import warnings

import torch
from torch import Tensor

from . import _filterbank, _resonator
from ._inputs import (
    _compiler_disable, _is_functorch_wrapped, _needs_grad, _outside_functionalize, check_extent,
    check_recorded,
)

# One thread per output sample. Preserve the four groups of eight products,
# including the right-hand zero padding within each individual waveform.
_FIR = r"""
extern "C" __global__ void fir(
    const float* pcm, const float* taps, float* filtered, int samples, int lanes
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= lanes * samples) return;
    int t = index % samples;
    float window[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j)
        window[j] = t + j < samples ? pcm[index + j] : 0.0f;

    #pragma unroll
    for (int channel = 0; channel < 2; ++channel) {
        const float* h = taps + channel * 32;
        float a[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            a[j] = window[j] * h[j] + window[j+8] * h[j+8];
            a[j] += window[j+16] * h[j+16];
            a[j] += window[j+24] * h[j+24];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) a[j] += a[j+4];
        filtered[channel * lanes * samples + index] = (a[0]+a[2]) + (a[1]+a[3]);
    }
}
"""

# One thread per waveform, with adjacent lanes reading adjacent addresses.
# Pass the two feedback coefficients as binary32 data, like the FIR taps.
_RESONATE = r"""
extern "C" __global__ void resonate(
    const float* filtered, float* drive, const float* feedback, int samples, int lanes
) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    float m0 = feedback[0], m1 = feedback[1];
    float x = 0, y = 0;
    #pragma unroll 16
    for (int t = 0; t < samples; ++t) {
        int index = t * lanes + lane;
        x = m0 * x + m1 * y + filtered[index];
        y += x;
        drive[index] = x + filtered[lanes * samples + index];
    }
}
"""

# One block per waveform, one thread per frequency. Advance the three complex
# stages in dependency order. Only the partial final block folds its own
# complementary energy into the output. A full block carries it forward.
_BANK = r"""
extern "C" __global__ void bank(
    const float* drive, float* output, const float* decay, const float* gain,
    const float* cosine, const float* negative_sine,
    const float* weight, const float* complement, int samples, int lanes
) {
    int lane = blockIdx.x, k = threadIdx.x;
    float a = decay[k], co = cosine[k], ns = negative_sine[k];
    float re = gain[k], im = 0;
    float r1 = 0, i1 = 0, r2 = 0, i2 = 0, r3 = 0, i3 = 0;
    float current = 0, pending = 0;
    int frames = (samples + 563) / 564;
    for (int f = 0; f < frames; ++f) {
        int count = min(564, samples - f * 564);
        #pragma unroll 4
        for (int t = 0; t < count; ++t) {
            float sample = drive[(f * 564 + t) * lanes + lane];
            float dr = r1 * a, di = i1 * a;
            r2 = __fmaf_rn(r2, a, dr);
            i2 = __fmaf_rn(i2, a, di);
            r3 = __fmaf_rn(r3, a, r2);
            i3 = __fmaf_rn(i3, a, i2);
            r1 = __fmaf_rn(re, sample, dr);
            i1 = __fmaf_rn(im, sample, di);
            // --fmad=false preserves the separate phase products as in _process.
            float next_re = co * re - ns * im;
            im = co * im + ns * re;
            re = next_re;
            float power = __fmaf_rn(r3, r3, i3 * i3);
            current = __fmaf_rn(weight[t], power, current);
            pending = __fmaf_rn(complement[t], power, pending);
        }
        output[(lane * frames + f) * 128 + k] =
            count == 564 ? current : current + pending;
        current = pending;
        pending = 0;
        float scale = gain[k] / sqrtf(re * re + im * im);
        re *= scale;
        im *= scale;
    }
}
"""

# The transpose of resonate, one thread per waveform, backward in time. The
# second accumulator feeds only the recurrence, so its own cotangent is zero.
_RESONATE_ADJOINT = r"""
extern "C" __global__ void resonate_adjoint(
    const float* grad, float* excitation, const float* feedback, int samples, int lanes
) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    float m0 = feedback[0], m1 = feedback[1];
    float x = 0, y = 0;
    for (int t = samples - 1; t >= 0; --t) {
        int index = t * lanes + lane;
        float adjoint = grad[index] + x + y;
        excitation[index] = adjoint;
        x = m0 * adjoint;
        y += m1 * adjoint;
    }
}
"""

# The transpose of bank, laid out like bank. It needs the injecting phase and
# the third stage at every sample. We keep the state at each frame start, then
# take the frames in reverse and replay each one into a single-frame tape.
# The backward half repeats the operations of _filterbank._adjoint in order.
_BANK_ADJOINT = r"""
struct State { float re, im, r1, i1, r2, i2, r3, i3; };

__device__ __forceinline__ void advance(State& s, float sample, float a, float co, float ns) {
    // Keep these operations identical to bank.
    float dr = s.r1 * a, di = s.i1 * a;
    s.r2 = __fmaf_rn(s.r2, a, dr);
    s.i2 = __fmaf_rn(s.i2, a, di);
    s.r3 = __fmaf_rn(s.r3, a, s.r2);
    s.i3 = __fmaf_rn(s.i3, a, s.i2);
    s.r1 = __fmaf_rn(s.re, sample, dr);
    s.i1 = __fmaf_rn(s.im, sample, di);
    float next_re = co * s.re - ns * s.im;
    s.im = co * s.im + ns * s.re;
    s.re = next_re;
}

extern "C" __global__ void bank_adjoint(
    const float* drive, const float* grad, float* output, State* starts, float4* tape,
    const float* decay, const float* gain, const float* cosine, const float* negative_sine,
    const float* weight, const float* complement, int samples, int lanes
) {
    __shared__ float terms[128];
    int lane = blockIdx.x, k = threadIdx.x;
    float a = decay[k], co = cosine[k], ns = negative_sine[k];
    int frames = (samples + 563) / 564;
    State s = {gain[k], 0, 0, 0, 0, 0, 0, 0};
    for (int f = 0; f < frames; ++f) {
        starts[(lane * frames + f) * 128 + k] = s;
        if (f == frames - 1) break;
        for (int t = 0; t < 564; ++t)
            advance(s, drive[(f * 564 + t) * lanes + lane], a, co, ns);
        float scale = gain[k] / sqrtf(s.re * s.re + s.im * s.im);
        s.re *= scale;
        s.im *= scale;
    }
    float r1 = 0, i1 = 0, r2 = 0, i2 = 0, r3 = 0, i3 = 0;
    for (int f = frames - 1; f >= 0; --f) {
        int count = min(564, samples - f * 564);
        s = starts[(lane * frames + f) * 128 + k];
        for (int t = 0; t < count; ++t) {
            float re = s.re, im = s.im;
            advance(s, drive[(f * 564 + t) * lanes + lane], a, co, ns);
            tape[(lane * 564 + t) * 128 + k] = make_float4(re, im, s.r3, s.i3);
        }
        const float* own = grad + (lane * frames + f) * 128 + k;
        // A final partial frame absorbs its own complement. A full one drops it.
        float current = own[0], next = f + 1 < frames ? own[128] : count < 564 ? current : 0.0f;
        for (int t = count - 1; t >= 0; --t) {
            float4 v = tape[(lane * 564 + t) * 128 + k];
            float energy = weight[t] * current + complement[t] * next;
            r3 = 2 * v.z * energy + r3;
            i3 = 2 * v.w * energy + i3;
            r2 = r3 + r2;
            i2 = i3 + i2;
            terms[k] = r1 * v.x + i1 * v.y;
            r1 = (r2 + r1) * a;
            i1 = (i2 + i1) * a;
            r2 *= a; i2 *= a; r3 *= a; i3 *= a;
            // Sum the bands pairwise in shared memory.
            __syncthreads();
            for (int half = 64; half; half /= 2) {
                if (k < half) terms[k] += terms[k + half];
                __syncthreads();
            }
            if (k == 0) output[(f * 564 + t) * lanes + lane] = terms[0];
            __syncthreads();
        }
    }
}
"""


_UNAVAILABLE = "cuda_fused requires compatible CUDA bindings, NVRTC and PyTorch"
_NO_PATHFINDER = f"{_UNAVAILABLE}; could not import cuda.pathfinder"
# Ordinary installations lack these, so automatic dispatch neither warns nor caches them.
_SILENT_REASONS = (_UNAVAILABLE, _NO_PATHFINDER)
_STRICT_ENV = "TORCHZIMTOHRLI_STRICT_CUDA_FUSED"
_NVRTC_ERROR_OUT_OF_MEMORY = 1
_GRAPH_CAPTURE_UNSUPPORTED = (
    "torchzimtohrli does not support CUDA graph capture; "
    "run eagerly outside graph capture"
)


class _KernelLoadError(RuntimeError):
    """Non-OOM NVRTC compile or CUDA module load failure for cuda_fused."""


class _NvrtcOutOfMemoryError(RuntimeError):
    """Transient NVRTC_ERROR_OUT_OF_MEMORY; must propagate without caching fallback."""


def _is_oom_error(exc: BaseException) -> bool:
    return (
        isinstance(
            exc,
            (MemoryError, torch.OutOfMemoryError, torch.cuda.OutOfMemoryError, _NvrtcOutOfMemoryError),
        )
        or "out of memory" in str(exc).lower()
    )


def _strict_cuda_fused() -> bool:
    """Return True when automatic CUDA dispatch must fail closed on fused-kernel errors."""
    return os.environ.get(_STRICT_ENV, "").strip().lower() in ("1", "true", "yes")


def _format_version(version: tuple[int, int] | None) -> str:
    return f"{version[0]}.{version[1]}" if version is not None else "unknown"


def _unsupported_arch_reason(
    arch: str,
    driver_version: tuple[int, int] | None,
    nvrtc_version: tuple[int, int],
) -> str:
    return (
        f"cuda_fused GPU architecture {arch} is not supported by NVRTC "
        f"{_format_version(nvrtc_version)} (CUDA driver {_format_version(driver_version)}); "
        f"update CUDA/NVRTC or pass backend='torch'"
    )


def _checked(result):
    status, *values = result
    if status != 0:
        if int(status) == _NVRTC_ERROR_OUT_OF_MEMORY:
            raise _NvrtcOutOfMemoryError(f"cuda_fused NVRTC returned {status} (out of memory)")
        raise RuntimeError(f"cuda_fused NVRTC returned {status}")
    if not values:
        return None
    return values[0] if len(values) == 1 else tuple(values)


def _normalize_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _decode_cuda_version(version: int) -> tuple[int, int] | None:
    # A value outside CUDA's 1000 * major + 10 * minor encoding is unreadable.
    if not 0 < version < 100_000:
        return None
    return version // 1000, (version % 1000) // 10


def _nvrtc_version(nvrtc) -> tuple[int, int]:
    try:
        major, minor = _checked(nvrtc.nvrtcVersion())
        return int(major), int(minor)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"cuda_fused could not read the NVRTC version: {exc}") from exc


def _driver_cuda_version() -> tuple[int, int] | None:
    """Return the host CUDA driver version as (major, minor), or None if unavailable."""
    missing: tuple[type[BaseException], ...] = (ImportError, OSError, RuntimeError)
    try:
        from cuda.pathfinder import DynamicLibNotFoundError
    except (ImportError, OSError):
        pass
    else:
        if isinstance(DynamicLibNotFoundError, type) and issubclass(
            DynamicLibNotFoundError, BaseException
        ):
            missing = (*missing, DynamicLibNotFoundError)
    try:
        from cuda.bindings import driver
    except missing as exc:
        if _is_oom_error(exc):
            raise
        driver = None
    if driver is not None:
        query = getattr(driver, "cuDriverGetVersion", None)
        if callable(query):
            try:
                status, version = query()
                if status == 0:
                    return _decode_cuda_version(int(version))
            except (*missing, TypeError, ValueError) as exc:
                if _is_oom_error(exc):
                    raise
    try:
        lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        raw = ctypes.c_int()
        status = lib.cuDriverGetVersion(ctypes.byref(raw))
    except (OSError, AttributeError):
        return None
    if status != 0:
        return None
    return _decode_cuda_version(raw.value)


def _supports_cubin(nvrtc) -> bool:
    return callable(getattr(nvrtc, "nvrtcGetCUBINSize", None)) and callable(
        getattr(nvrtc, "nvrtcGetCUBIN", None)
    )


def _supports_ptx(nvrtc) -> bool:
    return callable(getattr(nvrtc, "nvrtcGetPTXSize", None)) and callable(
        getattr(nvrtc, "nvrtcGetPTX", None)
    )


def _version_incompatibility(
    driver_version: tuple[int, int] | None,
    nvrtc_version: tuple[int, int],
    *,
    use_cubin: bool,
    arch: str | None = None,
) -> str | None:
    arch_note = f" on {arch}" if arch else ""
    if driver_version is None:
        return (
            f"cuda_fused could not determine the host CUDA driver version "
            f"(NVRTC {_format_version(nvrtc_version)}{arch_note}); "
            f"update or verify the NVIDIA driver, or pass backend='torch'"
        )
    d_maj, d_min = driver_version
    n_maj, n_min = nvrtc_version
    if use_cubin:
        if d_maj < n_maj:
            return (
                f"cuda_fused CUDA driver version {d_maj}.{d_min} is incompatible with "
                f"NVRTC {n_maj}.{n_min} for SASS/CUBIN compilation{arch_note}; update the NVIDIA "
                f"driver to CUDA {n_maj}.x or newer, or pass backend='torch'"
            )
    elif driver_version < nvrtc_version:
        return (
            f"cuda_fused CUDA driver version {d_maj}.{d_min} is older than "
            f"NVRTC {n_maj}.{n_min} and cannot JIT-compile PTX{arch_note}; use SASS/CUBIN "
            f"compilation, update the NVIDIA driver to CUDA {n_maj}.{n_min} or "
            f"newer, or pass backend='torch'"
        )
    return None


def _require_supported_target(
    nvrtc,
    capability: tuple[int, int],
    driver_version: tuple[int, int] | None,
    nvrtc_version: tuple[int, int],
    *,
    use_cubin: bool,
) -> None:
    """Apply the same driver and architecture checks to discovery and compilation."""
    major, minor = capability
    arch = f"sm_{major}{minor}"
    reason = _version_incompatibility(driver_version, nvrtc_version, use_cubin=use_cubin, arch=arch)
    if reason is not None:
        raise _KernelLoadError(reason)
    if not callable(getattr(nvrtc, "nvrtcGetSupportedArchs", None)):
        raise _KernelLoadError(
            f"cuda_fused cannot verify {arch} with NVRTC {_format_version(nvrtc_version)} "
            f"(CUDA driver {_format_version(driver_version)}). "
            "Install bindings with nvrtcGetSupportedArchs or pass backend='torch'"
        )
    if 10 * major + minor not in _checked(nvrtc.nvrtcGetSupportedArchs()):
        raise _KernelLoadError(_unsupported_arch_reason(arch, driver_version, nvrtc_version))


def _unavailable_reason(device: torch.device) -> str | None:
    """Return None when cuda_fused can compile and load for device, else a reason."""
    if torch.version.cuda is None or device.type != "cuda":
        return _UNAVAILABLE
    if device.index is None:
        if not torch.cuda.is_available():
            return _UNAVAILABLE
        device = _normalize_device(device)
    cached_failure = _load_failure_cache.get(device)
    if cached_failure is not None:
        return cached_failure
    try:
        from cuda.pathfinder import DynamicLibNotFoundError
    except (ImportError, OSError):
        return _NO_PATHFINDER
    try:
        from cuda.bindings import nvrtc
        from torch.cuda._utils import _cuda_load_module

        required = (
            "nvrtcVersion", "nvrtcCreateProgram",
            "nvrtcCompileProgram", "nvrtcDestroyProgram",
        )
        has_cubin = _supports_cubin(nvrtc)
        has_ptx = _supports_ptx(nvrtc)
        if (
            not callable(_cuda_load_module)
            or any(not callable(getattr(nvrtc, name, None)) for name in required)
            or not (has_cubin or has_ptx)
        ):
            return _UNAVAILABLE
        # The binding can defer loading the shared library to its first call.
        _require_supported_target(
            nvrtc, torch.cuda.get_device_capability(device), _driver_cuda_version(),
            _nvrtc_version(nvrtc), use_cubin=has_cubin,
        )
    except _KernelLoadError as exc:
        return str(exc)
    except (ImportError, OSError, DynamicLibNotFoundError):
        return _UNAVAILABLE
    except RuntimeError as exc:
        if _is_oom_error(exc):
            raise
        # Automatic dispatch warns and falls back. An explicit request raises this reason.
        return f"cuda_fused could not check the CUDA device, driver and NVRTC ({exc})"
    return None


# Hand the reason from a probe to the cache on the same thread. A second query
# might succeed and lose it. The uncached probe leaves every cache unchanged.
_probe_result = threading.local()


def _probe_available(device: torch.device) -> bool:
    """Check compiler and launcher availability without compiling a kernel."""
    reason = _unavailable_reason(device)
    _probe_result.reason = reason
    return reason is None


class _CacheInfo(NamedTuple):
    hits: int
    misses: int
    maxsize: int | None
    currsize: int


_available_cache: dict[torch.device, bool] = {}
_load_failure_cache: dict[torch.device, str] = {}
_fallback_warned: set[torch.device] = set()
_available_locks_guard = threading.Lock()
_available_locks: dict[torch.device, threading.Lock] = {}
_available_hits = 0
_available_misses = 0


def _record_load_failure(device: torch.device, reason: str) -> None:
    normalized = _normalize_device(device)
    with _available_locks_guard:
        _load_failure_cache[normalized] = reason
        _available_cache[normalized] = False


def _warn_fallback_once(device: torch.device, reason: str) -> None:
    normalized = _normalize_device(device)
    with _available_locks_guard:
        if normalized in _fallback_warned:
            return
        _fallback_warned.add(normalized)
    warnings.warn(
        f"{reason}; falling back to eager PyTorch CUDA backend. "
        f"Set {_STRICT_ENV}=1 to raise instead of falling back.",
        UserWarning,
        stacklevel=3,
    )


def _available_key_lock(device: torch.device) -> threading.Lock:
    lock = _available_locks.get(device)
    if lock is not None:
        return lock
    with _available_locks_guard:
        return _available_locks.setdefault(device, threading.Lock())


def _available_cache_clear() -> None:
    global _available_hits, _available_misses
    with _available_locks_guard:
        _available_cache.clear()
        _load_failure_cache.clear()
        _fallback_warned.clear()
        _available_hits = 0
        _available_misses = 0


def _available_cache_info() -> _CacheInfo:
    with _available_locks_guard:
        return _CacheInfo(_available_hits, _available_misses, None, len(_available_cache))


def _available_cached(device: torch.device) -> bool:
    global _available_hits, _available_misses
    cached = _available_cache.get(device)
    if cached is not None:
        with _available_locks_guard:
            _available_hits += 1
        return cached
    with _available_key_lock(device):
        cached = _available_cache.get(device)
        if cached is not None:
            with _available_locks_guard:
                _available_hits += 1
            return cached
        _probe_result.reason = None
        result = _probe_available(device)
        reason = _probe_result.reason
        with _available_locks_guard:
            if not result and reason is not None and reason not in _SILENT_REASONS:
                _load_failure_cache[device] = reason
            _available_cache[device] = result
            _available_misses += 1
        return result


@wraps(_probe_available)
def available(device: torch.device) -> bool:
    """Check compiler and launcher availability without compiling a kernel."""
    if torch.version.cuda is None or device.type != "cuda":
        return False
    if device.index is None:
        if not torch.cuda.is_available():
            return False
        device = _normalize_device(device)
    return _available_cached(device)


available.cache_clear = _available_cache_clear
available.cache_info = _available_cache_info


def _compile(nvrtc, program, flags):
    status, = nvrtc.nvrtcCompileProgram(program, len(flags), flags)
    if status == 0:
        return
    if int(status) == _NVRTC_ERROR_OUT_OF_MEMORY:
        raise _NvrtcOutOfMemoryError(f"cuda_fused NVRTC returned {status} (out of memory)")
    failure = f"cuda_fused NVRTC returned {status}"
    try:
        size = _checked(nvrtc.nvrtcGetProgramLogSize(program))
        # NVRTC writes the whole log, including NUL, with no capacity argument.
        # Never pass a truncated buffer or allocate an unbounded diagnostic.
        if 0 < size <= 65_536:
            log = bytearray(size)
            _checked(nvrtc.nvrtcGetProgramLog(program, log))
            text = log.partition(b"\0")[0][:2048].decode("utf-8", errors="replace")
            detail = "".join(c if c.isprintable() else " " for c in text).strip()
        else:
            detail = "compiler log omitted (invalid or excessive size)"
    except _NvrtcOutOfMemoryError:
        raise
    except (AttributeError, OSError, RuntimeError) as error:
        raise RuntimeError(f"{failure} (compiler log unavailable)") from error
    raise RuntimeError(f"{failure}: {detail or 'empty compiler log'}")


def needs_grad(pcm: Tensor) -> bool:
    return _needs_grad(pcm)


def _bind_context(device: torch.device) -> None:
    """Bind the device's primary CUDA context to the calling thread.

    cuModuleLoadData needs it on a fresh OS thread.
    """
    if (
        torch.cuda.is_available()
        and device.index is not None
        and 0 <= device.index < torch.cuda.device_count()
    ):
        torch.cuda.Event().record(torch.cuda.current_stream(device))


def _has_memory(tensor: Tensor) -> bool:
    """Whether a kernel can read this tensor. We ask the storage, because a view adds its offset."""
    try:
        return tensor.untyped_storage().data_ptr() != 0
    except RuntimeError:  # Wrappers refuse to give an address.
        return False


def _checked_launch(kernel):
    """Refuse a null pointer. A kernel that reads one ends all CUDA work in the process."""

    @wraps(kernel, assigned=())
    def launch(*, args, **grid):
        # An empty tensor has no memory either, but no call site passes one.
        for value in args:
            if isinstance(value, Tensor) and not _has_memory(value):
                raise RuntimeError(
                    "a cuda_fused kernel cannot read a tensor without memory of its own, such as one made "
                    "inside torch.func.functionalize or a wrapper subclass; use backend='torch'"
                )
        return kernel(args=args, **grid)

    return launch


def _compile_kernels(
    device: torch.device, *, walk: bool = False, gradient: bool = False, nsim: bool = False
):
    # The CUDA wheel supplies NVRTC. These kernels need no CUDA toolkit
    # headers, filesystem lookup, external compiler or build directory.
    from cuda.bindings import nvrtc
    from torch.cuda._utils import _cuda_load_module

    use_cubin = _supports_cubin(nvrtc)
    if not use_cubin and not _supports_ptx(nvrtc):
        raise RuntimeError(_UNAVAILABLE)

    device = _normalize_device(device)
    nvrtc_ver = _nvrtc_version(nvrtc)
    driver_ver = _driver_cuda_version()
    with torch.cuda.device(device):
        major, minor = torch.cuda.get_device_capability(device)
        arch = f"sm_{major}{minor}"
        _require_supported_target(
            nvrtc, (major, minor), driver_ver, nvrtc_ver, use_cubin=use_cubin,
        )
        if nsim:
            from ._nsim import _REPEAT_SOURCE, _SUM_SOURCE

            source, filename = _SUM_SOURCE + _REPEAT_SOURCE, b"nsim.cu"
            names = ["trailing_sum", "repeat_sum"]
        elif walk:
            from ._alignment import _GRID_SOURCE, _WALK_SOURCE

            source, filename = _WALK_SOURCE + _GRID_SOURCE, b"walk.cu"
            names = ["walk", "local_grid"]
        elif gradient:
            source, filename = _RESONATE_ADJOINT + _BANK_ADJOINT, b"gradient.cu"
            names = ["resonate_adjoint", "bank_adjoint"]
        else:
            source, filename = _FIR + _RESONATE + _BANK, b"frontend.cu"
            names = ["fir", "resonate", "bank"]
        try:
            program = _checked(nvrtc.nvrtcCreateProgram(source.encode(), filename, 0, [], []))
            try:
                # Prefer device SASS (CUBIN) so hosts whose driver is older than
                # NVRTC within the same CUDA major release need no PTX JIT step.
                # Keep the FIR and phase products separate. Other FMAs are explicit.
                target_arch = arch if use_cubin else f"compute_{major}{minor}"
                flags = [f"--gpu-architecture={target_arch}".encode(), b"--fmad=false"]
                _compile(nvrtc, program, flags)
                if use_cubin:
                    size = _checked(nvrtc.nvrtcGetCUBINSize(program))
                    if size <= 0:
                        raise RuntimeError("cuda_fused NVRTC produced an empty CUBIN")
                    binary = bytearray(size)
                    _checked(nvrtc.nvrtcGetCUBIN(program, binary))
                else:
                    size = _checked(nvrtc.nvrtcGetPTXSize(program))
                    if size <= 0:
                        raise RuntimeError("cuda_fused NVRTC produced empty PTX")
                    binary = bytearray(size)
                    _checked(nvrtc.nvrtcGetPTX(program, binary))
            finally:
                _checked(nvrtc.nvrtcDestroyProgram(program))
        except (RuntimeError, OSError) as exc:
            if isinstance(exc, _KernelLoadError) or _is_oom_error(exc):
                raise
            raise _KernelLoadError(
                f"cuda_fused failed to compile or load kernels for {arch} "
                f"(CUDA driver {_format_version(driver_ver)}, "
                f"NVRTC {_format_version(nvrtc_ver)}): {exc}"
            ) from exc

        _bind_context(device)
        try:
            module = _cuda_load_module(bytes(binary), names)
            return tuple(_checked_launch(module[name]) for name in names)
        except (RuntimeError, OSError) as exc:
            if isinstance(exc, _KernelLoadError) or _is_oom_error(exc):
                raise
            raise _KernelLoadError(
                f"cuda_fused failed to compile or load kernels for {arch} "
                f"(CUDA driver {_format_version(driver_ver)}, "
                f"NVRTC {_format_version(nvrtc_ver)}): {exc}"
            ) from exc


def _check_not_capturing(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(_GRAPH_CAPTURE_UNSUPPORTED)


# Lock invariants for the kernel cache:
# - A key is (device, walk flag, "gradient" or "nsim"). Its lock is not reentrant and is
#   held across _compile_kernels, so nothing under it may call _kernels for the
#   same key.
# - _kernel_hits and _kernel_misses change only under _kernel_locks_guard, so
#   no update is lost on free-threaded Python.
# - A key lock may be held while taking a guard. No code takes a key lock while
#   holding a guard, or holds both guards at once.
_kernel_cache: dict[tuple[torch.device, bool | str], tuple] = {}
_kernel_locks_guard = threading.Lock()
_kernel_locks: dict[tuple[torch.device, bool | str], threading.Lock] = {}
_kernel_hits = 0
_kernel_misses = 0


def _key_lock(key: tuple[torch.device, bool | str]) -> threading.Lock:
    lock = _kernel_locks.get(key)
    if lock is not None:
        return lock
    with _kernel_locks_guard:
        return _kernel_locks.setdefault(key, threading.Lock())


def _kernels_cache_clear() -> None:
    global _kernel_hits, _kernel_misses
    with _kernel_locks_guard:
        _kernel_cache.clear()
        _kernel_hits = 0
        _kernel_misses = 0
    with _available_locks_guard:
        for device in _load_failure_cache:
            _available_cache.pop(device, None)
        _load_failure_cache.clear()
        _fallback_warned.clear()


def _kernels_cache_info() -> _CacheInfo:
    with _kernel_locks_guard:
        return _CacheInfo(_kernel_hits, _kernel_misses, None, len(_kernel_cache))


@wraps(_compile_kernels)
def _kernels(device: torch.device, *, walk: bool = False, gradient: bool = False, nsim: bool = False):
    global _kernel_hits, _kernel_misses
    normalized = _normalize_device(device)
    key = (normalized, "nsim" if nsim else "gradient" if gradient else bool(walk))
    cached = _kernel_cache.get(key)
    if cached is not None:
        with _kernel_locks_guard:
            _kernel_hits += 1
        return cached
    failed = _load_failure_cache.get(normalized)
    if failed is not None:
        raise _KernelLoadError(failed)
    with _key_lock(key):
        cached = _kernel_cache.get(key)
        if cached is not None:
            with _kernel_locks_guard:
                _kernel_hits += 1
            return cached
        failed = _load_failure_cache.get(normalized)
        if failed is not None:
            raise _KernelLoadError(failed)
        try:
            # Tests replace the compiler with stubs that take only walk.
            options = (
                {"nsim": True} if nsim else {"gradient": True} if gradient else {"walk": bool(walk)}
            )
            compiled = _compile_kernels(normalized, **options)
        except _KernelLoadError as exc:
            # Publish the failure before releasing the per-key lock so waiting
            # threads reuse the cached failure instead of repeating compilation.
            _record_load_failure(normalized, str(exc))
            raise
        with _kernel_locks_guard:
            _kernel_cache[key] = compiled
            _kernel_misses += 1
        return compiled


_kernels.cache_clear = _kernels_cache_clear
_kernels.cache_info = _kernels_cache_info


def frontend(pcm: Tensor) -> tuple[Tensor, Tensor]:
    """Return [lanes, samples] drive and [lanes, frames, 128] energy."""
    if not pcm.is_cuda:
        raise ValueError("cuda_fused requires CUDA waveforms")
    if needs_grad(pcm):
        raise RuntimeError("cuda_fused cannot track gradients or forward-mode tangents")
    if _is_functorch_wrapped(pcm):
        raise RuntimeError(
            "cuda_fused cannot run inside torch.func transforms; use backend='auto' or 'torch', "
            "or compute a constant score before the transform"
        )
    if pcm.ndim != 2 or pcm.dtype != torch.float32 or not pcm.is_contiguous():
        raise ValueError("cuda_fused requires contiguous float32 lanes")
    lanes, samples = pcm.shape
    # Both sides are packed together. Bound every kernel offset to signed int32.
    if lanes == 0 or lanes % 2 or samples == 0:
        raise ValueError("cuda_fused requires nonempty pairs of waveforms")
    check_extent(lanes // 2, samples)
    if not available(pcm.device):
        reason = _unavailable_reason(pcm.device)
        if reason is not None and reason not in _SILENT_REASONS:
            raise _KernelLoadError(reason)
        raise RuntimeError(reason or _UNAVAILABLE)
    with torch.cuda.device(pcm.device):
        _check_not_capturing(pcm.device)
        pcm = pcm.resolve_neg()
        taps = pcm.new_tensor((_resonator._RESONATOR, _resonator._LINEAR))
        feedback = pcm.new_tensor((_resonator._MUL0, _resonator._MUL1))
        coeff = _filterbank._coefficients(pcm.device)
        if taps.shape != (2, 32) or _filterbank._BLOCK != 564:
            raise RuntimeError("cuda_fused requires the 32-tap, 564-sample profile")
        for value, length in zip((feedback, *coeff), (2, 128, 128, 128, 128, 564, 564), strict=True):
            if (
                value.shape != (length,)
                or not value.is_contiguous()
                or value.dtype != pcm.dtype
                or value.device != pcm.device
            ):
                raise RuntimeError("unexpected cuda_fused coefficient layout")

        fir, resonate, bank = _kernels(pcm.device)
        filtered = pcm.new_empty(2, lanes, samples)
        fir(
            grid=((pcm.numel() + 127) // 128, 1, 1), block=(128, 1, 1),
            args=[pcm, taps, filtered, samples, lanes],
        )
        packed = filtered.transpose(1, 2).contiguous()
        del filtered
        drive = pcm.new_empty(samples, lanes)
        resonate(
            grid=((lanes + 31) // 32, 1, 1), block=(32, 1, 1),
            args=[packed, drive, feedback, samples, lanes],
        )
        del packed
        energy = pcm.new_empty(lanes, (samples + 563) // 564, 128)
        bank(
            grid=(lanes, 1, 1), block=(128, 1, 1),
            args=[drive, energy, *coeff, samples, lanes],
        )
        return drive.T, energy


# is_grads_batched=True uses PyTorch's older vmap, which no transform check sees.
# Without this private helper every backward pass uses the recorded operations.
_is_legacy_batched = getattr(torch._C._functorch, "is_legacy_batchedtensor", lambda _: True)


def _plain_cotangent(grad: Tensor) -> bool:
    """Whether a kernel can read this cotangent and needs to track nothing."""
    return (
        not _is_legacy_batched(grad)
        and torch.autograd.forward_ad.unpack_dual(grad).tangent is None
    )


def reverse_only(pcm: Tensor) -> bool:
    """Whether first-order reverse mode is the only derivative of this call.

    Forward-mode duals, torch.func transforms and saved-tensor hooks, such as a
    checkpoint's, keep the recorded operations. See _resonator._plain_reverse.
    """
    return (
        torch.is_grad_enabled()
        and pcm.requires_grad
        and not _resonator._saved_tensors_hooks_active()
        and not _resonator._transforms_active()
        and torch.autograd.forward_ad.unpack_dual(pcm).tangent is None
    )


@torch.no_grad()
def _frontend_adjoint(drive: Tensor, grad_drive: Tensor, grad_energy: Tensor) -> Tensor:
    """Map cotangents of frontend's two outputs to its [lanes, samples] waveforms."""
    lanes, samples = drive.shape
    frames = grad_energy.shape[1]
    with torch.cuda.device(drive.device):
        resonate_adjoint, bank_adjoint = _kernels(drive.device, gradient=True)
        feedback = drive.new_tensor((_resonator._MUL0, _resonator._MUL1))
        coeff = _filterbank._coefficients(drive.device)
        total = drive.new_empty(samples, lanes)
        bank_adjoint(
            grid=(lanes, 1, 1), block=(128, 1, 1),
            args=[
                # A kernel reads memory and misses a lazy negation mark.
                drive.T.contiguous(), grad_energy.resolve_neg().contiguous(), total,
                drive.new_empty(lanes, frames, 128, 8), drive.new_empty(lanes, _filterbank._BLOCK, 128, 4),
                *coeff, samples, lanes,
            ],
        )
        total += grad_drive.T
        excitation = torch.empty_like(total)
        resonate_adjoint(
            grid=((lanes + 31) // 32, 1, 1), block=(32, 1, 1),
            args=[total, excitation, feedback, samples, lanes],
        )
        # Each FIR looks ahead, so its transpose looks back with reversed taps.
        pcm = torch.zeros_like(drive)
        for grad, taps in ((excitation, _resonator._RESONATOR), (total, _resonator._LINEAR)):
            past = torch.nn.functional.pad(grad.T, (_resonator._LOOKAHEAD, 0))
            windows = past.unfold(1, _resonator._LOOKAHEAD + 1, 1)
            pcm += _resonator._dot32(windows, drive.new_tensor(taps[::-1]))
        return pcm


class _Frontend(torch.autograd.Function):
    """Run frontend as one graph node with a hand-derived adjoint."""

    @staticmethod
    def forward(ctx, pcm):
        signal, energy = frontend(pcm)
        ctx.save_for_backward(pcm, signal)
        return signal, energy

    @staticmethod
    @_compiler_disable
    @_outside_functionalize
    def backward(ctx, grad_signal, grad_energy):
        pcm, signal = ctx.saved_tensors
        create_graph = torch.is_grad_enabled()
        if (
            not create_graph
            and not _resonator._transforms_active()
            and _plain_cotangent(grad_signal)
            and _plain_cotangent(grad_energy)
        ):
            return _frontend_adjoint(signal, grad_signal, grad_energy)
        # create_graph=True, a batched cotangent or a tangent: a kernel cannot
        # follow these, so differentiate the recorded operations instead.
        check_recorded(pcm.numel() // 2)  # The lanes hold both inputs.
        with torch.enable_grad():
            drive = _resonator.drive(pcm)
            (result,) = torch.autograd.grad(
                (drive, _filterbank.frame_energy(drive)), pcm, (grad_signal, grad_energy),
                create_graph=create_graph,
            )
        return result


def differentiable_frontend(pcm: Tensor) -> tuple[Tensor, Tensor]:
    """Return frontend's two outputs, connected to first-order reverse mode."""
    # Load the gradient kernels now, while the caller can still fall back.
    _kernels(pcm.device, gradient=True)
    return _Frontend.apply(pcm)
