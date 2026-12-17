"""Check optional CUDA discovery separately from compilation and launch faults."""

from contextlib import nullcontext
import ctypes
import sys
from types import SimpleNamespace

import pytest
import torch

from torchzimtohrli import _cuda_fused as fused
from torchzimtohrli import _resonator
from torchzimtohrli.functional import zimtohrli

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def _raising(error):
    def fail(*args, **kwargs):
        raise error

    return fail


def _fake_nvrtc(*, version=(13, 2), archs=(89, 90), with_cubin=True, payload=b"\x7fELF\x00cubin"):
    calls = []

    def create_program(source, filename, num_headers, headers, names):
        calls.append(("create", filename))
        return (0, "program")

    def compile_program(program, count, flags):
        assert count == len(flags)
        calls.append(("compile", list(flags)))
        return (0,)

    def write_payload(tag):
        def size(program):
            calls.append((f"{tag}_size",))
            return (0, len(payload))

        def read(program, buffer):
            assert len(buffer) == len(payload)
            buffer[:] = payload
            calls.append((tag,))
            return (0,)

        return size, read

    attrs = {
        "nvrtcVersion": lambda: (0, *version),
        "nvrtcGetSupportedArchs": lambda: (0, list(archs)),
        "nvrtcCreateProgram": create_program,
        "nvrtcCompileProgram": compile_program,
        "nvrtcDestroyProgram": lambda program: (0,),
    }
    if with_cubin:
        size_fn, read_fn = write_payload("cubin")
        attrs["nvrtcGetCUBINSize"] = size_fn
        attrs["nvrtcGetCUBIN"] = read_fn
        attrs["nvrtcGetPTXSize"] = pytest.fail
        attrs["nvrtcGetPTX"] = pytest.fail
    else:
        size_fn, read_fn = write_payload("ptx")
        attrs["nvrtcGetPTXSize"] = size_fn
        attrs["nvrtcGetPTX"] = read_fn
    return SimpleNamespace(**attrs), calls


def test_optional_compiler_probe_distinguishes_missing_libraries_from_errors(monkeypatch):
    # CPU CI has no CUDA binding. Simulate a library that opens on first use.
    class MissingLibrary(RuntimeError):
        pass

    probe = fused.available.__wrapped__  # Keep the real per-device cache intact.
    device = torch.device("cuda:0")
    nvrtc = SimpleNamespace(
        nvrtcVersion=lambda: (0, 13, 2),
        nvrtcGetSupportedArchs=lambda: (0, [89]),
        nvrtcCreateProgram=pytest.fail, nvrtcCompileProgram=pytest.fail,
        nvrtcGetCUBINSize=pytest.fail, nvrtcGetCUBIN=pytest.fail,
        nvrtcGetPTXSize=pytest.fail, nvrtcGetPTX=pytest.fail, nvrtcDestroyProgram=pytest.fail,
    )
    driver = SimpleNamespace(cuDriverGetVersion=lambda: (0, 13000))
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    pathfinder = SimpleNamespace(DynamicLibNotFoundError=MissingLibrary)
    loader = SimpleNamespace(_cuda_load_module=pytest.fail)
    monkeypatch.setitem(sys.modules, "cuda.pathfinder", pathfinder)
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc, driver=driver))
    monkeypatch.setitem(sys.modules, "torch.cuda._utils", loader)
    assert probe(device)
    for module in ("cuda.pathfinder", "cuda.bindings", "torch.cuda._utils"):
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, module, None)
            assert not probe(device)
    for attr in ("nvrtcVersion", "nvrtcCompileProgram"):
        with monkeypatch.context() as patch:
            patch.delattr(nvrtc, attr)
            assert not probe(device)
    with monkeypatch.context() as patch:
        for attr in ("nvrtcGetCUBINSize", "nvrtcGetCUBIN", "nvrtcGetPTXSize", "nvrtcGetPTX"):
            patch.delattr(nvrtc, attr)
        assert not probe(device)
    with monkeypatch.context() as patch:
        patch.setattr(loader, "_cuda_load_module", None)
        assert not probe(device)
    with monkeypatch.context() as patch:
        for error in (OSError("libnvrtc.so"), MissingLibrary("nvrtc")):
            patch.setattr(nvrtc, "nvrtcGetSupportedArchs", _raising(error))
            assert not probe(device)
        patch.setattr(nvrtc, "nvrtcGetSupportedArchs", lambda: (6, []))
        with pytest.raises(RuntimeError, match="NVRTC returned 6"):
            probe(device)
        patch.setattr(nvrtc, "nvrtcGetSupportedArchs", _raising(RuntimeError("driver fault")))
        with pytest.raises(RuntimeError, match="driver fault"):
            probe(device)
    assert probe(device)


def test_driver_cuda_version_prefers_bindings_and_falls_back_to_ctypes(monkeypatch):
    driver = SimpleNamespace(cuDriverGetVersion=lambda: (0, 13000))
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=driver))
    assert fused._driver_cuda_version() == (13, 0)

    driver.cuDriverGetVersion = lambda: (0, 13020)
    assert fused._driver_cuda_version() == (13, 2)

    # Without cuda.bindings.driver, fall back to libcuda via ctypes.
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace())

    class FakeLib:
        def cuDriverGetVersion(self, out):
            ctypes.cast(out, ctypes.POINTER(ctypes.c_int)).contents.value = 12080
            return 0

    monkeypatch.setattr(ctypes, "CDLL", lambda name: FakeLib())
    assert fused._driver_cuda_version() == (12, 8)

    monkeypatch.setattr(ctypes, "CDLL", _raising(OSError("missing libcuda")))
    assert fused._driver_cuda_version() is None


@pytest.mark.parametrize("walk,expected_file,expected_names", [
    (False, b"frontend.cu", ["fir", "resonate", "bank"]),
    (True, b"walk.cu", ["walk"]),
])
def test_kernels_compile_sass_cubin_even_with_older_minor_driver(
    monkeypatch, walk, expected_file, expected_names
):
    device = torch.device("cuda:0")
    payload = b"\x7fELF\x02\x01\x01\x00cubin-bytes"
    nvrtc, calls = _fake_nvrtc(version=(13, 2), archs=(90,), with_cubin=True, payload=payload)
    driver = SimpleNamespace(cuDriverGetVersion=lambda: (0, 13000))  # driver 580 (CUDA 13.0)
    loaded = []

    def load_module(binary, names):
        loaded.append((binary, list(names)))
        return {name: f"kernel:{name}" for name in names}

    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    monkeypatch.setitem(sys.modules, "cuda.pathfinder", SimpleNamespace(DynamicLibNotFoundError=OSError))
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc, driver=driver))
    monkeypatch.setitem(sys.modules, "torch.cuda._utils", SimpleNamespace(_cuda_load_module=load_module))

    assert fused.available.__wrapped__(device)
    kernels = fused._kernels.__wrapped__(device, walk=walk)
    assert kernels == tuple(f"kernel:{name}" for name in expected_names)
    assert calls == [
        ("create", expected_file),
        ("compile", [b"--gpu-architecture=sm_90", b"--fmad=false"]),
        ("cubin_size",),
        ("cubin",),
    ]
    assert loaded == [(payload, expected_names)]


@pytest.mark.parametrize("walk", [False, True])
def test_ptx_fallback_refuses_older_minor_driver_before_module_load(monkeypatch, walk):
    device = torch.device("cuda:0")
    ptx = b".version 9.2\n.target sm_90\n\x00"
    nvrtc, calls = _fake_nvrtc(version=(13, 2), archs=(90,), with_cubin=False, payload=ptx)
    driver = SimpleNamespace(cuDriverGetVersion=lambda: (0, 13000))
    loaded = []

    def load_module(binary, names):
        loaded.append((binary, list(names)))
        return {name: f"kernel:{name}" for name in names}

    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    monkeypatch.setitem(sys.modules, "cuda.pathfinder", SimpleNamespace(DynamicLibNotFoundError=OSError))
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc, driver=driver))
    monkeypatch.setitem(
        sys.modules, "torch.cuda._utils", SimpleNamespace(_cuda_load_module=pytest.fail)
    )

    assert not fused.available.__wrapped__(device)
    reason = fused._unavailable_reason(device)
    assert reason is not None and "13.0" in reason and "13.2" in reason and "backend='torch'" in reason
    with pytest.raises(RuntimeError, match=r"13\.0.*13\.2.*backend='torch'"):
        fused._kernels.__wrapped__(device, walk=walk)
    assert calls == []

    # Positive control: a driver matching NVRTC 13.2 succeeds on the same PTX path.
    driver.cuDriverGetVersion = lambda: (0, 13020)
    monkeypatch.setitem(
        sys.modules, "torch.cuda._utils", SimpleNamespace(_cuda_load_module=load_module)
    )
    assert fused.available.__wrapped__(device)
    kernels = fused._kernels.__wrapped__(device, walk=walk)
    assert len(kernels) == (1 if walk else 3)
    assert ("compile", [b"--gpu-architecture=compute_90", b"--fmad=false"]) in calls
    assert ("ptx",) in calls
    assert loaded[0][0] == ptx


@pytest.mark.parametrize("walk", [False, True])
def test_sass_cubin_refuses_older_major_driver_before_module_load(monkeypatch, walk):
    device = torch.device("cuda:0")
    nvrtc, calls = _fake_nvrtc(version=(13, 2), archs=(90,), with_cubin=True)
    driver = SimpleNamespace(cuDriverGetVersion=lambda: (0, 12080))
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    monkeypatch.setitem(sys.modules, "cuda.pathfinder", SimpleNamespace(DynamicLibNotFoundError=OSError))
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc, driver=driver))
    monkeypatch.setitem(
        sys.modules, "torch.cuda._utils", SimpleNamespace(_cuda_load_module=pytest.fail)
    )

    assert not fused.available.__wrapped__(device)
    reason = fused._unavailable_reason(device)
    assert reason is not None and "12.8" in reason and "13.2" in reason and "backend='torch'" in reason
    with pytest.raises(RuntimeError, match=r"12\.8.*13\.2.*backend='torch'"):
        fused._kernels.__wrapped__(device, walk=walk)
    assert calls == []

    # Same-major driver 13.0 is allowed on the SASS/CUBIN path.
    driver.cuDriverGetVersion = lambda: (0, 13000)
    assert fused.available.__wrapped__(device)


def test_compile_error_bounds_log_and_preserves_original_status():
    log = b"frontend.cu(7): error\n\x1b[31m invalid \xff" + b"." * 4000 + b"tail\0"

    def read(program, buffer):
        assert len(buffer) == len(log)
        buffer[:] = log
        return (0,)

    nvrtc = SimpleNamespace(
        nvrtcCompileProgram=lambda *args: (6,),
        nvrtcGetProgramLogSize=lambda program: (0, len(log)),
        nvrtcGetProgramLog=read,
    )
    with pytest.raises(RuntimeError, match=r"NVRTC returned 6.*frontend\.cu") as exc:
        fused._compile(nvrtc, None, [])
    message = str(exc.value)
    assert message.isprintable() and len(message) < 2100 and "tail" not in message
    nvrtc.nvrtcGetProgramLog = pytest.fail
    nvrtc.nvrtcGetProgramLogSize = lambda program: (0, 2**40)
    with pytest.raises(RuntimeError, match="NVRTC returned 6.*omitted"):
        fused._compile(nvrtc, None, [])
    nvrtc.nvrtcGetProgramLogSize = lambda program: (4, 0)
    with pytest.raises(RuntimeError, match="NVRTC returned 6.*unavailable") as exc:
        fused._compile(nvrtc, None, [])
    assert "NVRTC returned 4" in str(exc.value.__cause__)


@cuda
def test_automatic_call_surfaces_compiler_and_loader_failures(monkeypatch):
    from torch.cuda import _utils

    # Each attempt must reach the compiler even if another test warmed the cache.
    monkeypatch.setattr(fused, "_kernels", fused._kernels.__wrapped__)
    signal = torch.linspace(-0.5, 0.5, 4096, device="cuda")
    with monkeypatch.context() as patch:
        patch.setattr(fused, "available", lambda device: False)
        with pytest.raises(RuntimeError, match="requires compatible CUDA bindings, NVRTC and PyTorch"):
            zimtohrli(signal, signal, backend="cuda_fused")
    with monkeypatch.context() as patch:
        patch.setattr(fused, "_BANK", "\n#error intentional_compile_fault\n")
        with pytest.raises(RuntimeError, match="NVRTC returned .*intentional_compile_fault"):
            zimtohrli(signal, signal)
    with monkeypatch.context() as patch:
        patch.setattr(_utils, "_cuda_load_module", _raising(RuntimeError("loader fault")))
        with pytest.raises(RuntimeError, match="loader fault"):
            zimtohrli(signal, signal)
    assert zimtohrli(signal, signal, backend="cuda_fused").isfinite()


@cuda
def test_resonator_consumes_typed_feedback_and_recovers(monkeypatch):
    pcm = torch.zeros(2, 128, device="cuda")
    pcm[:, 32] = 1
    expected, _ = fused.frontend(pcm)
    fir, resonate, bank = fused._kernels(pcm.device)

    def disable_feedback(*, args, **launch):
        filtered, output, feedback, samples, lanes = args
        assert (lanes, samples) == pcm.shape
        assert feedback.shape == (2,) and feedback.is_contiguous()
        assert feedback.device == pcm.device and feedback.dtype == torch.float32
        assert torch.equal(feedback, pcm.new_tensor((_resonator._MUL0, _resonator._MUL1)))
        feedback.zero_()
        resonate(args=args, **launch)
        assert torch.equal(output, filtered[0] + filtered[1])

    with monkeypatch.context() as patch:
        patch.setattr(fused, "_kernels", lambda device: (fir, disable_feedback, bank))
        changed, _ = fused.frontend(pcm)
        assert not torch.equal(changed, expected)
    assert torch.equal(fused.frontend(pcm)[0], expected)


@cuda
def test_real_cuda_loads_sass_cubin_for_frontend_and_walk(monkeypatch):
    import json

    from cuda.bindings import nvrtc
    from torch.cuda import _utils

    device = torch.device("cuda", torch.cuda.current_device())
    driver_version = fused._driver_cuda_version()
    nvrtc_version = fused._nvrtc_version(nvrtc)
    assert driver_version is not None and driver_version[0] >= 11
    assert nvrtc_version[0] >= 11

    seen = []
    real_load = _utils._cuda_load_module

    def spy_load(binary, names):
        seen.append((binary, list(names)))
        return real_load(binary, names)

    monkeypatch.setattr(_utils, "_cuda_load_module", spy_load)
    frontend_kernels = fused._kernels.__wrapped__(device, walk=False)
    walk_kernels = fused._kernels.__wrapped__(device, walk=True)
    assert len(frontend_kernels) == 3 and len(walk_kernels) == 1
    assert len(seen) == 2
    for binary, expected_names in zip(
        (seen[0][0], seen[1][0]), (["fir", "resonate", "bank"], ["walk"]), strict=True
    ):
        assert isinstance(binary, bytes)
        assert binary.startswith(b"\x7fELF"), "expected ELF SASS CUBIN, not PTX"
        assert b"\x00" in binary, "expected binary ELF CUBIN with embedded NUL bytes"
    assert seen[0][1] == ["fir", "resonate", "bank"]
    assert seen[1][1] == ["walk"]
    print(
        "CUDA_CUBIN_LOADER "
        + json.dumps({
            "driver_version": list(driver_version),
            "nvrtc_version": list(nvrtc_version),
            "capability": list(torch.cuda.get_device_capability(device)),
            "frontend_cubin_bytes": len(seen[0][0]),
            "walk_cubin_bytes": len(seen[1][0]),
            "elf_magic": True,
            "has_nul": True,
        }),
        flush=True,
    )


@cuda
def test_real_cuda_incompatible_driver_falls_back_in_auto_and_refuses_explicit(monkeypatch):
    from cuda.bindings import nvrtc

    nvrtc_major, nvrtc_minor = fused._nvrtc_version(nvrtc)
    signal = torch.linspace(-0.5, 0.5, 4096, device="cuda")
    baseline = zimtohrli(signal, signal, backend="torch")

    monkeypatch.setattr(fused, "available", fused.available.__wrapped__)
    monkeypatch.setattr(fused, "_kernels", fused._kernels.__wrapped__)
    monkeypatch.setattr(fused, "_driver_cuda_version", lambda: (nvrtc_major - 1, 8))

    assert not fused.available(signal.device)
    torch.testing.assert_close(zimtohrli(signal, signal, backend="auto"), baseline, atol=0, rtol=0)
    pattern = rf"{nvrtc_major - 1}\.8.*{nvrtc_major}\.{nvrtc_minor}.*backend='torch'"
    with pytest.raises(RuntimeError, match=pattern):
        zimtohrli(signal, signal, backend="cuda_fused")
