"""Check optional CUDA discovery separately from compilation and launch faults."""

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


def test_optional_compiler_probe_distinguishes_missing_libraries_from_errors(monkeypatch):
    # CPU CI has no CUDA binding. Simulate a library that opens on first use.
    class MissingLibrary(RuntimeError):
        pass

    probe = fused.available.__wrapped__  # Keep the real per-device cache intact.
    device = torch.device("cuda:0")
    nvrtc = SimpleNamespace(
        nvrtcGetSupportedArchs=lambda: (0, [89]),
        nvrtcCreateProgram=pytest.fail, nvrtcCompileProgram=pytest.fail,
        nvrtcGetPTXSize=pytest.fail, nvrtcGetPTX=pytest.fail, nvrtcDestroyProgram=pytest.fail,
    )
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    pathfinder = SimpleNamespace(DynamicLibNotFoundError=MissingLibrary)
    loader = SimpleNamespace(_cuda_load_module=pytest.fail)
    monkeypatch.setitem(sys.modules, "cuda.pathfinder", pathfinder)
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc))
    monkeypatch.setitem(sys.modules, "torch.cuda._utils", loader)
    assert probe(device)
    for module in ("cuda.pathfinder", "cuda.bindings", "torch.cuda._utils"):
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, module, None)
            assert not probe(device)
    with monkeypatch.context() as patch:
        patch.delattr(nvrtc, "nvrtcCompileProgram")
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
