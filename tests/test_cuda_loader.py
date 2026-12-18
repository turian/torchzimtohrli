"""Check optional CUDA discovery separately from compilation and launch faults."""

from contextlib import nullcontext
import ctypes
from functools import cache
import sys
import threading
import time
from types import SimpleNamespace
import warnings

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


@pytest.mark.parametrize("raw,expected", [
    (13050, (13, 5)),
    (13000, (13, 0)),
    (12080, (12, 8)),
    (14000, (14, 0)),
    (0, None),
    (-1, None),
])
def test_decode_cuda_version(raw, expected):
    assert fused._decode_cuda_version(raw) == expected


_DECISION_TABLE = (
    # (driver_version, nvrtc_version, use_cubin, expected_allowed)
    ((13, 0), (13, 2), True, True),
    ((13, 0), (13, 2), False, False),
    ((13, 2), (13, 2), True, True),
    ((13, 2), (13, 2), False, True),
    ((12, 8), (13, 0), True, False),
    ((12, 8), (13, 0), False, False),
    ((14, 0), (13, 2), True, True),
    ((14, 0), (13, 2), False, True),
    (None, (13, 2), True, False),
    (None, (13, 2), False, False),
)


def _evaluate_decision_table(checker):
    return [
        (driver_v, nvrtc_v, use_cubin, checker(driver_v, nvrtc_v, use_cubin=use_cubin) is None)
        for driver_v, nvrtc_v, use_cubin, _ in _DECISION_TABLE
    ]


def test_loader_decision_table_and_mutant_controls(monkeypatch):
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    monkeypatch.setitem(
        sys.modules, "cuda.pathfinder", SimpleNamespace(DynamicLibNotFoundError=OSError)
    )

    for driver_v, nvrtc_v, use_cubin, expected_allowed in _DECISION_TABLE:
        nvrtc, calls = _fake_nvrtc(version=nvrtc_v, archs=(90,), with_cubin=use_cubin)
        loaded = []

        def load_module(binary, names):
            loaded.append((binary, list(names)))
            return {name: f"kernel:{name}" for name in names}

        if driver_v is None:
            monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc))
            monkeypatch.setattr(ctypes, "CDLL", _raising(OSError("missing libcuda")))
        else:
            raw = driver_v[0] * 1000 + driver_v[1] * 10
            driver = SimpleNamespace(cuDriverGetVersion=lambda r=raw: (0, r))
            monkeypatch.setitem(
                sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc, driver=driver)
            )
        monkeypatch.setitem(
            sys.modules,
            "torch.cuda._utils",
            SimpleNamespace(_cuda_load_module=load_module if expected_allowed else pytest.fail),
        )

        assert (
            fused._version_incompatibility(driver_v, nvrtc_v, use_cubin=use_cubin) is None
        ) is expected_allowed
        assert fused.available.__wrapped__(device) is expected_allowed
        reason = fused._unavailable_reason(device)
        if expected_allowed:
            assert reason is None
            kernels = fused._kernels.__wrapped__(device, walk=False)
            assert len(kernels) == 3 and len(loaded) == 1
        else:
            assert reason is not None and "backend='torch'" in reason
            if driver_v is None:
                assert "driver version" in reason
            with pytest.raises(RuntimeError, match="backend='torch'"):
                fused._kernels.__wrapped__(device, walk=False)
            assert calls == []

    # Unsupported compute capability (12.1 not in supported archs) must fail closed
    # with an actionable message naming arch, NVRTC version, and driver version.
    nvrtc, _ = _fake_nvrtc(version=(13, 2), archs=(89, 90, 100, 120), with_cubin=True)
    driver = SimpleNamespace(cuDriverGetVersion=lambda: (0, 13020))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 1))
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc, driver=driver))
    monkeypatch.setitem(
        sys.modules, "torch.cuda._utils", SimpleNamespace(_cuda_load_module=pytest.fail)
    )
    assert not fused.available.__wrapped__(device)
    arch_reason = fused._unavailable_reason(device)
    assert arch_reason is not None
    assert "sm_121" in arch_reason and "13.2" in arch_reason and "backend='torch'" in arch_reason
    with pytest.raises(RuntimeError, match=r"sm_121.*13\.2.*backend='torch'"):
        fused._kernels.__wrapped__(device, walk=False)

    # Explicit mutant controls: confirm the decision table rejects every broken rule.
    expected = [(d, n, c, ok) for d, n, c, ok in _DECISION_TABLE]
    assert _evaluate_decision_table(fused._version_incompatibility) == expected

    def mutant_le_instead_of_lt(d, n, *, use_cubin):
        if d is None:
            return "missing"
        if use_cubin:
            return "bad" if d[0] <= n[0] else None
        return "bad" if d <= n else None

    def mutant_check_minor_on_cubin(d, n, *, use_cubin):
        if d is None:
            return "missing"
        return "bad" if d < n else None

    def mutant_swapped_tuple_order(d, n, *, use_cubin):
        if d is None:
            return "missing"
        if use_cubin:
            return "bad" if d[0] < n[0] else None
        return "bad" if (d[1], d[0]) < (n[1], n[0]) else None

    def mutant_swapped_operands(d, n, *, use_cubin):
        if d is None:
            return "missing"
        if use_cubin:
            return "bad" if n[0] < d[0] else None
        return "bad" if n < d else None

    def mutant_fail_open_on_none(d, n, *, use_cubin):
        if d is None:
            return None
        return fused._version_incompatibility(d, n, use_cubin=use_cubin)

    for mutant in (
        mutant_le_instead_of_lt,
        mutant_check_minor_on_cubin,
        mutant_swapped_tuple_order,
        mutant_swapped_operands,
        mutant_fail_open_on_none,
    ):
        assert _evaluate_decision_table(mutant) != expected


def test_cuda_graph_capture_guard_checks_target_device_stream(monkeypatch):
    from torchzimtohrli import _alignment, distance, distance_batch

    target = torch.device("cuda", 1)
    active_device = [None]

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

        @property
        def device(self) -> torch.device:
            return target

    class _DeviceCtx:
        def __init__(self, dev):
            self.dev = dev

        def __enter__(self):
            active_device[0] = self.dev
            return self

        def __exit__(self, *exc):
            active_device[0] = None

    checked_on = []

    def fake_capturing():
        checked_on.append(active_device[0])
        return True

    monkeypatch.setattr(fused, "available", lambda dev: True)
    monkeypatch.setattr(fused, "_kernels", pytest.fail)
    monkeypatch.setattr(torch.cuda, "device", _DeviceCtx)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fake_capturing)

    pattern = "does not support CUDA graph capture.*run eagerly outside graph capture"
    pcm = torch.zeros((2, 32), dtype=torch.float32).as_subclass(_FakeCudaTensor)
    with pytest.raises(RuntimeError, match=pattern) as frontend_exc:
        fused.frontend(pcm)
    assert "backend='torch'" not in str(frontend_exc.value)

    local = torch.zeros((2, 4, 4), dtype=torch.float64).as_subclass(_FakeCudaTensor)
    with pytest.raises(RuntimeError, match=pattern) as walk_exc:
        _alignment._cuda_walk(local)
    assert "backend='torch'" not in str(walk_exc.value)

    wave = torch.zeros((32,), dtype=torch.float32).as_subclass(_FakeCudaTensor)
    for call in (
        lambda: zimtohrli(wave, wave, backend="auto"),
        lambda: zimtohrli(wave, wave, backend="torch"),
        lambda: zimtohrli(wave, wave, backend="cuda_fused"),
        lambda: distance(wave, wave),
        lambda: distance_batch(wave.view(1, 1, 32), wave.view(1, 1, 32)),
    ):
        with pytest.raises(RuntimeError, match=pattern) as exc:
            call()
        assert "backend='torch'" not in str(exc.value)

    assert checked_on == [target] * 7


@pytest.mark.parametrize("walk", [False, True])
def test_concurrent_cold_kernel_load_deduplicates_with_negative_control(monkeypatch, walk):
    n_threads = 8
    device = torch.device("cuda:0")
    driver = SimpleNamespace(cuDriverGetVersion=lambda: (0, 13000))
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    monkeypatch.setitem(
        sys.modules, "cuda.pathfinder", SimpleNamespace(DynamicLibNotFoundError=OSError)
    )

    def _run_concurrent(loader_fn, *, compile_hook):
        nvrtc, _ = _fake_nvrtc(version=(13, 2), archs=(90,), with_cubin=True)
        real_compile = nvrtc.nvrtcCompileProgram

        def slow_compile(program, count, flags):
            compile_hook()
            return real_compile(program, count, flags)

        nvrtc.nvrtcCompileProgram = slow_compile
        load_lock = threading.Lock()
        load_count = 0

        def counting_load_module(binary, names):
            nonlocal load_count
            with load_lock:
                load_count += 1
            return {name: object() for name in names}

        monkeypatch.setitem(
            sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc, driver=driver)
        )
        monkeypatch.setitem(
            sys.modules,
            "torch.cuda._utils",
            SimpleNamespace(_cuda_load_module=counting_load_module),
        )

        start = threading.Barrier(n_threads, timeout=10)
        results = [None] * n_threads
        errors = []

        def worker(idx):
            try:
                start.wait()
                results[idx] = loader_fn(device, walk=walk)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
            assert not thread.is_alive()
        assert errors == []
        return load_count, results

    fused._kernels.cache_clear()
    try:
        load_count, results = _run_concurrent(
            fused._kernels, compile_hook=lambda: time.sleep(0.03)
        )
        assert load_count == 1
        assert all(item is results[0] for item in results)
        info = fused._kernels.cache_info()
        assert info.misses == 1
        assert info.hits == n_threads - 1
        assert info.currsize == 1
    finally:
        fused._kernels.cache_clear()

    # Negative control: bypassing the per-key lock with bare functools.cache reproduces
    # duplicate concurrent cold module loads (load_count > 1).
    unlocked = cache(fused._compile_kernels)
    compile_barrier = threading.Barrier(n_threads, timeout=10)
    neg_load_count, _ = _run_concurrent(unlocked, compile_hook=compile_barrier.wait)
    assert neg_load_count == n_threads and neg_load_count > 1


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
    baseline = zimtohrli(signal, signal, backend="torch")
    major, minor = torch.cuda.get_device_capability(signal.device)
    arch = f"sm_{major}{minor}"

    try:
        with monkeypatch.context() as patch:
            patch.setattr(fused, "available", lambda device: False)
            with pytest.raises(RuntimeError, match="requires compatible CUDA bindings, NVRTC and PyTorch"):
                zimtohrli(signal, signal, backend="cuda_fused")

        # Strict mode (TORCHZIMTOHRLI_STRICT_CUDA_FUSED=1): automatic calls fail closed.
        with monkeypatch.context() as patch:
            patch.setenv(fused._STRICT_ENV, "1")
            patch.setattr(fused, "_BANK", "\n#error intentional_compile_fault\n")
            with pytest.raises(RuntimeError, match="NVRTC returned .*intentional_compile_fault"):
                zimtohrli(signal, signal)
        with monkeypatch.context() as patch:
            patch.setenv(fused._STRICT_ENV, "1")
            patch.setattr(_utils, "_cuda_load_module", _raising(RuntimeError("loader fault")))
            with pytest.raises(RuntimeError, match="loader fault"):
                zimtohrli(signal, signal)

        # Default mode: automatic calls fall back cleanly to eager PyTorch CUDA with
        # a single UserWarning naming arch, driver version, and NVRTC version, and cache
        # the failure so repeat calls do not recompile or warn again.
        fused.available.cache_clear()
        with monkeypatch.context() as patch:
            patch.delenv(fused._STRICT_ENV, raising=False)
            load_calls = 0

            def failing_load(binary, names):
                nonlocal load_calls
                load_calls += 1
                raise RuntimeError("CUDA error: the provided PTX was compiled with an unsupported toolchain")

            patch.setattr(_utils, "_cuda_load_module", failing_load)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                first = zimtohrli(signal, signal, backend="auto")
                second = zimtohrli(signal, signal, backend="auto")
            assert torch.equal(first, baseline) and torch.equal(second, baseline)
            assert load_calls == 1
            assert not fused.available(signal.device)
            user_warnings = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
            assert len(user_warnings) == 1
            assert arch in user_warnings[0] and "CUDA driver" in user_warnings[0] and "NVRTC" in user_warnings[0]
            assert "unsupported toolchain" in user_warnings[0]
            with pytest.raises(RuntimeError, match="unsupported toolchain"):
                zimtohrli(signal, signal, backend="cuda_fused")
            patch.setenv(fused._STRICT_ENV, "1")
            with pytest.raises(RuntimeError, match="unsupported toolchain"):
                zimtohrli(signal, signal, backend="auto")
    finally:
        fused._available_cache_clear()
        fused._kernels_cache_clear()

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
    major, minor = torch.cuda.get_device_capability(signal.device)
    arch = f"sm_{major}{minor}"

    try:
        fused.available.cache_clear()
        monkeypatch.delenv(fused._STRICT_ENV, raising=False)
        monkeypatch.setattr(fused, "available", fused.available.__wrapped__)
        monkeypatch.setattr(fused, "_kernels", fused._kernels.__wrapped__)
        monkeypatch.setattr(fused, "_driver_cuda_version", lambda: (nvrtc_major - 1, 8))

        assert not fused.available(signal.device)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            first = zimtohrli(signal, signal, backend="auto")
            second = zimtohrli(signal, signal, backend="auto")
        torch.testing.assert_close(first, baseline, atol=0, rtol=0)
        torch.testing.assert_close(second, baseline, atol=0, rtol=0)
        user_warnings = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 1
        assert (
            f"{nvrtc_major - 1}.8" in user_warnings[0]
            and f"{nvrtc_major}.{nvrtc_minor}" in user_warnings[0]
            and arch in user_warnings[0]
        )

        pattern = rf"{nvrtc_major - 1}\.8.*{nvrtc_major}\.{nvrtc_minor}.*{arch}.*backend='torch'"
        with pytest.raises(RuntimeError, match=pattern):
            zimtohrli(signal, signal, backend="cuda_fused")
        with monkeypatch.context() as patch:
            patch.setenv(fused._STRICT_ENV, "1")
            with pytest.raises(RuntimeError, match=pattern):
                zimtohrli(signal, signal, backend="auto")

        # Unreadable driver version (None) also falls back with one warning in auto
        # and fails closed in explicit and strict modes.
        fused._available_cache_clear()
        monkeypatch.setattr(fused, "_driver_cuda_version", lambda: None)
        assert not fused.available(signal.device)
        with warnings.catch_warnings(record=True) as caught_none:
            warnings.simplefilter("always")
            torch.testing.assert_close(zimtohrli(signal, signal, backend="auto"), baseline, atol=0, rtol=0)
        none_warnings = [str(w.message) for w in caught_none if issubclass(w.category, UserWarning)]
        assert len(none_warnings) == 1 and "driver version" in none_warnings[0] and arch in none_warnings[0]
        with pytest.raises(RuntimeError, match=rf"driver version.*{arch}.*backend='torch'"):
            zimtohrli(signal, signal, backend="cuda_fused")
        with monkeypatch.context() as patch:
            patch.setenv(fused._STRICT_ENV, "1")
            with pytest.raises(RuntimeError, match=rf"driver version.*{arch}.*backend='torch'"):
                zimtohrli(signal, signal, backend="auto")
    finally:
        fused._available_cache_clear()
        fused._kernels_cache_clear()


@cuda
def test_cuda_graph_capture_refuses_cold_and_warm_with_negative_control(monkeypatch):
    from torchzimtohrli import _alignment

    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(263)
    ref = torch.rand(2, 4096, generator=gen, device=device, dtype=torch.float32) - 0.5
    est = torch.rand(2, 4096, generator=gen, device=device, dtype=torch.float32) - 0.5
    pcm = torch.cat((ref, est), dim=0).contiguous()
    local = torch.rand(2, 8, 8, generator=gen, device=device, dtype=torch.float64) + 0.1

    # Compute pre-capture eager references and warm the caching allocator on a side stream.
    ref_drive, ref_energy = fused.frontend(pcm)
    ref_paths, ref_lengths, _ = _alignment._cuda_walk(local)
    ref_score = zimtohrli(ref, est, backend="cuda_fused")
    warmup_stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(warmup_stream):
        _ = local + 0.0
    torch.cuda.current_stream(device).wait_stream(warmup_stream)
    torch.cuda.synchronize(device)

    def _capture_and_assert_refused(fn):
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(
            RuntimeError,
            match="does not support CUDA graph capture.*run eagerly outside graph capture",
        ):
            with torch.cuda.graph(graph):
                fn()
        assert not torch.cuda.is_current_stream_capturing()

    # 1. Cold capture: both frontend and _cuda_walk refuse before compiling any module.
    fused._kernels.cache_clear()
    _capture_and_assert_refused(lambda: fused.frontend(pcm))
    assert fused._kernels.cache_info().currsize == 0

    fused._kernels.cache_clear()
    _capture_and_assert_refused(lambda: _alignment._cuda_walk(local))
    assert fused._kernels.cache_info().currsize == 0

    # 2. Warm up eagerly and verify bitwise identity.
    warm_drive, warm_energy = fused.frontend(pcm)
    warm_paths, warm_lengths, _ = _alignment._cuda_walk(local)
    torch.cuda.synchronize(device)
    assert torch.equal(warm_drive, ref_drive)
    assert torch.equal(warm_energy, ref_energy)
    assert torch.equal(warm_paths, ref_paths)
    assert torch.equal(warm_lengths, ref_lengths)

    # 3. Warm capture: both frontend and _cuda_walk refuse.
    _capture_and_assert_refused(lambda: fused.frontend(pcm))
    _capture_and_assert_refused(lambda: _alignment._cuda_walk(local))

    # 4. Subsequent eager execution remains bitwise identical to reference.
    post_drive, post_energy = fused.frontend(pcm)
    post_paths, post_lengths, _ = _alignment._cuda_walk(local)
    post_score = zimtohrli(ref, est, backend="cuda_fused")
    torch.cuda.synchronize(device)
    assert torch.equal(post_drive, ref_drive)
    assert torch.equal(post_energy, ref_energy)
    assert torch.equal(post_paths, ref_paths)
    assert torch.equal(post_lengths, ref_lengths)
    assert torch.equal(post_score, ref_score)

    # 5. Fail-closed negative control: bypassing only the capture guard allows warm
    # _cuda_walk to capture and replay silently, proving the guard is load-bearing.
    static_local = local.clone()
    with monkeypatch.context() as patch:
        patch.setattr(fused, "_check_not_capturing", lambda *_args, **_kwargs: None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_paths, captured_lengths, _ = _alignment._cuda_walk(static_local)
        graph.replay()
        torch.cuda.synchronize(device)
    assert torch.equal(captured_paths, ref_paths)
    assert torch.equal(captured_lengths, ref_lengths)


@cuda
def test_public_scoring_refuses_cuda_graph_capture_across_backends():
    from torchzimtohrli import distance, distance_batch

    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(264)
    ref = torch.rand(2, 4096, generator=gen, device=device, dtype=torch.float32) - 0.5
    est = torch.rand(2, 4096, generator=gen, device=device, dtype=torch.float32) - 0.5
    short_ref = ref[:, :1024].contiguous()
    short_est = est[:, :1024].contiguous()

    ref_fused = zimtohrli(ref, est, backend="cuda_fused")
    ref_auto = zimtohrli(ref, est, backend="auto")
    ref_torch = zimtohrli(ref, est, backend="torch")
    ref_short = zimtohrli(short_ref, short_est, backend="auto")
    ref_dist = distance(ref[0], est[0])
    ref_batch = distance_batch(ref[:, None, :], est[:, None, :])
    torch.cuda.synchronize(device)

    pattern = "does not support CUDA graph capture.*run eagerly outside graph capture"
    for call in (
        lambda: zimtohrli(ref, est, backend="cuda_fused"),
        lambda: zimtohrli(ref, est, backend="auto"),
        lambda: zimtohrli(ref, est, backend="torch"),
        lambda: zimtohrli(short_ref, short_est, backend="auto"),
        lambda: distance(ref[0], est[0]),
        lambda: distance_batch(ref[:, None, :], est[:, None, :]),
    ):
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match=pattern) as exc:
            with torch.cuda.graph(graph):
                call()
        assert "backend='torch'" not in str(exc.value)
        assert not torch.cuda.is_current_stream_capturing()

    torch.cuda.synchronize(device)
    assert torch.equal(zimtohrli(ref, est, backend="cuda_fused"), ref_fused)
    assert torch.equal(zimtohrli(ref, est, backend="auto"), ref_auto)
    assert torch.equal(zimtohrli(ref, est, backend="torch"), ref_torch)
    assert torch.equal(zimtohrli(short_ref, short_est, backend="auto"), ref_short)
    assert torch.equal(distance(ref[0], est[0]), ref_dist)
    assert torch.equal(distance_batch(ref[:, None, :], est[:, None, :]), ref_batch)

    import importlib.util

    if importlib.util.find_spec("torchmetrics") is not None:
        from torchzimtohrli import Zimtohrli

        metric = Zimtohrli(backend="cuda_fused").to(device)
        for call in (lambda: metric(ref, est), lambda: metric.update(ref, est)):
            graph = torch.cuda.CUDAGraph()
            with pytest.raises(RuntimeError, match=pattern) as exc:
                with torch.cuda.graph(graph):
                    call()
            assert "backend='torch'" not in str(exc.value)
            assert not torch.cuda.is_current_stream_capturing()
        assert int(metric.total.item()) == 0
        assert torch.equal(metric(ref, est), ref_fused.mean())


@cuda
@pytest.mark.parametrize("walk", [False, True])
def test_real_cuda_concurrent_cold_load_calls_loader_once(monkeypatch, walk):
    from torch.cuda import _utils

    device = torch.device("cuda", torch.cuda.current_device())
    n_threads = 8
    real_load = _utils._cuda_load_module
    load_lock = threading.Lock()
    load_count = 0

    def spy_load(binary, names):
        nonlocal load_count
        with load_lock:
            load_count += 1
        return real_load(binary, names)

    monkeypatch.setattr(_utils, "_cuda_load_module", spy_load)
    fused._kernels.cache_clear()
    start = threading.Barrier(n_threads, timeout=30)
    results = [None] * n_threads
    errors = []

    def worker(idx):
        try:
            start.wait()
            results[idx] = fused._kernels(device, walk=walk)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
        assert not thread.is_alive()

    assert errors == []
    assert load_count == 1
    assert all(item is results[0] for item in results)
    assert fused._kernels.cache_info().misses == 1


def test_mocked_older_driver_ptx_and_unsupported_arch_fallback_warning_and_strict_mode(monkeypatch):
    """CPU-runnable check of auto eager fallback + one-time UserWarning vs strict mode."""
    from torchzimtohrli import _api

    target = torch.device("cuda", 0)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

        @property
        def device(self) -> torch.device:
            return target

    pcm = torch.zeros((2, 4096), dtype=torch.float32).as_subclass(_FakeCudaTensor)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(
        sys.modules, "cuda.pathfinder", SimpleNamespace(DynamicLibNotFoundError=OSError)
    )
    monkeypatch.setitem(
        sys.modules, "torch.cuda._utils", SimpleNamespace(_cuda_load_module=pytest.fail)
    )

    try:
        # 1. Older-driver PTX incompatibility (driver 13.0 vs NVRTC 13.2 without CUBIN on sm_90).
        fused.available.cache_clear()
        monkeypatch.delenv(fused._STRICT_ENV, raising=False)
        nvrtc_ptx, _ = _fake_nvrtc(version=(13, 2), archs=(90,), with_cubin=False)
        driver_130 = SimpleNamespace(cuDriverGetVersion=lambda: (0, 13000))
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
        monkeypatch.setitem(
            sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc_ptx, driver=driver_130)
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert _api._forward_backend(pcm, None) == "torch"
            assert _api._forward_backend(pcm, None) == "torch"
        msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        assert len(msgs) == 1
        assert "13.0" in msgs[0] and "13.2" in msgs[0] and "sm_90" in msgs[0]
        assert "TORCHZIMTOHRLI_STRICT_CUDA_FUSED=1" in msgs[0]

        with monkeypatch.context() as patch:
            patch.setenv(fused._STRICT_ENV, "1")
            with pytest.raises(RuntimeError, match=r"13\.0.*13\.2.*sm_90"):
                _api._forward_backend(pcm, None)

        # 2. Unsupported arch (sm_121 not in nvrtcGetSupportedArchs) falls back with one warning.
        fused.available.cache_clear()
        nvrtc_cubin, _ = _fake_nvrtc(version=(13, 2), archs=(89, 90, 100, 120), with_cubin=True)
        driver_132 = SimpleNamespace(cuDriverGetVersion=lambda: (0, 13020))
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 1))
        monkeypatch.setitem(
            sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc_cubin, driver=driver_132)
        )

        with warnings.catch_warnings(record=True) as caught_arch:
            warnings.simplefilter("always")
            assert _api._forward_backend(pcm, None) == "torch"
            assert _api._forward_backend(pcm, None) == "torch"
        arch_msgs = [str(w.message) for w in caught_arch if issubclass(w.category, UserWarning)]
        assert len(arch_msgs) == 1
        assert "sm_121" in arch_msgs[0] and "13.2" in arch_msgs[0] and "CUDA driver 13.2" in arch_msgs[0]

        with monkeypatch.context() as patch:
            patch.setenv(fused._STRICT_ENV, "1")
            with pytest.raises(RuntimeError, match=r"sm_121.*13\.2.*CUDA driver 13\.2"):
                _api._forward_backend(pcm, None)
    finally:
        fused._available_cache_clear()
        fused._kernels_cache_clear()


def test_mocked_runtime_ptx_load_failure_falls_back_in_auto_and_fails_in_strict(monkeypatch):
    """Runtime PTX/driver load error after passing probe falls back cleanly in auto and fails in strict."""
    from torchzimtohrli import _api

    target = torch.device("cuda", 0)
    plain_ref = torch.linspace(-0.5, 0.5, 4096, dtype=torch.float32).view(1, 1, -1)
    plain_est = (plain_ref * 0.7).contiguous()
    expected, _ = _api._score(plain_ref, plain_est, backend="torch")

    # Exercise _score's _KernelLoadError fallback path on CPU tensors by simulating
    # a CUDA frontend load error during backend="auto" without needing a physical GPU.
    load_attempts = 0

    def failing_frontend(pcm):
        nonlocal load_attempts
        load_attempts += 1
        raise fused._KernelLoadError(
            "cuda_fused failed to compile or load kernels for sm_90 "
            "(CUDA driver 13.0, NVRTC 13.2): CUDA_ERROR_UNSUPPORTED_PTX_VERSION"
        )

    try:
        fused.available.cache_clear()
        monkeypatch.delenv(fused._STRICT_ENV, raising=False)
        monkeypatch.setattr(_api, "_forward_backend", lambda pcm, chunk_size: "cuda_fused")
        monkeypatch.setattr(fused, "frontend", failing_frontend)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            actual, _ = _api._score(plain_ref, plain_est, backend="auto")
            actual_again, _ = _api._score(plain_ref, plain_est, backend="auto")
        assert torch.equal(actual, expected) and torch.equal(actual_again, expected)
        assert load_attempts == 2  # _forward_backend was stubbed; real probe caches failure below.
        msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        assert len(msgs) == 1
        assert (
            "sm_90" in msgs[0]
            and "CUDA driver 13.0" in msgs[0]
            and "NVRTC 13.2" in msgs[0]
            and "CUDA_ERROR_UNSUPPORTED_PTX_VERSION" in msgs[0]
        )

        # Explicit backend="cuda_fused" still raises even in non-strict mode.
        with pytest.raises(RuntimeError, match="CUDA_ERROR_UNSUPPORTED_PTX_VERSION"):
            _api._score(plain_ref, plain_est, backend="cuda_fused")

        # Strict mode raises on backend="auto" too.
        with monkeypatch.context() as patch:
            patch.setenv(fused._STRICT_ENV, "1")
            with pytest.raises(RuntimeError, match="CUDA_ERROR_UNSUPPORTED_PTX_VERSION"):
                _api._score(plain_ref, plain_est, backend="auto")

        # Verify _compile_kernels itself wraps a PTX load RuntimeError into _KernelLoadError
        # naming arch, driver version, and NVRTC version.
        fused.available.cache_clear()
        nvrtc_ptx, _ = _fake_nvrtc(version=(13, 2), archs=(90,), with_cubin=False)
        driver_132 = SimpleNamespace(cuDriverGetVersion=lambda: (0, 13020))
        monkeypatch.setattr(torch.version, "cuda", "13.2")
        monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
        monkeypatch.setitem(
            sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc_ptx, driver=driver_132)
        )
        monkeypatch.setitem(
            sys.modules,
            "torch.cuda._utils",
            SimpleNamespace(
                _cuda_load_module=_raising(
                    RuntimeError("CUDA error: the provided PTX was compiled with an unsupported toolchain")
                )
            ),
        )
        with pytest.raises(
            fused._KernelLoadError,
            match=r"sm_90.*CUDA driver 13\.2.*NVRTC 13\.2.*unsupported toolchain",
        ):
            fused._compile_kernels(target, walk=False)
    finally:
        fused._available_cache_clear()
        fused._kernels_cache_clear()
