"""Check optional CUDA discovery separately from compilation and launch faults."""

import ast
from contextlib import nullcontext
import ctypes
from functools import cache
from pathlib import Path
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


def _hide_real_gpu(monkeypatch):
    """Skip context binding, which a mocked compile cannot do on a GPU host."""
    # current_stream() needs the real torch.cuda.device class, which these tests replace.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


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
            assert fused._unavailable_reason(device) == fused._UNAVAILABLE
        patch.setattr(nvrtc, "nvrtcGetSupportedArchs", lambda: (6, []))
        assert not probe(device)
        assert "NVRTC returned 6" in fused._unavailable_reason(device)
        patch.setattr(nvrtc, "nvrtcGetSupportedArchs", _raising(RuntimeError("driver fault")))
        assert not probe(device)
        assert "driver fault" in fused._unavailable_reason(device)
        # Exhausted memory is transient, so we never cache it as a missing compiler.
        patch.setattr(nvrtc, "nvrtcGetSupportedArchs", lambda: (1, []))
        with pytest.raises(RuntimeError, match="out of memory"):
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

    # A failing or malformed bindings query also falls back to libcuda.
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=driver))
    for query in (
        _raising(RuntimeError("driver fault")), lambda: (0, "unknown"), lambda: (0, None), lambda: 0,
    ):
        driver.cuDriverGetVersion = query
        assert fused._driver_cuda_version() == (12, 8)
    driver.cuDriverGetVersion = _raising(RuntimeError("CUDA out of memory"))
    with pytest.raises(RuntimeError, match="out of memory"):
        fused._driver_cuda_version()

    driver.cuDriverGetVersion = _raising(RuntimeError("driver fault"))
    monkeypatch.setattr(ctypes, "CDLL", _raising(OSError("missing libcuda")))
    assert fused._driver_cuda_version() is None


@pytest.mark.parametrize("raw,expected", [
    (13050, (13, 5)),
    (13000, (13, 0)),
    (12080, (12, 8)),
    (14000, (14, 0)),
    (0, None),
    (-1, None),
    (99_990, (99, 99)),
    (100_000, None),
    (2**31 - 1, None),
])
def test_decode_cuda_version(raw, expected):
    assert fused._decode_cuda_version(raw) == expected


_DECISION_TABLE = (
    # (driver_version, nvrtc_version, CUBIN allowed, PTX allowed). We write each
    # verdict by hand: CUBIN needs the driver's major release to reach NVRTC's,
    # and PTX needs the driver's whole version to reach NVRTC's.
    (None, (13, 2), False, False),  # unreadable driver
    ((12, 0), (13, 2), False, False),  # older major
    ((12, 8), (13, 0), False, False),  # older major, larger minor
    ((13, 0), (13, 2), True, False),  # same major, older minor
    ((13, 2), (13, 2), True, True),  # equal
    ((13, 5), (13, 2), True, True),  # same major, newer minor
    ((14, 0), (13, 2), True, True),  # newer major, smaller minor
    ((14, 8), (13, 2), True, True),  # newer major, larger minor
    # A second NVRTC release, so that no rule can assume 13.
    ((11, 8), (12, 8), False, False),
    ((12, 0), (12, 8), True, False),
    ((13, 0), (12, 8), True, True),
)

# Every architecture in verifyzimtohrli's scripts/gpu-matrix.yaml:
# GPU, compute capability, NVRTC architecture number, CUBIN and PTX targets.
_MATRIX = (
    ("T4", (7, 5), 75, b"sm_75", b"compute_75"),
    ("A100-40GB", (8, 0), 80, b"sm_80", b"compute_80"),
    ("A10", (8, 6), 86, b"sm_86", b"compute_86"),
    ("L40S", (8, 9), 89, b"sm_89", b"compute_89"),
    ("H200", (9, 0), 90, b"sm_90", b"compute_90"),
    ("B200", (10, 0), 100, b"sm_100", b"compute_100"),
    ("B300", (10, 3), 103, b"sm_103", b"compute_103"),
    ("RTX-PRO-6000", (12, 0), 120, b"sm_120", b"compute_120"),
)

# _compile_kernels options, NVRTC file name and the kernels each module loads.
_MODULES = {
    "frontend": ({}, b"frontend.cu", ["fir", "resonate", "bank"]),
    "walk": ({"walk": True}, b"walk.cu", ["walk"]),
    "gradient": ({"gradient": True}, b"gradient.cu", ["resonate_adjoint", "bank_adjoint"]),
}


def _evaluate_decision_table(checker):
    return [
        (driver_v, nvrtc_v, use_cubin, checker(driver_v, nvrtc_v, use_cubin=use_cubin) is None)
        for driver_v, nvrtc_v, _, _ in _DECISION_TABLE
        for use_cubin in (True, False)
    ]


def _check_loader_matrix(monkeypatch, gpu, module):
    """Run discovery and one module's load for every driver, NVRTC and architecture list."""
    _, capability, number, sass, ptx = next(row for row in _MATRIX if row[0] == gpu)
    options, filename, names = _MODULES[module]
    every = [row[2] for row in _MATRIX]
    arch_lists = {
        "listed": every,
        "every other": [other for other in every if other != number],
        "empty": [],
        "no query": None,
    }
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    _hide_real_gpu(monkeypatch)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: capability)
    monkeypatch.setattr(fused, "_load_failure_cache", {})
    monkeypatch.setattr(ctypes, "CDLL", _raising(OSError("missing libcuda")))
    monkeypatch.setitem(
        sys.modules, "cuda.pathfinder", SimpleNamespace(DynamicLibNotFoundError=OSError)
    )

    for driver_v, nvrtc_v, cubin_ok, ptx_ok in _DECISION_TABLE:
        for use_cubin, versions_ok in ((True, cubin_ok), (False, ptx_ok)):
            for listing, archs in arch_lists.items():
                case = (gpu, module, driver_v, nvrtc_v, "cubin" if use_cubin else "ptx", listing)
                nvrtc, calls = _fake_nvrtc(version=nvrtc_v, archs=archs or (), with_cubin=use_cubin)
                if archs is None:
                    del nvrtc.nvrtcGetSupportedArchs
                bindings = SimpleNamespace(nvrtc=nvrtc)
                if driver_v is not None:
                    raw = driver_v[0] * 1000 + driver_v[1] * 10
                    bindings.driver = SimpleNamespace(cuDriverGetVersion=lambda r=raw: (0, r))
                monkeypatch.setitem(sys.modules, "cuda.bindings", bindings)
                loaded = []

                def load_module(binary, kernel_names):
                    loaded.append(list(kernel_names))
                    return {name: f"kernel:{name}" for name in kernel_names}

                monkeypatch.setitem(
                    sys.modules, "torch.cuda._utils", SimpleNamespace(_cuda_load_module=load_module)
                )

                reason = fused._unavailable_reason(device)
                try:
                    kernels, error = fused._compile_kernels(device, **options), None
                except fused._KernelLoadError as exc:
                    kernels, error = None, str(exc)

                if versions_ok and listing == "listed":
                    target = sass if use_cubin else ptx
                    assert (reason, error) == (None, None), case
                    assert kernels == tuple(f"kernel:{name}" for name in names), case
                    assert loaded == [names], case
                    assert calls[:2] == [
                        ("create", filename),
                        ("compile", [b"--gpu-architecture=" + target, b"--fmad=false"]),
                    ], case
                    tag = "cubin" if use_cubin else "ptx"
                    assert calls[2:] == [(f"{tag}_size",), (tag,)], case
                    continue

                # Refuse before NVRTC or the module loader runs, for the same reason
                # in discovery and in the load. A version fault outranks the list.
                assert (calls, loaded) == ([], []), case
                assert reason is not None and error == reason, case
                if driver_v is None:
                    expected = "could not determine the host CUDA driver version"
                elif not versions_ok:
                    expected = f"CUDA driver version {driver_v[0]}.{driver_v[1]} is "
                elif archs is None:
                    expected = "Install bindings with nvrtcGetSupportedArchs"
                else:
                    expected = "is not supported by NVRTC"
                for part in (expected, sass.decode(), "%d.%d" % nvrtc_v, "backend='torch'"):
                    assert part in reason, (case, reason)


@pytest.mark.parametrize("module", _MODULES)
@pytest.mark.parametrize("gpu", [row[0] for row in _MATRIX])
def test_loader_decision_table(monkeypatch, gpu, module):
    _check_loader_matrix(monkeypatch, gpu, module)


def test_loader_decision_table_rejects_planted_loader_mistakes(monkeypatch):
    gate, compile_kernels = fused._require_supported_target, fused._compile_kernels

    def gate_by_generation(nvrtc, capability, driver_version, nvrtc_version, *, use_cubin):
        # Also accept a sibling of the same major release, such as sm_89 for an sm_86 GPU.
        query = getattr(nvrtc, "nvrtcGetSupportedArchs", None)
        sibling = query is not None and any(arch // 10 == capability[0] for arch in query()[1])
        versions = fused._version_incompatibility(driver_version, nvrtc_version, use_cubin=use_cubin)
        if not (sibling and versions is None):
            gate(nvrtc, capability, driver_version, nvrtc_version, use_cubin=use_cubin)

    def ungated_gradient(device, *, walk=False, gradient=False):
        with monkeypatch.context() as patch:
            if gradient:
                patch.setattr(fused, "_require_supported_target", lambda *args, **kwargs: None)
            return compile_kernels(device, walk=walk, gradient=gradient)

    for name, mistake, module, first_failure in (
        ("_require_supported_target", gate_by_generation, "frontend", "every other"),
        ("_compile_kernels", ungated_gradient, "gradient", "gradient"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(fused, name, mistake)
            with monkeypatch.context() as inner, pytest.raises(AssertionError, match=first_failure):
                _check_loader_matrix(inner, "A10", module)
        with monkeypatch.context() as patch:
            _check_loader_matrix(patch, "A10", module)


def test_loader_decision_table_mutant_controls(monkeypatch):
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setitem(
        sys.modules, "cuda.pathfinder", SimpleNamespace(DynamicLibNotFoundError=OSError)
    )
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
    expected = [
        (driver, nvrtc, use_cubin, allowed)
        for driver, nvrtc, cubin_ok, ptx_ok in _DECISION_TABLE
        for use_cubin, allowed in ((True, cubin_ok), (False, ptx_ok))
    ]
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


def _assert_compile_and_load_sites_gated(sources):
    """Pin the package's direct NVRTC and module loader calls to the guarded block."""
    trees = {name: ast.parse(source) for name, source in sources.items()}
    functions = {
        node.name: node for node in trees["_cuda_fused.py"].body if isinstance(node, ast.FunctionDef)
    }
    compiler = functions["_compile_kernels"]
    device_scope, = (node for node in compiler.body if isinstance(node, ast.With))
    gate, = (
        node for node in device_scope.body
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "_require_supported_target"
    )
    # Only direct statements dominate every path to later operations in this scope.
    guarded = {
        node for stmt in device_scope.body[device_scope.body.index(gate) + 1:]
        for node in ast.walk(stmt)
    }
    allowed = {
        "nvrtcCreateProgram": guarded,
        "_compile": guarded,
        "_cuda_load_module": guarded,
        "nvrtcCompileProgram": set(ast.walk(functions["_compile"])),
    }
    direct = {
        name: {node.func for node in sites if isinstance(node, ast.Call)}
        for name, sites in allowed.items()
    }
    # The probe tests loader availability without compiling or loading.
    for node in ast.walk(functions["_unavailable_reason"]):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "callable":
            direct["_cuda_load_module"].update(node.args)
    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.alias) and node.name in allowed:
                assert node.asname is None, f"aliased CUDA import: {node.name}"
            name = getattr(node, "id", None) or getattr(node, "attr", None)
            if name in allowed:
                assert node in direct[name], f"ungated call to {name} on line {node.lineno}"


def test_package_compile_and_load_sites_require_target_gate():
    root = Path(fused.__file__).parent
    sources = {str(path.relative_to(root)): path.read_text(encoding="utf-8") for path in root.rglob("*.py")}
    _assert_compile_and_load_sites_gated(sources)
    for call in ("nvrtc.nvrtcCompileProgram()", "_compile()", "_cuda_load_module()", "load = _cuda_load_module"):
        with pytest.raises(AssertionError, match="ungated call"):
            _assert_compile_and_load_sites_gated({**sources, "extra.py": f"def bypass(): {call}"})
    early = sources["_cuda_fused.py"].replace(
        "        _require_supported_target(\n            nvrtc, (major, minor)",
        "        _cuda_load_module()\n        _require_supported_target(\n            nvrtc, (major, minor)",
    )
    with pytest.raises(AssertionError, match="ungated call"):
        _assert_compile_and_load_sites_gated({**sources, "_cuda_fused.py": early})


def test_cuda_graph_capture_guard_checks_target_device_stream(monkeypatch):
    from torchzimtohrli import _alignment
    from torchzimtohrli._api import distance, distance_batch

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
    _hide_real_gpu(monkeypatch)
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
    _hide_real_gpu(monkeypatch)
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
    _hide_real_gpu(monkeypatch)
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


def test_mocked_compiles_leave_a_real_gpu_alone(monkeypatch):
    # Pose as a GPU host, so that CPU CI notices if one of these four tests reaches CUDA.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_stream", pytest.fail)
    monkeypatch.setattr(torch.cuda, "Event", pytest.fail)
    # Read the parameters from the test itself, which lists the frontend case first.
    cubin_cases = test_kernels_compile_sass_cubin_even_with_older_minor_driver.pytestmark[0].args[1]
    for walk in (False, True):
        for check, args in (
            (test_loader_decision_table, (walk, (89, 90, 120))),
            (test_concurrent_cold_kernel_load_deduplicates_with_negative_control, (walk,)),
            (test_kernels_compile_sass_cubin_even_with_older_minor_driver, cubin_cases[walk]),
            (test_ptx_fallback_refuses_older_minor_driver_before_module_load, (walk,)),
        ):
            with monkeypatch.context() as patch:
                check(patch, *args)


@pytest.mark.parametrize("walk", [False, True])
def test_context_is_bound_before_module_load(monkeypatch, walk):
    # torch.cuda.device is a function here, not the class. Product code must not care.
    nvrtc, _ = _fake_nvrtc(version=(13, 2), archs=(90,), with_cubin=True)
    driver = SimpleNamespace(cuDriverGetVersion=lambda: (0, 13020))
    events = []

    def load_module(binary, names):
        events.append("load")
        return {name: object() for name in names}

    class Event:
        def record(self, stream):
            events.append(stream)

    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: f"stream of {dev}")
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    monkeypatch.setitem(sys.modules, "cuda.pathfinder", SimpleNamespace(DynamicLibNotFoundError=OSError))
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc, driver=driver))
    monkeypatch.setitem(sys.modules, "torch.cuda._utils", SimpleNamespace(_cuda_load_module=load_module))

    fused._compile_kernels(torch.device("cuda", 0), walk=walk)
    assert events == ["stream of cuda:0", "load"]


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
@pytest.mark.parametrize("missing", [False, True])
def test_real_cuda_architecture_fallback_precedes_compilation(monkeypatch, missing):
    from cuda.bindings import nvrtc
    from torch.cuda import _utils

    target = torch.linspace(-0.5, 0.5, 4096, device="cuda")
    preds = target * 0.7
    baseline = zimtohrli(preds, target, backend="torch")
    major, minor = torch.cuda.get_device_capability(target.device)
    pattern = rf"sm_{major}{minor}.*backend='torch'"
    monkeypatch.delenv(fused._STRICT_ENV, raising=False)
    monkeypatch.setattr(nvrtc, "nvrtcGetSupportedArchs", None if missing else lambda: (0, []))
    monkeypatch.setattr(nvrtc, "nvrtcCreateProgram", pytest.fail)
    monkeypatch.setattr(_utils, "_cuda_load_module", pytest.fail)
    fused.available.cache_clear()
    fused._kernels.cache_clear()
    try:
        with pytest.warns(UserWarning, match=pattern) as caught:
            for _ in range(2):
                actual = zimtohrli(preds, target, backend="auto")
                torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
        assert len(caught) == 1
        with pytest.raises(RuntimeError, match=pattern):
            zimtohrli(preds, target, backend="cuda_fused")
        monkeypatch.setenv(fused._STRICT_ENV, "1")
        with pytest.raises(RuntimeError, match=pattern):
            zimtohrli(preds, target, backend="auto")
    finally:
        fused.available.cache_clear()
        fused._kernels.cache_clear()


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
    from torchzimtohrli._api import distance, distance_batch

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
        nvrtc_cubin, calls = _fake_nvrtc(version=(13, 2), archs=(89, 90, 100, 120), with_cubin=True)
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

        # A binding without architecture discovery cannot authorize a compile.
        fused.available.cache_clear()
        del nvrtc_cubin.nvrtcGetSupportedArchs
        with pytest.warns(UserWarning, match="sm_121.*nvrtcGetSupportedArchs") as missing:
            assert _api._forward_backend(pcm, None) == "torch"
            assert _api._forward_backend(pcm, None) == "torch"
        assert len(missing) == 1
        assert calls == []
    finally:
        fused._available_cache_clear()
        fused._kernels_cache_clear()


@pytest.mark.parametrize("once", [False, True], ids=["persistent", "once"])
@pytest.mark.parametrize("fault", [
    "compiler raises", "compiler status", "compiler malformed", "device raises",
    "driver raises", "driver malformed",
])
def test_binding_error_while_probing_falls_back_in_auto_and_raises_when_explicit(monkeypatch, fault, once):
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
    nvrtc, calls = _fake_nvrtc()
    driver = SimpleNamespace(cuDriverGetVersion=lambda: (0, 13020))
    monkeypatch.delenv(fused._STRICT_ENV, raising=False)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    monkeypatch.setattr(ctypes, "CDLL", _raising(OSError("missing libcuda")))
    monkeypatch.setitem(
        sys.modules, "cuda.pathfinder", SimpleNamespace(DynamicLibNotFoundError=OSError)
    )
    monkeypatch.setitem(
        sys.modules, "torch.cuda._utils", SimpleNamespace(_cuda_load_module=pytest.fail)
    )
    monkeypatch.setitem(
        sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc, driver=driver)
    )
    try:
        fused.available.cache_clear()
        assert _api._forward_backend(pcm, None) == "cuda_fused"

        broken = _raising(RuntimeError("binding fault"))
        owner, name, bad, reason = {
            "compiler raises": (nvrtc, "nvrtcVersion", broken, "binding fault"),
            "compiler status": (nvrtc, "nvrtcVersion", lambda: (6, 0, 0), "NVRTC returned 6"),
            "compiler malformed": (
                nvrtc, "nvrtcVersion", lambda: (0, "unknown", 0), "could not read the NVRTC version",
            ),
            "device raises": (torch.cuda, "get_device_capability", broken, "binding fault"),
            "driver raises": (
                driver, "cuDriverGetVersion", broken, "could not determine the host CUDA driver version",
            ),
            "driver malformed": (
                driver, "cuDriverGetVersion", lambda: (0, "unknown"),
                "could not determine the host CUDA driver version",
            ),
        }[fault]
        good = getattr(owner, name)
        attempts = 0

        def faulty(*args):
            nonlocal attempts
            attempts += 1
            return good(*args) if once and attempts > 1 else bad(*args)

        monkeypatch.setattr(owner, name, faulty)
        fused.available.cache_clear()
        with pytest.warns(UserWarning, match=reason) as caught:
            assert _api._forward_backend(pcm, None) == "torch"
            assert _api._forward_backend(pcm, None) == "torch"
        assert len(caught) == 1

        # An explicit request and strict automatic mode must both report the fault,
        # even if the bindings have recovered since we cached it.
        with pytest.raises(RuntimeError, match=reason):
            fused.frontend(pcm)
        with pytest.raises(RuntimeError, match=reason):
            _api._score(pcm[:1, None], pcm[1:, None], backend="cuda_fused")
        monkeypatch.setenv(fused._STRICT_ENV, "1")
        with pytest.raises(RuntimeError, match=reason):
            _api._forward_backend(pcm, None)
        assert attempts == 1 and calls == []

        # The same holds when an explicit or strict request is the first to see the fault.
        for request in (lambda: fused.frontend(pcm), lambda: _api._forward_backend(pcm, None)):
            fused.available.cache_clear()
            attempts = 0
            with pytest.raises(RuntimeError, match=reason):
                request()
        if once:
            fused.available.cache_clear()
            assert _api._forward_backend(pcm, None) == "cuda_fused"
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


def test_nvrtc_oom_and_event_record_error_propagate_without_warning_or_cache_poisoning(monkeypatch):
    """NVRTC_ERROR_OUT_OF_MEMORY, CUDA OOM, and Event().record() errors must never become _KernelLoadError."""
    target = torch.device("cuda", 0)
    driver_132 = SimpleNamespace(cuDriverGetVersion=lambda: (0, 13020))

    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    monkeypatch.setitem(
        sys.modules, "cuda.pathfinder", SimpleNamespace(DynamicLibNotFoundError=OSError)
    )

    try:
        # 1. NVRTC_ERROR_OUT_OF_MEMORY (status 1) in nvrtcCompileProgram propagates as
        # _NvrtcOutOfMemoryError (NOT _KernelLoadError) with no warning and no cache poisoning.
        fused._available_cache_clear()
        fused._kernels_cache_clear()
        nvrtc_oom, _ = _fake_nvrtc(version=(13, 2), archs=(90,), with_cubin=True)
        nvrtc_oom.nvrtcCompileProgram = lambda program, count, flags: (1,)
        monkeypatch.setitem(
            sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc_oom, driver=driver_132)
        )
        monkeypatch.setitem(
            sys.modules,
            "torch.cuda._utils",
            SimpleNamespace(_cuda_load_module=lambda binary, names: {n: f"k:{n}" for n in names}),
        )
        assert fused.available(target) is True
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(fused._NvrtcOutOfMemoryError, match="out of memory") as exc_info:
                fused._kernels(target, walk=False)
        assert not isinstance(exc_info.value, fused._KernelLoadError)
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []
        assert target not in fused._load_failure_cache
        assert fused.available(target) is True

        # 2. NVRTC_ERROR_OUT_OF_MEMORY in nvrtcCreateProgram also propagates uncached.
        nvrtc_create_oom, _ = _fake_nvrtc(version=(13, 2), archs=(90,), with_cubin=True)
        nvrtc_create_oom.nvrtcCreateProgram = lambda *args: (1, None)
        monkeypatch.setitem(
            sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc_create_oom, driver=driver_132)
        )
        with pytest.raises(fused._NvrtcOutOfMemoryError, match="out of memory") as exc_info:
            fused._kernels(target, walk=False)
        assert not isinstance(exc_info.value, fused._KernelLoadError)
        assert target not in fused._load_failure_cache

        # 3. _cuda_load_module raising torch.cuda.OutOfMemoryError or "out of memory" propagates uncached.
        nvrtc_ok, _ = _fake_nvrtc(version=(13, 2), archs=(90,), with_cubin=True)
        monkeypatch.setitem(
            sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc_ok, driver=driver_132)
        )
        for oom_exc in (
            torch.cuda.OutOfMemoryError("CUDA out of memory"),
            RuntimeError("CUDA error: out of memory"),
        ):
            monkeypatch.setitem(
                sys.modules,
                "torch.cuda._utils",
                SimpleNamespace(_cuda_load_module=_raising(oom_exc)),
            )
            with pytest.raises(RuntimeError, match="out of memory") as exc_info:
                fused._kernels(target, walk=False)
            assert not isinstance(exc_info.value, fused._KernelLoadError)
            assert target not in fused._load_failure_cache
            assert fused.available(target) is True

        # Recovery after transient OOM clears succeeds without needing a cache clear.
        monkeypatch.setitem(
            sys.modules,
            "torch.cuda._utils",
            SimpleNamespace(_cuda_load_module=lambda binary, names: {n: f"k:{n}" for n in names}),
        )
        assert fused._kernels(target, walk=False) == ("k:fir", "k:resonate", "k:bank")

        # 4. torch.cuda.Event().record() error is outside the compile/load catch and propagates
        # as plain RuntimeError (NOT _KernelLoadError) without poisoning _load_failure_cache.
        fused._available_cache_clear()
        fused._kernels_cache_clear()

        class _DummyDeviceCtx:
            def __init__(self, dev):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        class _FailingEvent:
            def record(self, stream):
                raise RuntimeError("stream context bind fault")

        monkeypatch.setattr(torch.cuda, "device", _DummyDeviceCtx)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: object())
        monkeypatch.setattr(torch.cuda, "Event", _FailingEvent)
        with pytest.raises(RuntimeError, match="stream context bind fault") as exc_info:
            fused._kernels(target, walk=False)
        assert not isinstance(exc_info.value, fused._KernelLoadError)
        assert target not in fused._load_failure_cache
    finally:
        fused._available_cache_clear()
        fused._kernels_cache_clear()


def test_concurrent_failed_loads_deduplicate_under_lock_never_escape_auto_fallback_and_reset(
    monkeypatch,
):
    """Racing threads compile once, publish failure under lock, never escape auto fallback, and reset."""
    from torchzimtohrli import _alignment, _api

    target = torch.device("cuda", 0)
    n_threads = 8
    driver_132 = SimpleNamespace(cuDriverGetVersion=lambda: (0, 13020))

    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    monkeypatch.setitem(
        sys.modules, "cuda.pathfinder", SimpleNamespace(DynamicLibNotFoundError=OSError)
    )

    try:
        # 1. 8 threads race on cold _kernels(target) when _cuda_load_module fails.
        # Failure is published before releasing _key_lock so load_count == 1 (not 8).
        fused._available_cache_clear()
        fused._kernels_cache_clear()
        nvrtc_ok, _ = _fake_nvrtc(version=(13, 2), archs=(90,), with_cubin=True)
        load_lock = threading.Lock()
        load_count = 0

        def slow_failing_load(binary, names):
            nonlocal load_count
            with load_lock:
                load_count += 1
            time.sleep(0.03)
            raise RuntimeError("CUDA error: the provided PTX was compiled with an unsupported toolchain")

        monkeypatch.setitem(
            sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc_ok, driver=driver_132)
        )
        monkeypatch.setitem(
            sys.modules, "torch.cuda._utils", SimpleNamespace(_cuda_load_module=slow_failing_load)
        )

        assert fused.available(target) is True
        start = threading.Barrier(n_threads, timeout=10)
        caught_errors: list[BaseException | None] = [None] * n_threads

        def worker(idx: int) -> None:
            start.wait()
            try:
                fused._kernels(target, walk=False)
            except BaseException as exc:
                caught_errors[idx] = exc

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
            assert not thread.is_alive()

        assert load_count == 1
        assert all(isinstance(err, fused._KernelLoadError) for err in caught_errors)
        assert fused.available(target) is False
        assert target in fused._load_failure_cache

        # 2. Thread A passed availability check before Thread B cached the failure,
        # then enters frontend() / _cuda_walk(): both must raise _KernelLoadError
        # (subclass of RuntimeError) so _score(backend="auto") still falls back cleanly.
        class _FakeCudaTensor(torch.Tensor):
            @property
            def is_cuda(self) -> bool:
                return True

            @property
            def device(self) -> torch.device:
                return target

        fake_pcm = torch.zeros((2, 32), dtype=torch.float32).as_subclass(_FakeCudaTensor)
        with pytest.raises(fused._KernelLoadError, match="unsupported toolchain"):
            fused.frontend(fake_pcm)

        fake_local = torch.zeros((2, 4, 4), dtype=torch.float64).as_subclass(_FakeCudaTensor)
        with pytest.raises(fused._KernelLoadError, match="unsupported toolchain"):
            _alignment._cuda_walk(fake_local)

        # 3. Cache reset via available.cache_clear() and _kernels.cache_clear() both recover cleanly.
        monkeypatch.setitem(
            sys.modules,
            "torch.cuda._utils",
            SimpleNamespace(_cuda_load_module=lambda binary, names: {n: f"k:{n}" for n in names}),
        )
        fused.available.cache_clear()
        assert target not in fused._load_failure_cache
        assert fused.available(target) is True
        assert fused._kernels(target, walk=False) == ("k:fir", "k:resonate", "k:bank")

        # Record a failure again and verify _kernels.cache_clear() also restores availability.
        fused._record_load_failure(target, "synthetic cached failure")
        assert fused.available(target) is False
        fused._kernels.cache_clear()
        assert target not in fused._load_failure_cache
        assert fused.available(target) is True

        # 4. Walk-only load failure path in _api._score: frontend succeeds, align(..., fused=True)
        # raises _KernelLoadError -> backend="auto" falls back cleanly to eager align with 1 warning,
        # while backend="cuda_fused" and TORCHZIMTOHRLI_STRICT_CUDA_FUSED=1 raise RuntimeError.
        fused._available_cache_clear()
        fused._kernels_cache_clear()
        monkeypatch.delenv(fused._STRICT_ENV, raising=False)
        plain_ref = torch.linspace(-0.5, 0.5, 4096, dtype=torch.float32).view(1, 1, -1)
        plain_est = (plain_ref * 0.65).contiguous()
        expected, _ = _api._score(plain_ref, plain_est, backend="torch")
        real_align = _api.align
        real_drive = _api.drive
        real_frame_energy = _api.frame_energy

        def stub_frontend(pcm):
            sig = real_drive(pcm)
            return sig, real_frame_energy(sig)

        def fail_fused_align(a, b, *, fused=False):
            if fused:
                raise fused_mod_err
            return real_align(a, b, fused=False)

        fused_mod_err = fused._KernelLoadError(
            "cuda_fused failed to compile or load kernels for sm_90 "
            "(CUDA driver 13.0, NVRTC 13.2): walk PTX load fault"
        )
        monkeypatch.setattr(_api, "_forward_backend", lambda pcm, chunk_size: "cuda_fused")
        monkeypatch.setattr(fused, "frontend", stub_frontend)
        monkeypatch.setattr(_api, "align", fail_fused_align)

        with warnings.catch_warnings(record=True) as caught_walk:
            warnings.simplefilter("always")
            walk_auto, _ = _api._score(plain_ref, plain_est, backend="auto")
            walk_auto_2, _ = _api._score(plain_ref, plain_est, backend="auto")
        assert torch.equal(walk_auto, expected) and torch.equal(walk_auto_2, expected)
        walk_msgs = [str(w.message) for w in caught_walk if issubclass(w.category, UserWarning)]
        assert len(walk_msgs) == 1
        assert "sm_90" in walk_msgs[0] and "walk PTX load fault" in walk_msgs[0]

        with pytest.raises(RuntimeError, match="walk PTX load fault"):
            _api._score(plain_ref, plain_est, backend="cuda_fused")
        with monkeypatch.context() as patch:
            patch.setenv(fused._STRICT_ENV, "1")
            with pytest.raises(RuntimeError, match="walk PTX load fault"):
                _api._score(plain_ref, plain_est, backend="auto")
    finally:
        fused._available_cache_clear()
        fused._kernels_cache_clear()


@cuda
def test_real_cuda_concurrent_auto_load_failure_warns_once_and_falls_back_on_all_threads(
    monkeypatch,
):
    from torch.cuda import _utils

    signal = torch.linspace(-0.5, 0.5, 4096, device="cuda")
    baseline = zimtohrli(signal, signal, backend="torch")
    n_threads = 8
    load_lock = threading.Lock()
    load_count = 0

    def slow_failing_load(binary, names):
        nonlocal load_count
        with load_lock:
            load_count += 1
        time.sleep(0.03)
        raise RuntimeError("CUDA error: the provided PTX was compiled with an unsupported toolchain")

    try:
        fused._available_cache_clear()
        fused._kernels_cache_clear()
        monkeypatch.delenv(fused._STRICT_ENV, raising=False)
        monkeypatch.setattr(_utils, "_cuda_load_module", slow_failing_load)

        start = threading.Barrier(n_threads, timeout=15)
        outputs: list[torch.Tensor | None] = [None] * n_threads
        errors: list[BaseException] = []

        def worker(idx: int) -> None:
            try:
                start.wait()
                outputs[idx] = zimtohrli(signal, signal, backend="auto")
            except BaseException as exc:
                errors.append(exc)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
                assert not thread.is_alive()

        assert errors == []
        assert load_count == 1
        assert all(out is not None and torch.equal(out, baseline) for out in outputs)
        user_warnings = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 1
        assert "unsupported toolchain" in user_warnings[0]
        assert fused.available(signal.device) is False
    finally:
        fused._available_cache_clear()
        fused._kernels_cache_clear()


def test_cached_walk_failure_in_fused_chunks_respects_auto_strict_explicit_and_ineligible_shapes(
    monkeypatch,
):
    """A cached walk failure between frontend and align() falls back in auto, raises in strict/explicit, and preserves eager selection for ineligible shapes."""
    from torchzimtohrli import _alignment, _api

    target = torch.device("cuda", 0)
    cached_reason = (
        "cuda_fused failed to compile or load kernels for sm_90 "
        "(CUDA driver 13.0, NVRTC 13.2): cached walk load failure"
    )

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

        @property
        def device(self) -> torch.device:
            return target

    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    try:
        fused._available_cache_clear()
        fused._kernels_cache_clear()
        monkeypatch.delenv(fused._STRICT_ENV, raising=False)

        # Eligible walk shape [lanes=1, frames=4, bins=128]: once a walk failure is published
        # on target, _fused_chunks raises _KernelLoadError rather than silently returning ().
        fused._record_load_failure(target, cached_reason)
        elig_a = torch.zeros((1, 4, 128), dtype=torch.float32).as_subclass(_FakeCudaTensor)
        elig_b = torch.zeros((1, 4, 128), dtype=torch.float32).as_subclass(_FakeCudaTensor)
        with pytest.raises(fused._KernelLoadError, match="cached walk load failure"):
            _alignment._fused_chunks(elig_a, elig_b, fused=True)
        with pytest.raises(fused._KernelLoadError, match="cached walk load failure"):
            _alignment.align(elig_a, elig_b, fused=True)

        # Ineligible walk shapes (frames == 1, bins != 128, or grad-requiring) still select
        # ordinary eager alignment without raising _KernelLoadError.
        one_frame = torch.zeros((1, 1, 128), dtype=torch.float32).as_subclass(_FakeCudaTensor)
        assert _alignment._fused_chunks(one_frame, one_frame, fused=True) == ()
        bad_bins = torch.zeros((1, 4, 64), dtype=torch.float32).as_subclass(_FakeCudaTensor)
        assert _alignment._fused_chunks(bad_bins, bad_bins, fused=True) == ()
        grad_a = torch.zeros((1, 4, 128), dtype=torch.float32, requires_grad=True).as_subclass(
            _FakeCudaTensor
        )
        assert _alignment._fused_chunks(grad_a, elig_b, fused=True) == ()

        # End-to-end _score() race: frontend succeeds (and during frontend, another thread
        # publishes a walk load failure), then real _alignment.align() / _fused_chunks() runs.
        fused._available_cache_clear()
        fused._kernels_cache_clear()
        plain_ref = torch.linspace(-0.5, 0.5, 4096, dtype=torch.float32).view(1, 1, -1)
        plain_est = (plain_ref * 0.65).contiguous()
        expected, _ = _api._score(plain_ref, plain_est, backend="torch")
        real_drive = _api.drive
        real_frame_energy = _api.frame_energy
        real_align = _alignment.align
        real_rolling = _alignment._rolling

        def frontend_then_publish_walk_failure(pcm):
            sig = real_drive(pcm)
            energy = real_frame_energy(sig)
            # Simulate concurrent Thread A failing walk load before Thread B reaches align().
            fused._record_load_failure(target, cached_reason)
            return sig, energy

        def align_via_real_fused_chunks(a, b, *, fused=False):
            if fused:
                return real_align(
                    a.as_subclass(_FakeCudaTensor),
                    b.as_subclass(_FakeCudaTensor),
                    fused=True,
                )
            return real_align(a, b, fused=False)

        monkeypatch.setattr(_api, "_forward_backend", lambda pcm, chunk_size: "cuda_fused")
        monkeypatch.setattr(fused, "frontend", frontend_then_publish_walk_failure)
        monkeypatch.setattr(_api, "align", align_via_real_fused_chunks)
        monkeypatch.setattr(
            _alignment,
            "_rolling",
            lambda a, b, grids=None: real_rolling(
                a.as_subclass(torch.Tensor), b.as_subclass(torch.Tensor), grids
            ),
        )

        # Automatic mode falls back cleanly to eager alignment with strictly 1 UserWarning.
        with warnings.catch_warnings(record=True) as caught_walk:
            warnings.simplefilter("always")
            first, _ = _api._score(plain_ref, plain_est, backend="auto")
            second, _ = _api._score(plain_ref, plain_est, backend="auto")
        assert torch.equal(first, expected) and torch.equal(second, expected)
        walk_msgs = [str(w.message) for w in caught_walk if issubclass(w.category, UserWarning)]
        assert len(walk_msgs) == 1
        assert "sm_90" in walk_msgs[0] and "cached walk load failure" in walk_msgs[0]

        # Explicit backend="cuda_fused" must raise RuntimeError instead of silently using _rolling.
        with pytest.raises(RuntimeError, match="cached walk load failure"):
            _api._score(plain_ref, plain_est, backend="cuda_fused")

        # Strict mode (TORCHZIMTOHRLI_STRICT_CUDA_FUSED=1) must also raise RuntimeError on auto.
        with monkeypatch.context() as patch:
            patch.setenv(fused._STRICT_ENV, "1")
            with pytest.raises(RuntimeError, match="cached walk load failure"):
                _api._score(plain_ref, plain_est, backend="auto")
    finally:
        fused._available_cache_clear()
        fused._kernels_cache_clear()
