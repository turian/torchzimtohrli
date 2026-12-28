"""Regression tests for metric state, pre-reshape validation, CUDA dispatch and provenance."""

from __future__ import annotations

import base64
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from types import SimpleNamespace
import venv
import zipfile

import pytest
import torch
from torch.autograd import forward_ad

from examples.batched_backward import backward_batch
from metrics_requirement_cases import ACCEPTED, REJECTED
from torchzimtohrli import _alignment, _api, _cuda_fused, _filterbank
from torchzimtohrli._api import distance, distance_batch
from torchzimtohrli.functional import zimtohrli

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
requires_metrics = pytest.mark.skipif(not HAS_TORCHMETRICS, reason="requires torchzimtohrli[metrics]")


def _pairs():
    target = torch.linspace(-0.75, 0.75, 96)
    preds = torch.stack([target, torch.zeros_like(target), target.roll(17)])
    return preds, target.expand_as(preds)


class _NoReshape(torch.Tensor):
    def reshape(self, *args, **kwargs):
        raise AssertionError("reshape must not materialize operands before validation")


# 1. Pre-validation .reshape() allocation blowup (functional.py)

# Materializing a (32, 2, 384000) float32 view takes 98 MB.
_REJECTION_BYTES = 1 << 20


def _allocated_bytes(call):
    """Sum the CPU tensor memory that call allocates, freed or not."""
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        call()
    # self_cpu_memory_usage counts each allocation once, under the op that made it.
    return sum(max(event.self_cpu_memory_usage, 0) for event in profile.events())


def test_allocation_when_rejecting_expanded_views():
    plain = torch.zeros(1).expand(32, 2, 384_000)
    grad = torch.zeros(1).expand(32, 2, 384_000).requires_grad_()
    nan = torch.tensor(float("nan")).expand(32, 2, 384_000)
    wide = torch.zeros(1, dtype=torch.float64).expand(32, 2, 384_000)

    def rejected(preds, target, error, match):
        def call():
            with pytest.raises(error, match=match):
                zimtohrli(preds, target)
        return _allocated_bytes(call)

    full = 32 * 2 * 384_000 * 4
    # The control: a copy of the view must be measured.
    assert _allocated_bytes(plain.contiguous) >= full
    assert rejected(grad, plain, ValueError, "autograd requires") < _REJECTION_BYTES
    assert rejected(wide, wide, TypeError, "dtype torch.float32") < _REJECTION_BYTES
    assert rejected(plain, plain[:1], RuntimeError, "same shape") < _REJECTION_BYTES
    # Reading sample values copies an expanded view (measured: two copies on torch's
    # CPU aminmax). Only the metadata rejections above allocate next to nothing.
    assert rejected(nan, plain, ValueError, "finite samples") <= 2 * full + _REJECTION_BYTES


def test_functional_rejects_expanded_views_without_reshape():
    grad_preds = torch.zeros(1).expand(32, 2, 384_000).as_subclass(_NoReshape).requires_grad_()
    plain = torch.zeros(1).expand(32, 2, 384_000).as_subclass(_NoReshape)
    with pytest.raises(ValueError, match="autograd requires"):
        zimtohrli(grad_preds, plain)

    complex_view = torch.zeros(1, dtype=torch.complex128).expand(32, 2, 384_000).as_subclass(_NoReshape)
    with pytest.raises(TypeError, match="dtype torch.float32"):
        zimtohrli(complex_view, complex_view)

    meta_view = torch.empty(1, device="meta").expand(32, 2, 384_000).as_subclass(_NoReshape)
    with pytest.raises(ValueError, match="same device"):
        zimtohrli(plain, meta_view)
    with pytest.raises(ValueError, match="CPU or CUDA"):
        zimtohrli(meta_view, meta_view)

    nan_view = torch.tensor(float("nan")).expand(32, 2, 384_000).as_subclass(_NoReshape)
    with pytest.raises(ValueError, match="finite samples"):
        zimtohrli(nan_view, plain)

    with torch.no_grad(), forward_ad.dual_level():
        dual = (
            forward_ad.make_dual(torch.zeros(1), torch.ones(1))
            .expand(32, 2, 384_000)
            .as_subclass(_NoReshape)
        )
        with pytest.raises(ValueError, match="autograd requires"):
            zimtohrli(dual, plain)


# 2. Zimtohrli BaseException recovery (metric.py)


@requires_metrics
@pytest.mark.parametrize("use_forward", [False, True])
def test_keyboard_interrupt_restores_metric_state_and_grad_flag(use_forward):
    from torchzimtohrli import Zimtohrli

    interrupt = KeyboardInterrupt("interrupted during scoring")

    class _InterruptOnFlatten(torch.Tensor):
        def flatten(self, *args, **kwargs):
            raise interrupt

    preds, target = _pairs()
    metric = Zimtohrli()
    metric.update(preds[:2], target[:2])
    cached = metric.compute()
    previous_sum = metric.sum_distance.clone()
    call = metric if use_forward else metric.update

    with pytest.raises(KeyboardInterrupt) as raised:
        call(preds[2].as_subclass(_InterruptOnFlatten), target[2])
    assert raised.value is interrupt
    assert metric.update_count == 1
    assert metric.total.item() == 2
    torch.testing.assert_close(metric.sum_distance, previous_sum, rtol=0, atol=0)
    assert metric._computed is cached
    assert metric._enable_grad is False

    # A subsequent update() with requires_grad=True must not attach autograd to sum_distance.
    tracked = preds[2].clone().requires_grad_()
    metric.update(tracked, target[2])
    assert metric.sum_distance.requires_grad is False
    assert metric.update_count == 2 and metric.total.item() == 3
    torch.testing.assert_close(metric.compute(), zimtohrli(preds, target).mean())


@requires_metrics
def test_keyboard_interrupt_during_compute_sync_restores_state():
    from torchzimtohrli import Zimtohrli

    interrupt = KeyboardInterrupt("interrupted during gather")
    failing = False

    def gather(value, group):
        if failing and not value.is_floating_point():
            raise interrupt
        return [value]

    preds, target = _pairs()
    metric = Zimtohrli(distributed_available_fn=lambda: True, dist_sync_fn=gather)
    metric.update(preds[:2], target[:2])
    previous_sum = metric.sum_distance.clone()
    failing = True
    with pytest.raises(KeyboardInterrupt) as raised:
        metric.compute()
    assert raised.value is interrupt
    assert metric.update_count == 1 and metric.total.item() == 2
    torch.testing.assert_close(metric.sum_distance, previous_sum, rtol=0, atol=0)
    assert metric._cache is None
    assert metric._enable_grad is False
    failing = False
    torch.testing.assert_close(metric.compute(), (previous_sum / 2).to(torch.float32))


# 3. Forward-mode AD leakage, inference_mode pollution, and float64 accumulator (metric.py)


@requires_metrics
@pytest.mark.parametrize("use_forward", [False, True])
def test_forward_ad_does_not_leak_tangents_into_metric_state(use_forward):
    from torchzimtohrli import Zimtohrli

    preds, target = _pairs()
    metric = Zimtohrli()
    call = metric if use_forward else metric.update

    with forward_ad.dual_level():
        dual_preds = forward_ad.make_dual(preds[1:], torch.ones_like(preds[1:]))
        batch_val = call(dual_preds, target[1:])
        assert forward_ad.unpack_dual(metric.sum_distance).tangent is None
        if use_forward:
            tangent = forward_ad.unpack_dual(batch_val).tangent
            assert tangent is not None and torch.isfinite(tangent)
        metric.update(preds[:1], target[:1])
        mean = metric.compute()
        assert forward_ad.unpack_dual(mean).tangent is None
        torch.testing.assert_close(mean, zimtohrli(preds, target).mean())


@requires_metrics
@pytest.mark.parametrize("use_forward", [False, True])
@pytest.mark.parametrize("sync_on_step", [False, True])
def test_inference_mode_leaves_non_inference_metric_state(use_forward, sync_on_step):
    from torchzimtohrli import Zimtohrli

    preds, target = _pairs()
    metric = Zimtohrli(dist_sync_on_step=sync_on_step)
    call = metric if use_forward else metric.update

    with torch.inference_mode():
        call(preds[:2], target[:2])
    assert not metric.sum_distance.is_inference()
    assert not metric.total.is_inference()
    # In-place updates (as in distributed reductions or merges) must succeed outside inference_mode.
    metric.sum_distance.add_(0.0)
    metric.total.add_(0)

    with torch.inference_mode():
        metric.reset()
    assert not metric.sum_distance.is_inference()
    assert not metric.total.is_inference()
    metric.sum_distance.add_(0.0)
    metric.total.add_(0)


@requires_metrics
def test_float64_accumulator_preserves_small_updates_past_5000():
    from torchzimtohrli import Zimtohrli

    target = torch.linspace(-0.75, 0.75, 96)
    preds = target.clone()
    preds[48] += 0.1
    small = zimtohrli(preds, target).item()
    assert 0 < small < 2e-4

    metric = Zimtohrli()
    assert metric.sum_distance.dtype == torch.float64
    metric.sum_distance.fill_(5000.0)
    metric.total.fill_(5000)
    metric.update(preds, target)
    assert metric.sum_distance.item() > 5000.0
    assert metric.compute().dtype == torch.float32


# 4. Forward-mode AD budget guard (_inputs.py)


def test_forward_ad_respects_grad_lane_sample_limit():
    x = torch.zeros(16_385)
    with torch.no_grad(), forward_ad.dual_level():
        dual = forward_ad.make_dual(x, torch.ones_like(x))
        with pytest.raises(ValueError, match="autograd requires"):
            distance(dual, x)
        with pytest.raises(ValueError, match="autograd requires"):
            distance(x, dual)
        with pytest.raises(ValueError, match="autograd requires"):
            distance_batch(dual[None, None], x[None, None])
        with pytest.raises(ValueError, match="autograd requires"):
            zimtohrli(dual, x)
        with pytest.raises(ValueError, match="autograd requires"):
            zimtohrli(x, dual)

    with pytest.raises(ValueError, match="autograd requires"):
        torch.func.jvp(lambda p: zimtohrli(p, x), (x,), (torch.ones_like(x),))


# 5. _cuda_fused device normalization, resolve_neg(), and align(..., fused=True) availability


def test_normalize_device_resolves_current_cuda_index_and_cache_keys(monkeypatch):
    current = 0
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)

    assert _cuda_fused._normalize_device(torch.device("cuda")) == torch.device("cuda", 0)
    assert _cuda_fused._normalize_device(torch.device("cuda", 2)) == torch.device("cuda", 2)
    assert _cuda_fused._normalize_device(torch.device("cpu")) == torch.device("cpu")

    current = 1
    assert _cuda_fused._normalize_device(torch.device("cuda")) == torch.device("cuda", 1)

    # Verify available() does not reuse a stale unindexed cuda:0 cache entry after switching devices.
    class _MissingLib(RuntimeError):
        pass

    nvrtc = SimpleNamespace(
        nvrtcVersion=lambda: (0, 13, 2),
        nvrtcGetSupportedArchs=lambda: (0, [89]),
        nvrtcCreateProgram=pytest.fail, nvrtcCompileProgram=pytest.fail,
        nvrtcGetPTXSize=pytest.fail, nvrtcGetPTX=pytest.fail, nvrtcDestroyProgram=pytest.fail,
    )
    driver = SimpleNamespace(cuDriverGetVersion=lambda: (0, 13020))
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with monkeypatch.context() as patch:
        patch.setattr(
            torch.cuda, "current_device", lambda: pytest.fail("current_device called without CUDA")
        )
        _cuda_fused.available.cache_clear()
        assert _cuda_fused.available(torch.device("cuda")) is False
        assert _cuda_fused.available.__wrapped__(torch.device("cuda")) is False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability",
        lambda device: (8, 9) if device.index == 0 else (7, 0),
    )
    monkeypatch.setitem(sys.modules, "cuda.pathfinder", SimpleNamespace(DynamicLibNotFoundError=_MissingLib))
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc, driver=driver))
    monkeypatch.setitem(sys.modules, "torch.cuda._utils", SimpleNamespace(_cuda_load_module=pytest.fail))
    _cuda_fused.available.cache_clear()
    try:
        current = 0
        assert _cuda_fused.available(torch.device("cuda")) is True
        current = 1
        assert _cuda_fused.available(torch.device("cuda")) is False
    finally:
        _cuda_fused.available.cache_clear()

    # Verify _kernels() does not return stale cuda:0 handles after switching current device.
    loaded_devices = []

    def fake_load_module(ptx, names):
        loaded_devices.append(current)
        return {name: f"{name}@cuda:{current}" for name in names}

    nvrtc_compile = SimpleNamespace(
        nvrtcVersion=lambda: (0, 13, 2),
        nvrtcGetSupportedArchs=lambda: (0, [70, 89]),
        nvrtcCreateProgram=lambda *args: (0, object()),
        nvrtcCompileProgram=lambda *args: (0,),
        nvrtcGetPTXSize=lambda prog: (0, 4),
        nvrtcGetPTX=lambda prog, buf: (0,),
        nvrtcDestroyProgram=lambda prog: (0,),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setitem(
        sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=nvrtc_compile, driver=driver)
    )
    monkeypatch.setitem(
        sys.modules, "torch.cuda._utils", SimpleNamespace(_cuda_load_module=fake_load_module)
    )
    # Skip context binding, which a mocked compile cannot do on a GPU host.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _cuda_fused._kernels.cache_clear()
    try:
        current = 0
        k0 = _cuda_fused._kernels(torch.device("cuda"))
        current = 1
        k1 = _cuda_fused._kernels(torch.device("cuda"))
        assert [k.__wrapped__ for k in k0] != [k.__wrapped__ for k in k1]
        assert loaded_devices == [0, 1]
    finally:
        _cuda_fused._kernels.cache_clear()


def test_cuda_fused_frontend_resolves_neg_views(monkeypatch):
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

        @property
        def device(self) -> torch.device:
            return torch.device("cuda", 0)

        def new_tensor(self, data, *args, **kwargs):
            return torch.tensor(data, dtype=self.dtype).as_subclass(_FakeCudaTensor)

        def new_empty(self, *size, **kwargs):
            return torch.empty(*size, dtype=kwargs.get("dtype", self.dtype)).as_subclass(_FakeCudaTensor)

        def resolve_neg(self):
            return super().resolve_neg().as_subclass(_FakeCudaTensor)

    base = torch.ones((2, 32), dtype=torch.float32)
    neg = base._neg_view().as_subclass(_FakeCudaTensor)
    assert neg.is_contiguous() and neg.is_neg()

    captured = []

    def fake_fir(*, grid, block, args):
        captured.append(args[0])

    def noop_kernel(*, grid, block, args):
        pass

    coeff = tuple(
        torch.zeros(length, dtype=torch.float32).as_subclass(_FakeCudaTensor)
        for length in (128, 128, 128, 128, 564, 564)
    )
    monkeypatch.setattr(_cuda_fused, "available", lambda device: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(_filterbank, "_coefficients", lambda device: coeff)
    monkeypatch.setattr(_cuda_fused, "_kernels", lambda device: (fake_fir, noop_kernel, noop_kernel))

    _cuda_fused.frontend(neg)
    assert len(captured) == 1
    assert not captured[0].is_neg()
    torch.testing.assert_close(captured[0].as_subclass(torch.Tensor), -base)


def test_align_fused_checks_availability_before_cuda_walk(monkeypatch):
    class _FakeCudaSpec(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

        @property
        def device(self) -> torch.device:
            return torch.device("cuda", 0)

        def new_empty(self, *size, **kwargs):
            return torch.empty(*size, dtype=kwargs.get("dtype", self.dtype)).as_subclass(_FakeCudaSpec)

        def new_zeros(self, *size, **kwargs):
            return torch.zeros(*size, dtype=kwargs.get("dtype", self.dtype)).as_subclass(_FakeCudaSpec)

    a = torch.zeros((2, 4, 128), dtype=torch.float32)
    b = a.clone()
    a[0, 2:, 0] = 1.0
    b[0, 1, 0] = 1.0
    expected_paths, expected_lengths = _alignment.align(a, b)

    monkeypatch.setattr(_cuda_fused, "available", lambda device: False)
    monkeypatch.setitem(sys.modules, "cuda.bindings", None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())

    # Replace _rolling temporarily only to observe fallback on CPU backing tensors.
    called_rolling = []
    real_rolling = _alignment._rolling

    def observe_rolling(ref, est, grids=None):
        called_rolling.append(True)
        return real_rolling(ref.as_subclass(torch.Tensor), est.as_subclass(torch.Tensor), grids)

    monkeypatch.setattr(_alignment, "_rolling", observe_rolling)

    paths, lengths = _alignment.align(
        a.as_subclass(_FakeCudaSpec), b.as_subclass(_FakeCudaSpec), fused=True
    )
    assert called_rolling == [True]
    assert torch.equal(paths, expected_paths)
    assert torch.equal(lengths, expected_lengths)

    # Direct _cuda_walk with unavailable bindings must raise a clear RuntimeError, not ModuleNotFoundError.
    local = torch.zeros((2, 4, 4), dtype=torch.float64).as_subclass(_FakeCudaSpec)
    with pytest.raises(RuntimeError, match="compatible CUDA bindings"):
        _alignment._cuda_walk(local)


# 6a. tools/verification/verify_wheel.py provenance checks and dynamic paths/version


def _record_line(path: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{path},sha256={digest},{len(data)}\n"


def _make_fake_venv(
    tmp_path: Path,
    version: str,
    archive_info: dict,
    *,
    meta_extra: str | None = None,
    wheel_has_metadata: bool = True,
):
    env_dir = tmp_path / "venv"
    venv.EnvBuilder(symlinks=True, with_pip=False).create(env_dir)
    name = "torchzimtohrli"
    dist_info = f"{name}-{version}.dist-info"
    init_bytes = b'"""test wheel."""\n'
    if meta_extra is None:
        meta_extra = (
            "Provides-Extra: metrics\n"
            "Requires-Dist: torch>=2.4.0 ; python_full_version < '3.15'\n"
            "Requires-Dist: torch>=2.15 ; python_full_version >= '3.15'\n"
            "Requires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n"
        )
    meta_bytes = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{meta_extra}".encode()
    wheel_meta = b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    entries = {
        f"{name}/__init__.py": init_bytes,
        f"{dist_info}/METADATA": meta_bytes,
        f"{dist_info}/WHEEL": wheel_meta,
    }
    if not wheel_has_metadata:  # The installed copy stays, so only the archive lacks it.
        del entries[f"{dist_info}/METADATA"]
    record_path = f"{dist_info}/RECORD"
    record_text = "".join(_record_line(k, v) for k, v in entries.items()) + f"{record_path},,\n"
    entries[record_path] = record_text.encode()

    wheel_path = env_dir / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel_path, "w") as archive:
        for member, payload in entries.items():
            archive.writestr(member, payload)
    pin = hashlib.sha256(wheel_path.read_bytes()).hexdigest()

    purelib = Path(
        sysconfig.get_path("purelib", vars={"base": str(env_dir), "platbase": str(env_dir)})
    )
    for member, payload in entries.items():
        target = purelib / member
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    if not wheel_has_metadata:
        (purelib / dist_info / "METADATA").write_bytes(meta_bytes)
    direct_url = purelib / dist_info / "direct_url.json"
    direct_url.write_text(json.dumps({"url": wheel_path.as_uri(), "archive_info": archive_info}))
    return env_dir, pin, direct_url, wheel_path


def test_verify_wheel_provenance_checks_and_dynamic_version(tmp_path):
    from tools.verification import verify_wheel

    script = Path(__file__).resolve().parents[1] / "tools/verification/verify_wheel.py"
    env_dir, pin, direct_url, wheel_path = _make_fake_venv(
        tmp_path, "9.9.9", {"hashes": {"sha256": "placeholder"}}
    )
    python = env_dir / "bin/python"

    def run_check(archive_info):
        direct_url.write_text(json.dumps({"url": wheel_path.as_uri(), "archive_info": archive_info}))
        return subprocess.run(
            [str(python), "-IB", str(script), "--check-only"],
            env={
                "PATH": os.environ.get("PATH", ""),
                "VIRTUAL_ENV": str(env_dir),
                "ZIMT_WHEEL_SHA256": pin,
            },
            capture_output=True,
            text=True,
            timeout=10,
        )

    for valid in (
        {},  # uv writes archive_info={} for local file:// wheels; verified on disk against pin.
        {"hashes": {"sha256": pin}},
        {"hash": f"sha256={pin}"},
        {"hash": f"sha256={pin}", "hashes": {"sha256": pin}},
    ):
        res = run_check(valid)
        assert res.returncode == 0, res.stderr

    for invalid in (
        None,
        {"unexpected": True},
        {"hashes": {}},
        {"hashes": {"md5": "0" * 32}},
        {"hashes": "not-a-dict"},
        {"hash": f"sha256={pin}", "hashes": {}},
        {"hash": "sha256=" + "0" * 64, "hashes": {"sha256": pin}},
    ):
        res = run_check(invalid)
        assert res.returncode == 2, f"expected failure for {invalid!r}, got stdout={res.stdout!r}"
        assert res.stderr == "wrong recorded digest\n"

    # Empty archive_info={} must still reject non-file:// URLs, wrong pins, or symlink targets.
    assert verify_wheel._recorded_sha256_matches({}, pin, url=wheel_path.as_uri(), wheel=wheel_path)
    assert not verify_wheel._recorded_sha256_matches(
        {}, pin, url="https://example.com/torchzimtohrli-9.9.9-py3-none-any.whl", wheel=wheel_path
    )
    assert not verify_wheel._recorded_sha256_matches(
        {}, "0" * 64, url=wheel_path.as_uri(), wheel=wheel_path
    )
    assert not verify_wheel._recorded_sha256_matches({}, pin)
    linked = tmp_path / "linked.whl"
    linked.symlink_to(wheel_path)
    assert not verify_wheel._recorded_sha256_matches({}, pin, url=linked.as_uri(), wheel=linked)

    # The wheel is hashed once, although uv's empty archive_info names it again.
    count = (
        "import hashlib, runpy, sys; real = hashlib.file_digest; "
        "hashlib.file_digest = lambda *a: (print('hashed'), real(*a))[1]; "
        "sys.argv = [sys.argv[1], '--check-only']; runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    direct_url.write_text(json.dumps({"url": wheel_path.as_uri(), "archive_info": {}}))
    res = subprocess.run(
        [str(python), "-IB", "-c", count, str(script)],
        env={"PATH": os.environ.get("PATH", ""), "VIRTUAL_ENV": str(env_dir), "ZIMT_WHEEL_SHA256": pin},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout == "hashed\n"
    assert not verify_wheel._recorded_sha256_matches(
        {}, pin, url=wheel_path.as_uri(), wheel=wheel_path, digest="0" * 64
    )

    # Reject wheels whose METADATA omits Provides-Extra: metrics or requires torchmetrics unconditionally.
    torch_reqs = (
        "Requires-Dist: torch>=2.4.0 ; python_full_version < '3.15'\n"
        "Requires-Dist: torch>=2.15 ; python_full_version >= '3.15'\n"
    )
    metrics_req = "Requires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n"
    for case, bad_meta in (
        ("unconditional", "Provides-Extra: metrics\n" + torch_reqs + "Requires-Dist: torchmetrics>=1.9\n"),
        ("missing-extra", torch_reqs + metrics_req),
        ("unsafe-worker", "Provides-Extra: metrics\n" + torch_reqs.replace("2.15", "2.14.1") + metrics_req),
    ):
        bad_env, bad_pin, _, _ = _make_fake_venv(tmp_path / case, "9.9.9", {}, meta_extra=bad_meta)
        res = subprocess.run(
            [str(bad_env / "bin/python"), "-IB", str(script), "--check-only"],
            env={
                "PATH": os.environ.get("PATH", ""),
                "VIRTUAL_ENV": str(bad_env),
                "ZIMT_WHEEL_SHA256": bad_pin,
            },
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert res.returncode == 2, f"expected METADATA rejection for {case}"
        assert res.stderr == "wrong wheel METADATA requirements\n"


def _check_fake_wheel(tmp_path: Path, **wheel) -> subprocess.CompletedProcess:
    script = Path(__file__).resolve().parents[1] / "tools/verification/verify_wheel.py"
    env_dir, pin, _, _ = _make_fake_venv(tmp_path, "9.9.9", {}, **wheel)
    return subprocess.run(
        [str(env_dir / "bin/python"), "-IB", str(script), "--check-only"],
        env={
            "PATH": os.environ.get("PATH", ""),
            "VIRTUAL_ENV": str(env_dir),
            "ZIMT_WHEEL_SHA256": pin,
        },
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_verify_wheel_rejects_a_wheel_without_metadata(tmp_path):
    res = _check_fake_wheel(tmp_path, wheel_has_metadata=False)
    assert (res.returncode, res.stderr) == (2, "wrong wheel METADATA requirements\n")


@pytest.mark.parametrize(
    "requirement,accepted",
    [*((line, True) for line in ACCEPTED), *((line, False) for line in REJECTED)],
)
def test_verify_wheel_shared_metrics_requirement_cases(tmp_path, requirement, accepted):
    res = _check_fake_wheel(tmp_path, meta_extra=(
        "Provides-Extra: metrics\n"
        "Requires-Dist: torch>=2.4.0 ; python_full_version < '3.15'\n"
        "Requires-Dist: torch>=2.15 ; python_full_version >= '3.15'\n"
        f"Requires-Dist: {requirement}\n"
    ))
    expected = (0, "") if accepted else (2, "wrong wheel METADATA requirements\n")
    assert (res.returncode, res.stderr) == expected


# 6b. Public scoring guards


def test_out_of_range_stereo_channel_refuses_the_batch():
    predictions, reference = _pairs()
    stereo = predictions[:2].unsqueeze(0).clone()
    stereo[0, 1, 45] = -1.25
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        distance_batch(reference[:2].unsqueeze(0), stereo, reduction="none")


def test_nonfinite_channel_distance_fails_the_batch(monkeypatch):
    predictions, reference = _pairs()
    assert torch.isfinite(zimtohrli(predictions, reference)).all()
    original = _api.nsim

    def inject_nonfinite(a, b, paths, lengths):
        similarity = original(a, b, paths, lengths).clone()
        similarity[1] = float("nan")
        return similarity

    monkeypatch.setattr(_api, "nsim", inject_nonfinite)
    with pytest.raises(FloatingPointError, match="nonfinite channel distance"):
        zimtohrli(predictions, reference)


# 6c. examples/batched_backward.py grad-enabled guard


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
def test_backward_batch_rejects_disabled_grad_before_scoring(monkeypatch, context):
    import examples.batched_backward as mod

    monkeypatch.setattr(mod, "zimtohrli", lambda *args, **kwargs: pytest.fail("zimtohrli called"))
    target = torch.zeros(16, 2, 32)
    preds = target.clone().requires_grad_()
    with context(), pytest.raises(RuntimeError, match="grad"):
        backward_batch(preds, target)
