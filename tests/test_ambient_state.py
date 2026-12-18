"""Process-wide settings neither change a CPU score nor change after scoring."""

import json
import subprocess
import sys
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager

import pytest
import torch

from torchzimtohrli import distance, distance_batch
from torchzimtohrli._resonator import drive
from torchzimtohrli.functional import zimtohrli

_T = 700  # One complete 564-sample frame and one partial frame.


def _pair() -> tuple[torch.Tensor, torch.Tensor]:
    """Four stereo examples, including inputs whose drive is subnormal."""
    g = torch.Generator().manual_seed(198)
    t = torch.arange(_T, dtype=torch.float32)
    noise = torch.rand(2, _T, generator=g) * 2 - 1
    tone = 0.5 * torch.sin(2 * torch.pi * 997 * t / 48_000)
    tiny = torch.zeros(2, _T)
    tiny[:, 40] = 2.0**-120  # The FIR taps scale this impulse below 2**-126.
    loud = torch.zeros(2, _T)
    loud[0, 0] = loud[1, -1] = 1.0
    reference = torch.stack((noise, tone.expand(2, -1), tiny, loud))
    estimate = torch.stack(
        (
            (noise + 0.05 * torch.randn(2, _T, generator=g)).clamp(-1, 1),
            torch.stack((tone.roll(7), 0.8 * tone)),
            torch.zeros(2, _T),
            0.5 * loud,
        )
    )
    return reference, estimate


REFERENCE, ESTIMATE = _pair()


def _score() -> torch.Tensor:
    return distance_batch(REFERENCE, ESTIMATE, reduction="none")


def _bits(values: torch.Tensor) -> list[int]:
    return values.detach().contiguous().view(torch.int32).flatten().tolist()


BASELINE = _bits(_score())


def _settings() -> dict[str, object]:
    return {
        "default_dtype": torch.get_default_dtype(),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "grad": torch.is_grad_enabled(),
        "inference": torch.is_inference_mode_enabled(),
        "autocast_cpu": torch.is_autocast_enabled("cpu"),
        "autocast_cpu_dtype": torch.get_autocast_dtype("cpu"),
        "rng": torch.get_rng_state(),
        "warning_filters": list(warnings.filters),
    }


def _same_settings(before: dict[str, object], after: dict[str, object]) -> None:
    assert before.keys() == after.keys()
    for key, value in before.items():
        other = after[key]
        same = torch.equal(value, other) if isinstance(value, torch.Tensor) else value == other
        assert same, f"{key} changed from {value!r} to {other!r}"


def _restore(before: dict[str, object]) -> None:
    """Restore every setting in a snapshot except inference mode and inter-op threads.

    Inference mode is only a context manager, and Torch fixes the inter-op
    thread count after the first parallel work. This file changes inference
    mode only inside context managers and never changes inter-op threads.
    Flush-denormal cannot be read, so we restore its default, off.
    """
    torch.set_default_dtype(before["default_dtype"])
    torch.set_num_threads(before["threads"])
    torch.use_deterministic_algorithms(
        before["deterministic"], warn_only=before["deterministic_warn_only"]
    )
    torch.set_grad_enabled(before["grad"])
    torch.set_autocast_enabled("cpu", before["autocast_cpu"])
    torch.set_autocast_dtype("cpu", before["autocast_cpu_dtype"])
    torch.set_flush_denormal(False)
    torch.set_rng_state(before["rng"])
    warnings.filters[:] = before["warning_filters"]


@pytest.fixture(autouse=True)
def _restore_process_settings() -> Iterator[None]:
    """Fail on a leaked setting after restoring the snapshot, as _restore describes."""
    before = _settings()
    try:
        yield
    finally:
        after = _settings()
        _restore(before)
        _same_settings(before, after)


def test_restore_undoes_imperative_changes_to_every_restorable_setting():
    before = _settings()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(before["threads"] + 1)
    torch.use_deterministic_algorithms(not before["deterministic"], warn_only=True)
    torch.set_grad_enabled(not before["grad"])
    torch.set_autocast_enabled("cpu", not before["autocast_cpu"])
    torch.set_autocast_dtype("cpu", torch.float16)
    torch.rand(1)
    warnings.simplefilter("error")
    changed = _settings()
    for key in before.keys() - {"inference", "interop_threads"}:
        with pytest.raises(AssertionError, match=key):
            _same_settings({key: before[key]}, {key: changed[key]})
    _restore(before)
    _same_settings(before, _settings())


@contextmanager
def _default_dtype(dtype: torch.dtype) -> Iterator[None]:
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        assert torch.tensor(0.5).dtype == dtype
        yield
    finally:
        torch.set_default_dtype(previous)


@contextmanager
def _threads(count: int) -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        assert torch.get_num_threads() == count
        yield
    finally:
        torch.set_num_threads(previous)


@contextmanager
def _deterministic() -> Iterator[None]:
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


AMBIENT: dict[str, Callable[[], AbstractContextManager]] = {
    "default-float64": lambda: _default_dtype(torch.float64),
    "default-float16": lambda: _default_dtype(torch.float16),
    "default-bfloat16": lambda: _default_dtype(torch.bfloat16),
    "deterministic": _deterministic,
    "autocast-cpu-bfloat16": lambda: torch.autocast("cpu", dtype=torch.bfloat16),
    "autocast-cpu-float16": lambda: torch.autocast("cpu", dtype=torch.float16),
    "no-grad": torch.no_grad,
    "inference-mode": torch.inference_mode,
    "enable-grad-inside-no-grad": lambda: _nested_grad(),
    # A device-less factory would land on meta and fail, as on CUDA with CPU inputs.
    "default-device-meta": lambda: torch.device("meta"),
    "float32-matmul-medium": lambda: _matmul_precision("medium"),
}


@contextmanager
def _matmul_precision(value: str) -> Iterator[None]:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(value)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def _nested_grad() -> Iterator[None]:
    with torch.no_grad(), torch.enable_grad():
        yield


@pytest.mark.parametrize("name", AMBIENT)
def test_ambient_setting_leaves_the_score_bitwise_unchanged(name):
    with AMBIENT[name]():
        scores = _score()
    assert scores.dtype == torch.float32
    assert _bits(scores) == BASELINE


def _clamp_boundary_zero() -> bool:
    """Return True when torch.clamp(0, 1) emits subgradient 0 at x == 1.0 (PyTorch >= 2.14)."""
    probe = torch.tensor(1.0, requires_grad=True)
    return torch.autograd.grad(probe.clamp(0, 1), probe)[0].item() == 0.0


_CLAMP_BOUNDARY_ZERO = _clamp_boundary_zero()


def test_default_device_catches_a_factory_without_a_device(monkeypatch):
    # Negative control for default-device-meta: drop one explicit device.
    arange = torch.arange
    monkeypatch.setattr(torch, "arange", lambda *a, device=None, **k: arange(*a, **k))
    # PyTorch <= 2.8 lazily imports sympy on first meta-device dispatch, which
    # prepends a SymPyDeprecationWarning filter. Restore filters after the probe.
    with warnings.catch_warnings(), torch.device("meta"), pytest.raises(
        (RuntimeError, NotImplementedError)
    ):
        _bits(_score())


@pytest.mark.parametrize(
    ("baseline_threads", "test_threads"),
    [
        pytest.param(2, 1, id="one-thread-vs-two"),
        pytest.param(4, 2, id="two-threads-vs-four"),
        pytest.param(1, 4, id="four-threads-vs-one"),
    ],
)
def test_intra_op_thread_count_leaves_the_score_bitwise_unchanged(
    baseline_threads: int, test_threads: int
):
    # Compare each intra-op thread count against a different explicit baseline
    # so no case repeats the host's default count. Because _dot32 uses a fixed
    # elementwise reduction tree, this characterizes thread-count invariance
    # rather than exercising a thread-sensitive reduction.
    assert baseline_threads != test_threads
    with _threads(baseline_threads):
        baseline = _bits(_score())
    with _threads(test_threads):
        scores = _score()
    assert scores.dtype == torch.float32
    assert _bits(scores) == baseline


def test_flush_denormal_reaches_the_drive_but_not_the_score():
    # Show that the setting is active on this CPU and changes an operand.
    # The flag is per thread, so we score on the calling thread only.
    tiny = REFERENCE[2, :1]
    with _threads(1), torch.no_grad():
        exact = drive(tiny)
        assert torch.set_flush_denormal(True), "flush-denormal is unsupported here"
        try:
            flushed = drive(tiny)
            scores = _score()
        finally:
            torch.set_flush_denormal(False)
    smallest = torch.finfo(torch.float32).smallest_normal
    assert ((exact != 0) & (exact.abs() < smallest)).any()
    assert not torch.equal(exact, flushed)
    assert _bits(scores) == BASELINE


def test_inference_tensors_and_parameters_score_like_plain_inputs():
    with torch.inference_mode():
        reference, estimate = REFERENCE.clone(), ESTIMATE.clone()
    assert reference.is_inference()
    assert _bits(distance_batch(reference, estimate, reduction="none")) == BASELINE
    parameter = torch.nn.Parameter(ESTIMATE.clone())
    with torch.no_grad(), torch.enable_grad():
        scores = distance_batch(REFERENCE, parameter, reduction="none")
    assert scores.requires_grad and _bits(scores) == BASELINE
    # An inference-mode estimate can still pair with a reference that needs
    # a gradient. The same object on both sides scores zero with a zero gradient.
    leaf = REFERENCE.clone().requires_grad_()
    scores = distance_batch(leaf, estimate, reduction="none")
    scores.sum().backward()
    assert _bits(scores) == BASELINE and torch.isfinite(leaf.grad).all()
    same = REFERENCE[:1].clone().requires_grad_()
    zero = distance_batch(same, same)
    zero.sum().backward()
    assert zero.eq(0).all() and torch.isfinite(same.grad).all()
    if _CLAMP_BOUNDARY_ZERO:
        assert same.grad.eq(0).all()
    else:
        assert same.grad.abs().max() < 1e-6


def test_scoring_leaves_process_settings_unchanged():
    # The autouse fixture compares every setting after each test. Here we
    # also check the warnings raised and the state between three entry points.
    before = _settings()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _score()
        distance(REFERENCE[0], ESTIMATE[0])
        zimtohrli(ESTIMATE[1:].clone().requires_grad_(), REFERENCE[1:]).sum().backward()
    assert [str(w.message) for w in caught] == []
    _same_settings(before, _settings())


_SUBPROCESS = r"""
import importlib.util, json, sys, warnings
import torch

def snapshot():
    return {
        "default_dtype": str(torch.get_default_dtype()),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "grad": torch.is_grad_enabled(),
        "inference": torch.is_inference_mode_enabled(),
        "autocast_cpu": torch.is_autocast_enabled("cpu"),
        "autocast_cpu_dtype": str(torch.get_autocast_dtype("cpu")),
        "rng": torch.get_rng_state().tolist(),
        "warning_filters": repr(warnings.filters),
    }

before = snapshot()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import torchzimtohrli, torchzimtohrli.functional
    if importlib.util.find_spec("torchmetrics") is not None:
        import torchzimtohrli.metric
after_import = snapshot()
reference, estimate = (torch.tensor(v) for v in json.loads(sys.stdin.read()))
scores = torchzimtohrli.distance_batch(reference, estimate, reduction="none")
after_score = snapshot()
print(json.dumps({
    "keys": sorted(before),
    "import_diff": [k for k in before if before[k] != after_import[k]],
    "score_diff": [k for k in after_import if after_import[k] != after_score[k]],
    "warnings": [str(w.message) for w in caught],
    "bits": scores.contiguous().view(torch.int32).flatten().tolist(),
}))
"""


def test_import_and_scoring_in_a_fresh_interpreter():
    # A fresh isolated interpreter observes import-time warnings and ambient
    # mutations across all 11 settings in _settings(): default_dtype, threads,
    # interop_threads, deterministic, deterministic_warn_only, grad, inference,
    # autocast_cpu, autocast_cpu_dtype, rng and warning_filters. We do not
    # vary interop_threads because the scorer schedules no inter-op work.
    payload = json.dumps([REFERENCE.tolist(), ESTIMATE.tolist()])
    result = subprocess.run(
        [sys.executable, "-I", "-c", _SUBPROCESS],
        input=payload, capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["keys"] == sorted(_settings())
    assert report["import_diff"] == []
    assert report["score_diff"] == []
    assert report["warnings"] == []
    assert report["bits"] == BASELINE


def test_thread_pool_calls_match_serial_calls_bitwise():
    g = torch.Generator().manual_seed(5)
    pairs = []
    for _ in range(8):
        reference = torch.rand(3, 400, generator=g) * 2 - 1
        estimate = (reference + 0.1 * torch.randn(3, 400, generator=g)).clamp(-1, 1)
        pairs.append((estimate, reference))
    serial = [_bits(zimtohrli(*pair)) for pair in pairs]
    # A swapped or shared result would be visible: every call differs.
    assert len({tuple(bits) for bits in serial}) == len(pairs)
    with ThreadPoolExecutor(max_workers=4) as pool:
        parallel = list(pool.map(lambda pair: _bits(zimtohrli(*pair)), pairs * 2))
    assert parallel == serial * 2
