"""Verify observed dispatch in benchmarks/stream.py and observation_origin provenance."""

import ast
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch

from benchmarks import measure, stages, stream
from test_cpu_witness import _observe as cpu_witness_observe
from tools import probe_gradients
from torchzimtohrli import _api, functional

_FUZZ_PATH = Path(__file__).resolve().parents[1] / "tools" / "pyohrli_fuzz" / "fuzz_driver.py"


def _load_fuzz_driver():
    name = "pyohrli_fuzz_driver_provenance_358"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, _FUZZ_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fuzz_driver = _load_fuzz_driver()

ALLOWED_OBSERVATION_ORIGINS = frozenset({
    "executed_public_call",
    "diagnostic_replay",
    "independent_reconstruction",
    "predicted_dispatch",
})


def _assert_valid_origin(record: dict, expected: str) -> None:
    assert expected in ALLOWED_OBSERVATION_ORIGINS
    actual = record.get("observation_origin")
    assert actual in ALLOWED_OBSERVATION_ORIGINS, f"invalid observation_origin={actual!r}"
    assert actual == expected


def test_stream_source_has_no_post_hoc_predicted_dispatch_probe():
    source = Path(stream.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(stream.__file__))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported = {alias.name for alias in node.names}
            assert "_forward_backend" not in imported
        if isinstance(node, ast.Attribute) and node.attr == "empty":
            if isinstance(node.value, ast.Name) and node.value.id == "torch":
                raise AssertionError("benchmarks/stream.py must not probe torch.empty for dispatch")


def test_stream_observes_auto_dispatch_and_rejects_missing_extra_or_changed(monkeypatch):
    selector_before = _api._forward_backend
    result = stream.measure(batch=2, samples=64, training=False, device="cpu", backend="auto")
    assert _api._forward_backend is selector_before
    assert result["status"] == "MEASURED"
    assert result["backend"] == "auto"
    assert result["resolved_backend"] == "torch"
    _assert_valid_origin(result, "executed_public_call")

    # Multi-chunk training run (group < batch) observes every chunk's dispatch.
    # For samples=2800, group = min(3, 16384 // 5600) = 2 -> chunks of [2, 1] per run.
    chunked = stream.measure(batch=3, samples=2800, training=True, device="cpu", backend="auto")
    assert _api._forward_backend is selector_before
    assert chunked["group"] == 2
    assert chunked["resolved_backend"] == "torch"
    _assert_valid_origin(chunked, "executed_public_call")

    real_zimtohrli = functional.zimtohrli

    # Planted negative control 1: missing dispatch on trial 1 (call 3).
    calls = 0

    def drop_dispatch(preds, target, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            return torch.zeros(preds.shape[:-1], dtype=preds.dtype, device=preds.device)
        return real_zimtohrli(preds, target, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(functional, "zimtohrli", drop_dispatch)
        with pytest.raises(measure.InvalidMeasurement, match="missing or extra forward dispatch"):
            stream.measure(batch=2, samples=64, training=False, device="cpu", backend="auto")
    assert _api._forward_backend is selector_before

    # Planted negative control 2: extra dispatch during warm replay (call 2).
    calls = 0

    def extra_dispatch(preds, target, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            _api._forward_backend(preds, None)
        return real_zimtohrli(preds, target, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(functional, "zimtohrli", extra_dispatch)
        with pytest.raises(measure.InvalidMeasurement, match="missing or extra forward dispatch"):
            stream.measure(batch=2, samples=64, training=False, device="cpu", backend="auto")
    assert _api._forward_backend is selector_before

    # Planted negative control 3: backend changes between warmup and first timed trial.
    dispatch_count = 0

    def shifting_selector(pcm, chunk_size):
        nonlocal dispatch_count
        dispatch_count += 1
        return "torch" if dispatch_count <= 2 else "cuda_fused"

    def route_via_selector(preds, target, *args, **kwargs):
        _api._forward_backend(preds, None)
        return real_zimtohrli(preds, target, fs=kwargs.get("fs", 48_000), backend="torch")

    with monkeypatch.context() as patch:
        patch.setattr(_api, "_forward_backend", shifting_selector)
        patch.setattr(functional, "zimtohrli", route_via_selector)
        with pytest.raises(measure.InvalidMeasurement, match="unknown or changed forward backend"):
            stream.measure(batch=2, samples=64, training=False, device="cpu", backend="auto")
    assert _api._forward_backend is selector_before

    # Planted negative control 4: unknown backend label returned by selector.
    with monkeypatch.context() as patch:
        patch.setattr(_api, "_forward_backend", lambda pcm, chunk_size: "mystery_backend")
        patch.setattr(functional, "zimtohrli", route_via_selector)
        with pytest.raises(measure.InvalidMeasurement, match="unknown or changed forward backend"):
            stream.measure(batch=2, samples=64, training=False, device="cpu", backend="auto")
    assert _api._forward_backend is selector_before

    # Positive restoration control after all planted faults.
    restored = stream.measure(batch=2, samples=64, training=False, device="cpu", backend="auto")
    assert restored["resolved_backend"] == "torch"
    assert _api._forward_backend is selector_before


def test_stream_explicit_torch_backend_observes_execution_and_rejects_bypass(monkeypatch):
    drive_before = _api.drive
    selector_before = _api._forward_backend

    ok = stream.measure(batch=2, samples=64, training=False, device="cpu", backend="torch")
    assert ok["backend"] == "torch" and ok["resolved_backend"] == "torch"
    _assert_valid_origin(ok, "executed_public_call")
    assert _api.drive is drive_before and _api._forward_backend is selector_before

    real_zimtohrli = functional.zimtohrli
    calls = 0

    def bypass_drive(preds, target, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            return torch.zeros(preds.shape[:-1], dtype=preds.dtype, device=preds.device)
        return real_zimtohrli(preds, target, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(functional, "zimtohrli", bypass_drive)
        with pytest.raises(measure.InvalidMeasurement, match="missing or extra forward dispatch"):
            stream.measure(batch=2, samples=64, training=False, device="cpu", backend="torch")
    assert _api.drive is drive_before and _api._forward_backend is selector_before

    def sneak_auto_dispatch(preds, target, *args, **kwargs):
        _api._forward_backend(preds, None)
        return real_zimtohrli(preds, target, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(functional, "zimtohrli", sneak_auto_dispatch)
        with pytest.raises(measure.InvalidMeasurement, match="unexpected auto forward dispatch"):
            stream.measure(batch=2, samples=64, training=False, device="cpu", backend="torch")
    assert _api.drive is drive_before and _api._forward_backend is selector_before


def test_observation_origin_emitted_and_enforced_across_diagnostic_tools(capsys):
    # Canonical enum parity across modules.
    assert set(measure.OBSERVATION_ORIGINS) == ALLOWED_OBSERVATION_ORIGINS
    assert set(probe_gradients.OBSERVATION_ORIGINS) == ALLOWED_OBSERVATION_ORIGINS
    assert set(fuzz_driver.OBSERVATION_ORIGINS) == ALLOWED_OBSERVATION_ORIGINS

    # 1. benchmarks/measure.py
    assert measure.main(["batch", "--warmup", "0", "--repeats", "1"]) == 0
    measure_report = json.loads(capsys.readouterr().out)
    _assert_valid_origin(measure_report, "executed_public_call")

    # 2. benchmarks/stream.py
    stream_report = stream.measure(batch=2, samples=64, training=False, device="cpu")
    _assert_valid_origin(stream_report, "executed_public_call")

    # 3. benchmarks/stages.py
    assert stages.main(["--warmup", "0", "--repeats", "1"]) == 0
    stages_report = json.loads(capsys.readouterr().out)
    _assert_valid_origin(stages_report, "diagnostic_replay")
    for stage_row in stages_report["stages"].values():
        _assert_valid_origin(stage_row, "diagnostic_replay")

    # 4. tools/probe_gradients.py (live public call vs precomputed-score diagnostic replay)
    a, x = probe_gradients.waveform_pair(96)
    live_obs = probe_gradients.observe(a, x)
    assert live_obs["live_nsim_verified"] is True
    _assert_valid_origin(live_obs, "executed_public_call")

    grad_obs, _ = probe_gradients.gradient_at(a, x)
    assert grad_obs["live_nsim_verified"] is True
    _assert_valid_origin(grad_obs, "executed_public_call")

    with torch.no_grad():
        precomputed = functional.zimtohrli(x, a)
    replay_obs = probe_gradients.observe(a, x, precomputed)
    assert replay_obs["live_nsim_verified"] is False
    _assert_valid_origin(replay_obs, "diagnostic_replay")

    grad_report = probe_gradients.run("cpu", "signs-96")
    _assert_valid_origin(grad_report, "executed_public_call")
    _assert_valid_origin(grad_report["original"], "executed_public_call")

    # 5. tests/test_cpu_witness.py
    pair = torch.zeros(2, 1, 31)
    pair[0, 0, 0] = 0.75
    witness_obs = cpu_witness_observe(*pair)
    _assert_valid_origin(witness_obs, "diagnostic_replay")

    # 6. tools/pyohrli_fuzz/fuzz_driver.py
    public_summary = fuzz_driver.build_public_summary(
        {"harness_role": "discovery_tooling", "observation_origin": "executed_public_call"}
    )
    _assert_valid_origin(public_summary, "executed_public_call")

    fmad_witness = fuzz_driver._evaluate_fmad_control_step(
        clean_val=0.1,
        mutated_val=0.1001,
        cpp_dist=0.1,
        samples=1128,
        seed=7,
        amp=0.7,
        nvrtc_compile_calls=1,
        nvrtc_fmad_flags_replaced=1,
    )
    assert fmad_witness is not None
    _assert_valid_origin(fmad_witness, "executed_public_call")

    stereo_findings = fuzz_driver._check_stereo_and_backend_parity(
        case_label="c",
        family="multi_sine",
        dev="cpu",
        bkn="torch",
        samples=64,
        channels=2,
        got_vals=[0.1, 0.2],
        public_none_vals=[0.1, 0.25],
        public_mean=0.175,
        public_rms=0.19,
        expected_public_backend="torch",
        abs_tol=1e-6,
    )
    assert stereo_findings
    for finding in stereo_findings:
        _assert_valid_origin(finding, "executed_public_call")

    replay_err = fuzz_driver._verify_stereo_mono_replay_parity(
        case_label="c",
        family="multi_sine",
        backend="cpu/torch",
        channel=0,
        channels=2,
        samples=64,
        stereo_val=0.1,
        mono_snap=fuzz_driver.EvalSnapshot(distance=0.2, path_len=1, path_sha256="a" * 64),
    )
    assert replay_err is not None
    _assert_valid_origin(replay_err, "diagnostic_replay")

    stats = fuzz_driver._new_stats()
    bstat = stats["by_backend"].setdefault("cpu/torch", fuzz_driver._new_backend_stats())
    cpp_res = fuzz_driver.CppEvalResult(
        req_id="1",
        dist_f32_hex=fuzz_driver.float32_to_hex(0.1),
        dist_f64_hex=fuzz_driver._protocol.float64_to_hex(0.1),
        distance=0.1,
        path_len=2,
        path_sha256="a" * 64,
        num_steps=2,
    )
    fuzz_driver._evaluate_channel_comparison(
        case_label="nbe",
        family="multi_sine",
        bkey="cpu/torch",
        ch=0,
        channels=1,
        samples=64,
        val=0.1 + 1e-7,
        cpp_r=cpp_res,
        abs_tol=1e-6,
        verify_path=True,
        verify_paths_enabled=True,
        mono_path_eval_fn=lambda: fuzz_driver.EvalSnapshot(
            distance=0.1 + 1e-7, path_len=2, path_sha256="b" * 64
        ),
        classify_fn=lambda snap: pytest.fail("should not classify within abs_tol"),
        input_hashes_fn=lambda: ("1" * 64, "2" * 64, "3" * 64),
        bstat=bstat,
        stats=stats,
    )
    assert len(stats["non_bit_exact_witnesses"]) == 1
    _assert_valid_origin(stats["non_bit_exact_witnesses"][0], "diagnostic_replay")
    assert len(stats["above_threshold_divergences"]) == 1
    _assert_valid_origin(stats["above_threshold_divergences"][0], "diagnostic_replay")

    # Planted negative controls: unlisted or missing observation_origin must fail validation.
    for bad in ({}, {"observation_origin": None}, {"observation_origin": "inferred"}):
        with pytest.raises(AssertionError, match="invalid observation_origin"):
            _assert_valid_origin(bad, "executed_public_call")
