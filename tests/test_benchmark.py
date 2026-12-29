"""Small controls for the timing harness and installed CPU scoring calls."""

import hashlib
import json
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import measure


def test_float_words_and_batch_prefix():
    # Independently derived from little-endian signed words a, b with
    # reference a/32768 and estimate (6*a+b)/262144.
    x, y, hashes = measure.inputs(1, 1, 512)
    assert hashes == [
        [
            "9c7263c1081c48ace758dc08c74832d19957de1b547a070508665d4ee8597d6f",
            "24552782a8a8328867ee2e1957bb5f5683c387cfc0ddca8a45d70d8d5dc30326",
        ]
    ]
    assert x.dtype == y.dtype == np.dtype("<f4")
    assert measure.inputs(2, 1, 512)[2][:1] == hashes
    stereo = measure.inputs(2, 2, 512)[0]
    assert not np.array_equal(stereo[:, 0], stereo[:, 1])


def test_summary_includes_slowest_sample_and_counts_pairs_once():
    summary = measure.stats([1.5, 2, 1, 3, 7], 14 * 8)
    assert summary["median_seconds"] == 2
    assert summary["p95_seconds"] == 7
    assert summary["audio_seconds_per_second"] == 56
    for durations in ([], [0], [-1], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            measure.stats(durations, 8)


def test_each_ordered_channel_must_replay():
    expected = measure.check_output([[0.1, 0.2]], (1, 2))
    for bad in ([[0.2, 0.1]], [[0.1]], [[0.1, np.nan]]):
        with pytest.raises(measure.InvalidMeasurement):
            measure.check_output(bad, (1, 2), expected)


def test_missing_native_baseline_and_unsafe_short_call(monkeypatch, capsys):
    with pytest.raises(FileNotFoundError, match="--native-dir"):
        measure.native_pins("google", None, None)
    monkeypatch.setattr(sys, "argv", ["measure", "challenge", "--case", "latency"])
    assert measure.main() == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == report["speedup"] == "BLOCKED"
    assert "eight allocated frames" in report["reason"]
    assert "seconds" not in report


def test_small_public_cpu_replay(monkeypatch, capsys):
    import torch

    monkeypatch.setattr(sys, "argv", ["measure", "batch", "--warmup", "0", "--repeats", "1"])
    assert measure.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "MEASURED"
    assert report["backend"] == "auto" and report["resolved_backend"] == "torch"
    assert len(report["seconds"]) == 1 and report["seconds"][0] > 0
    assert report["repeated_distances"] == "EXACT"
    assert report["numerical_parity"] == "UNMEASURED"
    assert "google" in report["unmeasured_profiles"]
    assert report["speedup"] == "BLOCKED"
    assert report["torch"] == torch.__version__
    assert report["torch_git_version"] == torch.version.git_version
    assert report["torch_cuda_build"] == torch.version.cuda
    assert (
        report["torch_build_sha256"]
        == hashlib.sha256(torch.__config__.show().encode()).hexdigest()
    )
    assert (
        report["harness_sha256"]
        == hashlib.sha256(Path(measure.__file__).read_bytes()).hexdigest()
    )
    assert report["fp32_precision"] == getattr(torch.backends, "fp32_precision", None)
    assert report["deterministic_algorithms"] == torch.are_deterministic_algorithms_enabled()
    assert (
        report["deterministic_warn_only"]
        == torch.is_deterministic_algorithms_warn_only_enabled()
    )
    assert report["inference_mode"] is True
    assert report["ambient_autocast"] == torch.is_autocast_enabled("cpu")
    assert report["output_dtype"] == "<f4"
    assert report["parent_peak_rss_bytes"] > 0
    assert report["synchronization"] == "synchronous CPU return"
    assert "gpu" not in report and "nvidia_driver" not in report

    # We record the loops that ran, not those of the installed file.
    from torchzimtohrli import _cpu_loops, _filterbank, _resonator

    assert report["cpu_loops"] == ["torch" if _cpu_loops._load() is None else "c"]
    assert _filterbank.loops_for is _resonator.loops_for is _cpu_loops.loops_for
    monkeypatch.setattr(_cpu_loops, "_load", lambda: None)
    assert measure.main() == 0
    assert json.loads(capsys.readouterr().out)["cpu_loops"] == ["torch"]


def test_unavailable_precision_is_distinct_from_a_reported_setting():
    assert measure.fp32_precision(SimpleNamespace()) is None
    assert measure.fp32_precision(SimpleNamespace(fp32_precision="ieee")) == "ieee"


def test_driver_version_requires_one_consistent_numeric_release():
    assert measure.driver_release("550.54.15\n550.54.15\n") == "550.54.15"
    for bad in ("", "N/A", "550.54.15\n555.10", "GPU 0, 550.54.15"):
        assert measure.driver_release(bad) is None


def test_scorer_digest_binds_installed_source_bytes(tmp_path):
    for folder in ("one", "two"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "__init__.py").write_text("value = 1\n")
    first = measure.scorer_digest(tmp_path / "one")
    assert measure.scorer_digest(tmp_path / "two") == first
    (tmp_path / "two" / "__init__.py").write_text("value = 2\n")
    assert measure.scorer_digest(tmp_path / "two") != first


def test_cuda_evidence_or_explicit_block(monkeypatch, capsys):
    import torch

    args = ["measure", "functional", "--device", "cuda", "--warmup", "0", "--repeats", "1"]
    monkeypatch.setattr(sys, "argv", args)
    status = measure.main()
    report = json.loads(capsys.readouterr().out)
    assert report["torch_cuda_build"] == torch.version.cuda
    if not torch.version.cuda or not torch.cuda.is_available():
        assert status == 2 and report["status"] == "BLOCKED"
        assert report["reason"] == "CUDA unavailable" and "seconds" not in report
        assert "resolved_backend" not in report
        return
    assert status == 0 and report["status"] == "MEASURED"
    assert report["resolved_backend"] == "torch"  # The latency case has 512 samples.
    assert report["gpu"] == torch.cuda.get_device_name()
    assert tuple(report["gpu_capability"]) == torch.cuda.get_device_capability()
    assert report["cuda_matmul_fp32_precision"] == getattr(
        torch.backends.cuda.matmul, "fp32_precision", None
    )
    assert report["cudnn_deterministic"] == torch.backends.cudnn.deterministic
    assert report["synchronization"].startswith("torch.cuda.synchronize")
    assert report["peak_allocated_bytes"] > report["baseline_allocated_bytes"]
    assert report["peak_reserved_bytes"] >= report["baseline_reserved_bytes"]
    assert 0 <= report["gpu_free_after_bytes"] <= report["gpu_total_bytes"]
    assert report["cuda_runtime_version"] is None or report["cuda_runtime_version"] > 0
    if report["nvidia_driver"] is not None:
        assert measure.driver_release(report["nvidia_driver"]) == report["nvidia_driver"]


@pytest.mark.parametrize(("channels", "scope"), [(1, "host"), (2, "resident")])
def test_timed_functional_matches_pcm(monkeypatch, capsys, channels, scope):
    def replay(profile):
        args = [
            "measure",
            profile,
            "--batch",
            "2",
            "--channels",
            str(channels),
            "--scope",
            scope,
            "--warmup",
            "0",
            "--repeats",
            "1",
        ]
        monkeypatch.setattr(sys, "argv", args)
        assert measure.main() == 0
        result = json.loads(capsys.readouterr().out)
        assert result["profile"] == profile
        assert result["backend"] == "auto" and result["resolved_backend"] == "torch"
        assert profile not in result["unmeasured_profiles"]
        assert result["repeated_distances"] == "EXACT"
        assert result["first_call_seconds"] > 0
        assert len(result["seconds"]) == 1 and result["seconds"][0] > 0
        assert result["pair_sha256_order"] == ["reference", "estimate"]
        assert np.shape(result["channel_distances"]) == (2, channels)
        return result

    functional = replay("functional")
    batch = replay("batch")
    assert functional["api"] == "torchzimtohrli.functional.zimtohrli"
    assert functional["call_shape"] == ([2, 512] if channels == 1 else [2, 2, 512])
    assert batch["call_shape"] == [2, channels, 512]
    assert functional["operand_order"] == ["estimate", "reference"]
    assert batch["operand_order"] == ["reference", "estimate"]
    for key in ("shape", "sample_rate", "dtype", "pair_sha256", "channel_distances"):
        assert functional[key] == batch[key]


def test_measurement_requires_every_sequential_dispatch_and_restores_selector(monkeypatch, capsys):
    from torchzimtohrli import _api

    selector = _api._forward_backend
    orig_distance = _api.distance
    args = ["sequential", "--batch", "2", "--warmup", "0", "--repeats", "1"]
    calls = 0

    def bypass_one(reference, estimate, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            # Identical CPU computation, but no auto selection on the final pair.
            return _api._score(reference[None], estimate[None], backend="torch")[0][0]
        return orig_distance(reference, estimate, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr("torchzimtohrli._api.distance", bypass_one)
        assert measure.main(args) == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["reason"] == "missing or extra forward dispatch"
    assert "seconds" not in failed and "resolved_backend" not in failed
    assert _api._forward_backend is selector
    assert measure.main(args) == 0
    restored = json.loads(capsys.readouterr().out)
    assert restored["resolved_backend"] == "torch"
    assert restored["channel_distances"] == failed["channel_distances"]
    assert _api._forward_backend is selector


def test_cuda_backend_record_matches_actual_frontend_calls(monkeypatch, capsys):
    import torch
    from torchzimtohrli import _api, _cuda_fused

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    selector = _api._forward_backend
    frontend = _cuda_fused.frontend
    calls = []

    def observe(pcm):
        calls.append(tuple(pcm.shape))
        return frontend(pcm)

    monkeypatch.setitem(measure.SAMPLES, "latency", 4096)
    monkeypatch.setattr(_cuda_fused, "frontend", observe)
    args = ["functional", "--device", "cuda", "--warmup", "1", "--repeats", "1"]
    assert measure.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert _api._forward_backend is selector
    assert report["backend"] == "auto"
    if not _cuda_fused.available(torch.device("cuda", torch.cuda.current_device())):
        assert report["resolved_backend"] == "torch" and not calls
        return
    assert report["resolved_backend"] == "cuda_fused"
    assert calls == [(2, 4096)] * 3

    # Lose compiler support after the first real fused call. The warmup now
    # executes eager Torch, even if the resulting scores happen to match.
    with monkeypatch.context() as fault:
        def switch(pcm):
            result = frontend(pcm)
            fault.setattr(_cuda_fused, "available", lambda device: False)
            return result

        fault.setattr(_cuda_fused, "frontend", switch)
        assert measure.main(args) == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["reason"] == "unknown or changed forward backend"
    assert "seconds" not in failed and "resolved_backend" not in failed
    assert _api._forward_backend is selector


def test_functional_benchmark_preserves_estimate_role():
    # Swapping the arguments can leave a short pair's distance unchanged.
    reference, estimate, _ = measure.inputs(2, 1, 32)
    estimate[1, 0, -1] = np.nan
    args = SimpleNamespace(profile="functional", scope="host", device="cpu")
    with ExitStack() as stack:
        score = measure.torch_call(args, reference, estimate, stack, {})
        with pytest.raises(ValueError, match=r"^estimate must contain only finite samples"):
            score()
        swapped = measure.torch_call(args, estimate, reference, stack, {})
        with pytest.raises(ValueError, match=r"^reference must contain only finite samples"):
            swapped()


@pytest.mark.parametrize(
    "outcome",
    [FileNotFoundError(), PermissionError(), subprocess.TimeoutExpired("nvidia-smi", 3),
     subprocess.CalledProcessError(9, "nvidia-smi"), UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"),
     "", "N/A\n", "550.1\n551.2\n"],
    ids=["missing", "denied", "timeout", "failed", "undecodable", "empty", "unknown", "mixed"],
)
def test_unavailable_driver_information_is_not_guessed(monkeypatch, outcome):
    def query(*args, **kwargs):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(measure.subprocess, "check_output", query)
    assert measure.nvidia_driver() is None
    monkeypatch.setattr(measure.subprocess, "check_output", lambda *a, **k: "550.54.15\n550.54.15\n")
    assert measure.nvidia_driver() == "550.54.15"
