"""Small controls for the timing harness and installed CPU scoring calls."""

import json
import sys
from contextlib import ExitStack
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
    monkeypatch.setattr(sys, "argv", ["measure", "batch", "--warmup", "0", "--repeats", "1"])
    assert measure.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "MEASURED"
    assert len(report["seconds"]) == 1 and report["seconds"][0] > 0
    assert report["repeated_distances"] == "EXACT"
    assert report["numerical_parity"] == "UNMEASURED"
    assert "google" in report["unmeasured_profiles"]
    assert report["speedup"] == "BLOCKED"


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
