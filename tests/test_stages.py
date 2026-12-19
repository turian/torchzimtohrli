"""Exercise the installed scorer and each timed boundary on tiny inputs."""

import json
from inspect import signature
from time import perf_counter

import pytest
import torch

from benchmarks import measure, stages


@pytest.mark.parametrize(("device", "channels"), [("cpu", 2), ("cuda", 1)])
def test_stage_replay_or_unavailable_device(capsys, device, channels):
    code = stages.main(["--channels", str(channels), "--device", device, "--repeats", "2"])
    record = json.loads(capsys.readouterr().out)
    assert record["pair_sha256"] == measure.inputs(1, channels, 512)[2]
    assert record["speedup"] == "BLOCKED"
    assert "workers" not in record
    if device == "cuda" and (not torch.version.cuda or not torch.cuda.is_available()):
        assert code == 2 and record["status"] == "BLOCKED"
        assert record["reason"] == "CUDA unavailable" and "stages" not in record
        assert "public_control_origin" not in record
        return
    assert code == 0 and record["status"] == "MEASURED"
    assert record["input_pcm_agreement"] == "EXACT"
    assert record["public_channel_agreement"] == "EXACT"
    assert len(record["channel_distances"][0]) == channels
    assert list(record["stages"]) == [
        "input_copy",
        "validation",
        "combine",
        "drive",
        "filterbank",
        "perceptual",
        "scaling",
        "alignment",
        "nsim",
        "fold",
        "output_copy",
    ]
    for row in record["stages"].values():
        assert len(row["seconds"]) == 2 and min(row["seconds"]) > 0
        assert row["p95_seconds"] == max(row["seconds"])
        peaks = row["extra_peak_allocated_bytes"]
        if device == "cuda":
            assert len(peaks) == 2 and min(peaks) >= 0
        else:
            assert peaks is None


def test_replay_rejects_nonfinite_intermediate_before_timing_is_reported():
    bad = torch.tensor([[float("inf")]])
    with pytest.raises(measure.InvalidMeasurement, match="nonfinite input_copy"):
        stages.replay((bad, bad), "cpu")


def test_cuda_peaks_must_cover_the_same_stages_as_timings():
    durations = dict.fromkeys(stages._STAGES, 1.0)
    peaks = dict.fromkeys(stages._STAGES, 0)
    missing = peaks.copy()
    del missing["alignment"]
    with pytest.raises(measure.InvalidMeasurement, match="stage peaks on replay 2"):
        stages._check_stages(durations, missing, "cuda", 2)
    stages._check_stages(durations, peaks, "cuda", 2)


def test_unexpected_trailing_stage_names_the_extra_timing():
    durations = dict.fromkeys(stages._STAGES, 1.0)
    durations["extra"] = 1.0
    reason = "replay 3 unexpected trailing timing for extra"
    with pytest.raises(measure.InvalidMeasurement, match=reason):
        stages._check_stages(durations, {}, "cpu", 3)
    del durations["extra"]
    stages._check_stages(durations, {}, "cpu", 3)


@pytest.mark.parametrize("batch", [16, 32])
def test_large_stereo_stress_is_blocked_before_staging(capsys, batch):
    assert stages.main(["--batch", str(batch), "--channels", "2", "--case", "stress"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "BLOCKED" and "28 channel pairs" in report["reason"]
    assert report["shape"] == [batch, 2, 480_000]
    assert "pair_sha256" not in report and "stages" not in report


def test_missing_or_duplicate_stage_with_unchanged_scores_fails_then_recovers(monkeypatch, capsys):
    args = ["--warmup", "1", "--repeats", "2"]
    record = stages._record_timing
    failures = []
    for writes, replay, reason in (
        (2, 1, "duplicate stage timing for filterbank"),
        (0, 3, "replay 3 expected filterbank timing, got perceptual"),
    ):
        count = 0

        def faulty(timings, label, elapsed):
            nonlocal count
            if label == "filterbank":
                count += 1
                if count == replay:
                    for _ in range(writes):
                        record(timings, label, elapsed)
                    return
            record(timings, label, elapsed)

        with monkeypatch.context() as patch:
            patch.setattr(stages, "_record_timing", faulty)
            assert stages.main(args) == 1
        failed = json.loads(capsys.readouterr().out)
        assert failed["status"] == "FAIL" and failed["reason"] == reason
        assert {"stages", "slowest_stage_by_median", "public_channel_agreement"}.isdisjoint(failed)
        failures.append(failed)

    assert stages.main(args) == 0
    restored = json.loads(capsys.readouterr().out)
    assert restored["public_channel_agreement"] == "EXACT"
    assert all(len(row["seconds"]) == 2 for row in restored["stages"].values())
    for failed in failures:
        assert restored["channel_distances"] == failed["channel_distances"]
        assert restored["pair_sha256"] == failed["pair_sha256"]


def test_replays_time_the_public_operations_on_the_same_operands(monkeypatch, capsys):
    from torchzimtohrli import _api, functional

    # Include a partial second frame so the alignment actually takes a step.
    monkeypatch.setitem(measure.SAMPLES, "latency", 565)
    ticks, calls = [], {}

    def clock():
        ticks.append(perf_counter())
        return ticks[-1]

    def observe(module, function, stage):
        operation = getattr(module, function)
        parameters = signature(operation)
        calls[stage] = []

        def traced(*args, **kwargs):
            bound = parameters.bind(*args, **kwargs)
            bound.apply_defaults()
            result = operation(*args, **kwargs)
            calls[stage].append((len(ticks), (bound.arguments, result)))
            return result

        monkeypatch.setattr(module, function, traced)

    monkeypatch.setattr(stages, "perf_counter", clock)
    observe(functional, "_prepare_waveforms", "validation")
    observe(_api, "drive", "drive")
    observe(_api, "frame_energy", "filterbank")
    observe(_api, "perceptual", "perceptual")
    observe(_api, "scale_pair", "scaling")
    observe(_api, "align", "alignment")
    observe(_api, "nsim", "nsim")
    assert stages.main(["--batch", "2", "--channels", "2", "--warmup", "1", "--repeats", "2"]) == 0
    rows = json.loads(capsys.readouterr().out)["stages"]
    stride = 2 * len(rows)
    assert len(ticks) == 3 * stride
    for slot, (label, row) in enumerate(rows.items()):
        start = 2 * slot
        # Exactly the last two replays contribute to the reported samples.
        assert row["seconds"] == [
            ticks[i + 1] - ticks[i] for i in (stride + start, 2 * stride + start)
        ]
        if label in calls:
            public, *replays = calls[label]
            assert public[0] == 0 and len(replays) == 3
            for index, (tick, operands) in enumerate(replays):
                assert tick == index * stride + start + 1
                torch.testing.assert_close(operands, public[1], rtol=0, atol=0)


def test_invalid_pcm_changed_bytes_and_changed_score_fail_then_recover(monkeypatch, capsys):
    args = ["--batch", "2"]
    inputs, replay = measure.inputs, stages.replay
    agreements = {"input_pcm_agreement", "public_channel_agreement"}

    def run(code):
        assert stages.main(args) == code
        record = json.loads(capsys.readouterr().out)
        if code:
            assert record["status"] == "FAIL"
            assert "stages" not in record and "slowest_stage_by_median" not in record
            assert agreements.isdisjoint(record)
        return record

    original = run(0)
    for bad in (float("nan"), 1.25):

        def invalid(*shape, value=bad):
            x, y, hashes = inputs(*shape)
            y[1, 0, -1] = value
            return x, y, hashes

        with monkeypatch.context() as patch:
            patch.setattr(measure, "inputs", invalid)
            assert run(1)["reason"] == "invalid estimate PCM"

    for cause in ("changed reference PCM at pair 1", "changed distance"):

        def corrupt(host, *args, fault=cause, **kwargs):
            result, durations, peaks = replay(host, *args, **kwargs)
            if fault == "changed distance":
                result[1] += 1
            else:
                # An in-range overwrite after computing the same score.
                host[0][1, -1] = 1
            return result, durations, peaks

        with monkeypatch.context() as patch:
            patch.setattr(stages, "replay", corrupt)
            assert run(1)["reason"].startswith(cause)

    restored = run(0)
    for key in ("pair_sha256", "channel_distances", *agreements):
        assert restored[key] == original[key]


def test_invalid_stage_timer_fails_and_restores_public_replay(monkeypatch, capsys):
    inference = torch.is_inference_mode_enabled()
    for stop in (1.0, 0.5, float("nan"), float("inf")):
        # A valid input copy followed by an invalid validation interval.
        ticks = iter((0.0, 1.0, 1.0, stop))
        with monkeypatch.context() as patch:
            patch.setattr(stages, "perf_counter", ticks.__next__)
            assert stages.main([]) == 1
        failed = json.loads(capsys.readouterr().out)
        assert failed["status"] == "FAIL"
        assert failed["reason"] == "validation elapsed time must be positive and finite"
        assert "stages" not in failed and "slowest_stage_by_median" not in failed
        assert torch.is_inference_mode_enabled() is inference

    assert stages.perf_counter is perf_counter
    assert stages.main(["--progress", "--warmup", "1"]) == 0
    output = capsys.readouterr()
    record = json.loads(output.out)
    assert record["status"] == "MEASURED" and record["public_channel_agreement"] == "EXACT"
    assert record["channel_distances"] == failed["channel_distances"]
    assert "warmup 1" in output.err and "repeat 1" in output.err
    medians = {k: row["median_seconds"] for k, row in record["stages"].items()}
    assert record["slowest_stage_by_median"] == max(medians, key=medians.get)
    for name, row in record["stages"].items():
        assert len(row["seconds"]) == 1
        assert f"{name} provisional seconds={row['seconds'][0]}" in output.err
