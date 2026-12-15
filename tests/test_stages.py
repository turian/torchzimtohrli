"""Exercise the installed scorer and each timed boundary on tiny inputs."""

import json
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
    if device == "cuda" and (not torch.version.cuda or not torch.cuda.is_available()):
        assert code == 2 and record["status"] == "BLOCKED"
        assert record["reason"] == "CUDA unavailable" and "stages" not in record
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
