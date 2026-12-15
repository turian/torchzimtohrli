"""Exercise the installed scorer and each timed boundary on tiny inputs."""

import json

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
