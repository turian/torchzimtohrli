"""Check stream timing units, preflight failures and complete CPU replay."""

import json
import math

import pytest

from benchmarks.stream import main, measure, summarize


@pytest.mark.parametrize("batch", [16, 32])
def test_pair_time_counts_stereo_once_across_all_batches(batch):
    rates = summarize([1.0, 3.0, 8.0], batch, 384_000)
    assert rates["pairs_per_second"] == batch / 4
    assert rates["audio_seconds_per_second"] == 2 * batch


@pytest.mark.parametrize("times", [[1, 2], [1, 2, 0], [1, 2, math.inf], [1, math.nan, 2]])
def test_reject_partial_or_invalid_timings(times):
    with pytest.raises(ValueError, match="three positive"):
        summarize(times, 16, 384_000)


def test_unavailable_default_device_blocks_before_scoring(monkeypatch, capsys):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert main(["--batch", "16", "--samples", "256"]) == 2
    record = json.loads(capsys.readouterr().out)
    assert record["device"] == "cuda" and record["status"] == "BLOCKED"
    assert record["reason"] == "CUDA unavailable" and "trials" not in record


def test_short_stereo_stream_fails_without_gradients_then_replays_on_cpu(capsys):
    import torch

    args = ["--device", "cpu", "--batch", "16", "--samples", "256"]
    with torch.no_grad():
        assert main(args) == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["status"] == "FAIL" and "gradients enabled" in failed["reason"]
    assert "trials" not in failed

    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "MEASURED" and result["device"] == "cpu"
    assert result["gpu"] is result["cuda"] is None
    assert result["backend"] == "auto" and result["resolved_backend"] == "torch"
    assert result["training"] and result["channels"] == 2 and result["group"] == 16
    assert result["score_replay_exact"] is True
    assert result["score_replay_max_abs"] == 0
    first, warm, trials = result["first"], result["warm"], result["trials"]
    for key in ("inputs_sha256", "scores_sha256", "gradient_sha256"):
        assert first[key] == warm[key]
    assert len(trials) == 3 and len({r["inputs_sha256"] for r in [warm, *trials]}) == 4
    for row in [first, warm, *trials]:
        assert row["allocated"] is row["reserved"] is None
        assert min(row["forward"], row["backward"], row["seconds"]) > 0
    assert result["pairs_per_second"] == 48 / sum(t["seconds"] for t in trials)


def test_exact_score_replay_is_diagnostic_and_numerical_limits_still_apply(monkeypatch):
    from torchzimtohrli import functional

    scorer = functional.zimtohrli

    def run():
        return measure(batch=2, samples=64, training=False, device="cpu")

    def perturb_replay(delta):
        calls = 0

        def changed(*args, **kwargs):
            nonlocal calls
            scores = scorer(*args, **kwargs)
            calls += 1
            if calls == 2:  # Only the warm replay of the first batch.
                scores = scores.clone()
                scores[1, 0] += delta
            return scores

        with monkeypatch.context() as patch:
            patch.setattr(functional, "zimtohrli", changed)
            return run()

    close = perturb_replay(2**-21)
    assert close["status"] == "MEASURED" and len(close["trials"]) == 3
    assert close["first"]["inputs_sha256"] == close["warm"]["inputs_sha256"]
    assert close["first"]["scores_sha256"] != close["warm"]["scores_sha256"]
    assert close["score_replay_exact"] is False
    assert 0 < close["score_replay_max_abs"] <= 1e-6

    with pytest.raises(AssertionError, match=r"at index \(1, 0\)"):
        perturb_replay(2**-10)
    for nonfinite in (math.inf, math.nan):
        with pytest.raises(ValueError, match="invalid scores"):
            perturb_replay(nonfinite)

    restored = run()
    assert restored["score_replay_exact"] is True
    assert restored["score_replay_max_abs"] == 0
    assert restored["warm"]["scores_sha256"] == close["first"]["scores_sha256"]


def test_reject_fused_training_before_allocating_a_batch(capsys):
    assert main(["--batch", "16", "--samples", "256", "--backend", "cuda_fused"]) == 1
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "FAIL" and "forward scoring" in record["reason"]
