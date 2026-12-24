"""Synthetic 48 kHz regressions against Google bca3c9cd static SSE2."""

import pytest
import torch

from tools import probe_gradients as probe
from torchzimtohrli import _api, _perceptual, zimtohrli


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


# Original inputs, carry and Google scores are frozen in the companion
# https://github.com/turian/verifyzimtohrli/pull/438
@pytest.mark.parametrize("stop,expected", [
    (564, (0.009216845035552979, 0.000961601734161377, 0.017020702362060547)),
    (1128, (0.020521342754364014, 0.002414226531982422, 0.014961719512939453)),
])
@torch.no_grad()
def test_a_shared_zero_changes_the_frame_count_and_score(device, stop, expected):
    pred = torch.zeros(stop + 1, device=device)
    pred[0] = 0.25
    target = pred.clone()
    target[stop - 48] = 0.875
    scores = []
    for n, google in zip((stop - 1, stop, stop + 1), expected):
        with probe._capture_public_execution() as captured:
            value = zimtohrli(pred[:n], target[:n])
        (live,) = captured["nsim_calls"]
        frames = (n + 563) // 564
        assert live["scaled_a"].shape == live["scaled_b"].shape == (1, frames, 128)
        assert live["lengths"].tolist() == [frames]
        assert live["paths"][0, :frames].tolist() == [[i, i] for i in range(frames)]
        assert value.item() == pytest.approx(google, abs=2**-24, rel=0)
        batch_pred = torch.stack((pred[:n], target[:n]))
        batch_target = target[:n].expand_as(batch_pred)
        together = zimtohrli(batch_pred, batch_target)
        permuted = zimtohrli(batch_pred.flip(0), batch_target.flip(0))
        assert together[0] == value and together[1] == 0
        assert torch.equal(together, permuted.flip(0))
        scores.append(value.item())
    # Reusing the score at the end of the block after padding must fail.
    assert scores[2] - scores[1] > 0.01


@torch.no_grad()
def test_an_unrepeated_frame_lookup_changes_the_public_score(device, monkeypatch):
    # The walk repeats reference frame 1. We hand NSIM a lookup which advances
    # to frame 2 at that step, and leave the walk and both spectrograms alone.
    target, pred = (v.to(device) for v in probe.shifted_pair())
    nsim = _api.nsim

    def replay(alter):
        seen = {}

        def lookup(a, b, paths, lengths):
            assert paths[0, :3].tolist() == [[0, 0], [1, 1], [1, 2]]
            used = paths.clone()
            if alter:
                used[0, 2, 0] = 2
            trace = {}
            similarity = nsim(a, b, used, lengths, trace=trace)
            seen.update(reference=a[0].clone(), gathered=trace["aligned_a"][0].clone())
            return similarity

        with monkeypatch.context() as patch:
            patch.setattr(_api, "nsim", lookup)
            return zimtohrli(pred, target).item(), seen

    score, original = replay(False)
    changed, altered = replay(True)
    # Google's score for this pair.
    assert score == pytest.approx(0.0007315874099731445, abs=2**-24, rel=0)
    frames = original["reference"]
    assert not torch.equal(frames[1], frames[2])
    assert torch.equal(original["gathered"][2], frames[1])
    assert torch.equal(altered["gathered"][2], frames[2])
    assert abs(changed - score) > 2**-24
    assert zimtohrli(pred, target).item() == score


def test_shifted_vjp_against_native_finite_differences(device, monkeypatch):
    # The development command checks both perturbations at all four steps
    # on Torch. Here we use the two finest independent SSE2 chords.
    target, pred = (v.to(device) for v in probe.shifted_pair())
    direction = pred / pred.abs().amax()
    nsim = _api.nsim
    stats = {}

    def trace_gradient_call(*args, **kwargs):
        if torch.is_grad_enabled():
            kwargs["trace"] = stats
        return nsim(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_api, "nsim", trace_gradient_call)
        record, gradient = probe.gradient_at(target, pred)

    # At path position eight the first row leaves the window. Band zero
    # isolates the temporal prefix subtraction from frequency accumulation.
    first_nine = stats["aligned_a"][0, :9, 0].detach()
    prefix = sum(first_nine.unbind())
    observed = stats["mean_a"][0, 8, 0].detach()
    assert observed == (prefix - first_nine[0]) * (1 / 40)
    assert observed != prefix * (1 / 40)

    branch = record["branch"]
    assert record["strict"] and record["live_nsim_verified"]
    assert record["backend"] == ("cuda_fused" if target.is_cuda else "torch")
    assert record["distance"] == pytest.approx(0.0007315874099731445, abs=2**-24, rel=0)
    assert branch["frames"] == [10, 10] and branch["scale"] == 1
    assert branch["winners"] == [732, 860]
    assert branch["path"] == [
        [0, 0], [1, 1], [1, 2], [2, 2], [2, 3], [3, 3], [3, 4],
        [4, 5], [5, 6], [6, 7], [7, 8], [8, 9],
    ]
    assert not branch["structure_floor"] and not branch["zero_variances"]
    assert branch["clamp"] == 0

    # Remove the two scaling derivatives while preserving forward values.
    factors = _perceptual._factors
    with monkeypatch.context() as patch:
        patch.setattr(_perceptual, "_factors", lambda maxima: factors(maxima).detach())
        unchanged, detached = probe.gradient_at(target, pred)
    assert unchanged == record
    assert torch.isfinite(detached).all() and detached.abs().amax() > 0

    for h, minus, plus in (
        (2**-10, 0.0007356405258178711, 0.0007276535034179688),
        (2**-11, 0.0007336139678955078, 0.0007296204566955566),
    ):
        slope = (plus - minus) / (2 * h)
        budget = 2 * probe.EPS / h + 0.005 * abs(slope)
        assert abs(slope) > 4 * budget
        chord = ((pred + h * direction).double() - (pred - h * direction).double()) / (2 * h)
        assert abs(gradient.double().dot(chord).item() - slope) <= budget
        assert abs(detached.double().dot(chord).item() - slope) > budget
