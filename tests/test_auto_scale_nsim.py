"""Follow pair-dependent scaling into NSIM during automatic waveform scoring."""

import pytest
import torch

from tools.probe_gradients import waveform_pair
from torchzimtohrli import _api, _cuda_fused, _perceptual, zimtohrli


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_auto_scale_direction_reaches_aligned_bins(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    # Eight frames including the partial tail. Both rows share the same
    # stereo reference. The first swaps channels, the second is unchanged.
    signal, _ = waveform_pair(4096)
    stereo = torch.stack((torch.zeros_like(signal), signal)).to(device)
    target = stereo.expand(2, -1, -1)
    preds = torch.stack((stereo.flip(0), stereo))
    before = target.clone(), preds.clone()

    def replay():
        trace = {}
        frontend, maxima, nsim = _cuda_fused.frontend, _perceptual._maxima, _api.nsim

        def observe_frontend(pcm):
            trace["fused"] = tuple(pcm.shape)
            return frontend(pcm)

        def observe_maxima(a, b):
            values, indices = maxima(a, b)
            trace.update(reference=a, estimate=b, winners=indices)
            return values, indices

        def observe_nsim(a, b, paths, lengths, **options):
            trace.update(scaled_a=a, scaled_b=b, paths=paths, lengths=lengths)
            return nsim(a, b, paths, lengths, trace=trace, **options)

        with monkeypatch.context() as patch:
            patch.setattr(_cuda_fused, "frontend", observe_frontend)
            patch.setattr(_perceptual, "_maxima", observe_maxima)
            patch.setattr(_api, "nsim", observe_nsim)
            scores = zimtohrli(preds, target)
        assert trace.get("fused") == ((8, 4096) if device == "cuda" else None)
        assert scores.device == preds.device and scores.shape == (2, 2)
        assert torch.equal(scores.flatten(), 1 - trace["pre_clamp"].clamp(0, 1))
        return scores, trace

    def check_direction(trace):
        # The silence maximum is band 92 in each frame (docs/perceptual.md).
        quiet, loud = trace["reference"][:2]
        assert quiet.shape == (8, 128) and quiet.argmax().item() == 92
        assert trace["winners"][0, 0] == trace["winners"][1, 1] == 92
        assert torch.equal(quiet, quiet[0].expand_as(quiet))
        assert quiet.max() < loud.max()
        assert torch.equal(trace["estimate"][:2], trace["reference"][:2].flip(0))
        # For peak ratio r > 1 the new quiet/loud ratio is
        # r**(0.6310239 + 0.5828284 - 1) > 1. The path starts at (0,0).
        peak = trace["aligned_a"][0, 0, 92]
        assert peak > trace["scaled_b"][0].max(), "wrong scale direction at NSIM"
        assert torch.equal(trace["scaled_a"][:2], trace["scaled_b"][:2].flip(0))
        for side in ("a", "b"):
            assert torch.equal(trace[f"aligned_{side}"][:, 0], trace[f"scaled_{side}"][:, 0])

    original, trace = replay()
    check_direction(trace)
    factors = _perceptual._factors
    with monkeypatch.context() as patch:
        patch.setattr(_perceptual, "_factors", lambda peaks: factors(peaks).flip(1))
        wrong, altered = replay()
        for name in ("reference", "estimate"):
            assert torch.equal(altered[name], trace[name])
        with pytest.raises(AssertionError, match="wrong scale direction at NSIM"):
            check_direction(altered)
        assert (wrong[0] != original[0]).all()
        assert torch.equal(wrong[1], original[1])

    restored, recovered = replay()
    check_direction(recovered)
    for name in ("paths", "lengths", "aligned_a", "aligned_b"):
        assert torch.equal(recovered[name], trace[name])
    assert torch.equal(restored, original)
    assert torch.equal(zimtohrli(preds.flip(0), target), original.flip(0))
    assert torch.equal(zimtohrli(preds[0], target[0]), original[0])
    assert torch.equal(target, before[0]) and torch.equal(preds, before[1])
