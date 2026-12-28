"""Check the weighting and gradient of the experimental segment average."""

import pytest
import torch

from examples import long_clips
from torchzimtohrli import zimtohrli

SEGMENT, HOP = 1_200, 600


def _pair(samples):
    generator = torch.Generator().manual_seed(samples)
    target = 0.5 * (torch.rand(2, samples, generator=generator) - 0.5)
    noise = 0.1 * (torch.rand(2, samples, generator=generator) - 0.5)
    return target + noise, target


def test_periodic_windows_at_half_overlap_sum_to_one_inside():
    window = torch.hann_window(SEGMENT, periodic=True, dtype=torch.float64)
    total = window[:HOP] + window[HOP:]
    assert torch.allclose(total, torch.ones_like(total), rtol=0, atol=1e-12)
    # The symmetric window does not, so the choice matters.
    symmetric = torch.hann_window(SEGMENT, periodic=False, dtype=torch.float64)
    assert not torch.allclose(symmetric[:HOP] + symmetric[HOP:], total, rtol=0, atol=1e-6)


def test_weights_at_both_ends_and_for_a_moved_last_segment():
    starts, weights = long_clips.segment_plan(3_000, SEGMENT, HOP)
    assert starts == [0, 600, 1_200, 1_800]
    # The end segments also own their unshared half. Sample zero has no window weight.
    expected = torch.tensor([899.5, 600.0, 600.0, 899.5], dtype=torch.float64) / 2_999
    assert torch.allclose(weights, expected, rtol=0, atol=1e-12)

    starts, weights = long_clips.segment_plan(3_001, SEGMENT, HOP)
    assert starts == [0, 600, 1_200, 1_800, 1_801]
    assert weights.sum().item() == pytest.approx(1) and weights[-1] < weights[1]

    for samples in (1, SEGMENT):
        starts, weights = long_clips.segment_plan(samples, SEGMENT, HOP)
        assert starts == [0] and weights.tolist() == [1]
    with pytest.raises(ValueError):
        long_clips.segment_plan(3_000, SEGMENT, SEGMENT)


def test_one_segment_is_the_ordinary_score():
    preds, target = _pair(SEGMENT)
    observed = long_clips.segment_average(preds, target, segment=SEGMENT)
    assert torch.equal(observed, zimtohrli(preds, target))


def test_gradient_accumulates_one_segment_at_a_time(monkeypatch):
    preds, target = _pair(2_500)
    starts, weights = long_clips.segment_plan(2_500, SEGMENT, HOP)

    # Retain every segment's graph together as the independent comparison.
    whole = preds.clone().requires_grad_()
    values = torch.stack(
        [
            zimtohrli(whole[:, a : a + SEGMENT], target[:, a : a + SEGMENT]).double()
            for a in starts
        ]
    )
    scores = (weights[:, None] * values).sum(0)
    scores.mean().backward()

    lengths, held = [], []

    def released():
        # Backward frees a graph, so a second pass over it fails. A kept graph would allow one.
        with pytest.raises(RuntimeError, match="backward through the graph a second time"):
            torch.autograd.grad(held[-1].sum(), split)

    def observe(preds, target, **kwargs):
        if held:
            released()
        lengths.append(preds.shape[-1])
        held.append(zimtohrli(preds, target, **kwargs))
        return held[-1]

    monkeypatch.setattr(long_clips, "zimtohrli", observe)
    split = preds.clone().requires_grad_()
    observed = long_clips.segment_average(split, target, segment=SEGMENT)
    released()
    assert lengths == [SEGMENT] * len(starts)
    assert not observed.requires_grad
    assert torch.allclose(observed.double(), scores.detach(), rtol=0, atol=1e-7)
    assert whole.grad.abs().max() > 0
    assert torch.allclose(split.grad, whole.grad, rtol=1e-5, atol=1e-9)

    # Equal weights give a different gradient, so the check can see the weighting.
    uniform = preds.clone().requires_grad_()
    torch.stack(
        [zimtohrli(uniform[:, a : a + SEGMENT], target[:, a : a + SEGMENT]) for a in starts]
    ).mean().backward()
    assert not torch.allclose(uniform.grad, whole.grad, rtol=1e-5, atol=1e-9)


def test_targets_may_not_require_gradients():
    preds, target = _pair(SEGMENT)
    with pytest.raises(ValueError, match="only predictions"):
        long_clips.segment_average(preds, target.requires_grad_(), segment=SEGMENT)


def test_recipe_runs(capsys):
    long_clips.main()
    assert "Segment average (experimental)" in capsys.readouterr().out
