"""Supplied-energy and supplied-spectrum checks for the pinned source profile."""

import pytest
import torch

from torchzimtohrli import _perceptual
from torchzimtohrli._perceptual import (
    perceptual,
    scale_fingerprint,
    scale_pair,
    spectrogram_steps,
)


@pytest.mark.parametrize(
    ("samples", "steps"),
    [
        (0, 0),
        (1, 1),
        (31, 1),
        (32, 1),
        (33, 1),
        (563, 1),
        (564, 1),
        (565, 2),
        (1127, 2),
        (1128, 2),
        (1129, 3),
        (384_000, 681),
        (480_000, 852),
    ],
)
def test_allocated_frames(samples, steps):
    assert spectrogram_steps(samples) == steps
    assert perceptual(torch.zeros(1, steps, 128), samples).shape == (1, steps, 128)


@pytest.mark.parametrize(
    ("samples", "emitted", "allocated"),
    [(16_777_309, 29_748, 29_747), (25_233_924, 44_741, 44_742)],
)
def test_binary32_allocation_can_disagree_with_emission(samples, emitted, allocated):
    # Only exercise the small mapped frame array, never an alignment grid.
    assert (samples + 563) // 564 == emitted
    assert spectrogram_steps(samples) == allocated
    energy = torch.zeros(1, emitted, 128)
    energy[:, -1] = 2_345_678
    mapped = perceptual(energy, samples)
    assert mapped.shape == (1, allocated, 128)
    if allocated > emitted:
        assert torch.count_nonzero(mapped[:, -1]) == 0
        assert mapped[0, -2, 0].item() == pytest.approx(10.332575, abs=2e-6)
    else:
        assert torch.equal(mapped[:, -1], mapped[:, 0])
        assert mapped[0, -1, 0].item() == pytest.approx(9.363868, abs=2e-6)


@pytest.mark.parametrize(("samples", "wrong_count"), [(564, 2), (565, 1)])
def test_detect_extra_flush_or_missing_tail(samples, wrong_count):
    with pytest.raises(ValueError, match="emitted frames"):
        perceptual(torch.zeros(1, wrong_count, 128), samples)


def test_loudness_floor_slope_changes_and_single_band_perturbation():
    # Scalar evaluation of the pinned LoudnessDb loop with binary32 rounding
    # after each addition. See docs/perceptual.md for provenance.
    bands = [0, 3, 4, 5, 31, 63, 92, 93, 127]
    baseline = torch.tensor(
        [9.36386776, 9.32667446, 9.29242229, 9.28951645, 6.49166870,
         11.63399220, 23.88850594, 23.10886192, 15.03416920]
    )
    energy = torch.zeros(2, 2, 128)
    energy[1, 1, 92] = 2_345_678
    mapped = perceptual(energy, 565)
    torch.testing.assert_close(mapped[0, 0, bands], baseline, rtol=0, atol=3e-6)
    assert mapped[0, 0].argmax().item() == 92
    assert mapped[1, 1, 92].item() == pytest.approx(26.396887, abs=3e-6)
    assert (mapped[1] != mapped[0]).nonzero().tolist() == [[1, 92]]


def test_directional_scaling_and_winner_coordinates():
    # Fourfold gap. The smaller maximum grows by 4^0.631... and the larger
    # shrinks by (1/4)^0.582... . Neither maximum equals the other afterward.
    small = torch.zeros(1, 2, 128)
    small[0, 1, 11] = -1.0
    small[0, 0, 2] = 0.25
    large = torch.zeros_like(small)
    large[0, 0, 7] = 4.0
    large[0, 1, 1] = 2.0
    reference = torch.cat((small, large))
    estimate = torch.cat((large, small))
    trace = scale_fingerprint(reference, estimate)
    assert trace.indices.tolist() == [[139, 7], [7, 139]]
    assert trace.maxima.tolist() == [[1.0, 4.0], [4.0, 1.0]]
    assert trace.branch.tolist() == [-1, 1]
    assert trace.margins.tolist() == [[0.75, 2.0], [2.0, 0.75]]
    up, down = 2.3983592987060547, 0.4457612633705139
    expected = torch.tensor([[up, down], [down, up]])
    torch.testing.assert_close(trace.factors, expected, rtol=2e-7, atol=0)
    a, b = scale_pair(reference, estimate)
    torch.testing.assert_close(a, reference * expected[:, 0, None, None])
    torch.testing.assert_close(b, estimate * expected[:, 1, None, None])
    assert a[0].abs().max() > b[0].abs().max()


def test_cached_unscaled_reference_is_independent_of_lane_and_call_order():
    base = torch.linspace(1, 2, 128).reshape(1, 1, 128)
    reference = base.expand(3, -1, -1)
    estimate = base * torch.tensor([4.0, 0.25, 1.0])[:, None, None]
    original = reference.clone(), estimate.clone()
    a, b = scale_pair(reference, estimate)
    assert not torch.equal(a[0], a[1])
    for i in [2, 1, 0, 1]:
        ra, rb = scale_pair(reference[i : i + 1], estimate[i : i + 1])
        torch.testing.assert_close(ra[0], a[i])
        torch.testing.assert_close(rb[0], b[i])
    assert torch.equal(reference, original[0])
    assert torch.equal(estimate, original[1])


def test_one_binary32_step_changes_the_scaling_branch():
    below, above = 1.0 - 2**-24, 1.0 + 2**-23
    reference = torch.zeros(3, 2, 128)
    reference[:, 0, 0] = 1.0
    estimate = torch.zeros_like(reference)
    estimate[:, 0, 127] = -below
    estimate[:, 1, 0] = torch.tensor([below, 1.0, above])
    trace = scale_fingerprint(reference, estimate)
    # The two equal magnitudes straddle a frame boundary in the first lane.
    assert trace.indices[:, 1].tolist() == [127, 128, 128]
    assert trace.margins[:, 1].tolist() == [0, 2**-24, 3 * 2**-24]
    assert trace.branch.tolist() == [1, 0, -1]
    # The source's double powers round to these adjacent binary32 words.
    # A tolerance-based equality guard would suppress both active branches.
    assert trace.factors.tolist() == [[below, 1.0], [1.0, 1.0], [above, below]]
    scaled, _ = scale_pair(reference, estimate)
    assert scaled[:, 0, 0].tolist() == [below, 1.0, above]


@pytest.mark.parametrize("fault", ["stale_reference", "batch_maximum"])
def test_last_lane_outlier_distinguishes_scaling_faults(monkeypatch, fault):
    # Fourteen lanes share one reference. Only the final estimate has a peak
    # in the second frame that should change the reference's first frame.
    reference = torch.zeros(1, 2, 128)
    reference[0, 0, 0] = 1.0
    reference = reference.expand(14, -1, -1)
    estimate = reference.clone()
    estimate[-1, 1, 127] = 4.0
    expected = reference.clone()
    expected[-1, 0, 0] = 2.3983592987060547  # binary32(4 ** binary32(0.6310239126768997))
    assert torch.equal(scale_pair(reference, estimate)[0], expected)

    factors = _perceptual._factors

    def mutated(maxima):
        if fault == "batch_maximum":
            return factors(maxima.amax(dim=0, keepdim=True).expand_as(maxima))
        result = factors(maxima)
        result[:, 0] = result[0, 0].clone()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(_perceptual, "_factors", mutated)
        wrong, _ = scale_pair(reference, estimate)
        affected = (wrong != expected).nonzero().tolist()
        lanes = [13] if fault == "stale_reference" else range(13)
        assert affected == [[lane, 0, 0] for lane in lanes]
    assert torch.equal(scale_pair(reference, estimate)[0], expected)


def test_zero_and_tied_maxima_are_identity_with_finite_backward():
    reference = torch.tensor([[[0.0, 0.0]], [[3.0, 1.0]], [[2.0, 2.0]], [[0.0, 0.0]]])
    estimate = torch.tensor([[[4.0, 0.0]], [[0.0, 0.0]], [[1.0, 2.0]], [[0.0, 0.0]]])
    trace = scale_fingerprint(reference, estimate)
    assert trace.branch.tolist() == [0, 0, 0, 0]
    assert trace.indices[2].tolist() == [0, 1]
    assert trace.margins[2].tolist() == [0.0, 1.0]
    a, b = scale_pair(reference.requires_grad_(), estimate.requires_grad_())
    assert torch.equal(a, reference)
    assert torch.equal(b, estimate)
    (a.sum() + b.sum()).backward()
    assert torch.equal(reference.grad, torch.ones_like(reference))
    assert torch.equal(estimate.grad, torch.ones_like(estimate))


def test_reference_scale_gradient_depends_on_estimate_winner():
    reference = torch.tensor([[[1.0, 0.5]]])
    estimate = torch.tensor([[[2.0, 4.0]]], requires_grad=True)
    scaled, _ = scale_pair(reference, estimate)
    scaled[0, 0, 1].backward()
    # d(0.5 * estimate_max^p)/d(estimate_max) for the active, unique winner.
    expected = 0.5 * 0.6310238838195801 * 2.3983592987060547 / 4.0
    torch.testing.assert_close(estimate.grad, torch.tensor([[[0.0, expected]]]))
