"""Supplied-energy and supplied-spectrum checks for the pinned source profile."""

import math
from ctypes import c_float
from decimal import Decimal, localcontext
from struct import pack

import pytest
import torch

from torchzimtohrli import _perceptual
from torchzimtohrli._alignment import align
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


def test_every_accepted_length_allocates_one_step_per_frame_label():
    # Alignment windows count labels 0, 564, ... below the sample count. Scoring
    # allocates spectrogram_steps. Recheck this before raising the input limit.
    differ = [n for n in range(1, 816_000 + 1) if spectrogram_steps(n) != (n + 563) // 564]
    assert differ == []


@pytest.mark.parametrize("samples", [563, 564, 565, 1128, 1129])
def test_window_frame_labels_match_the_allocated_steps(samples):
    from torchzimtohrli import zimtohrli_details

    signal = torch.zeros(samples)
    signal[0] = 0.25
    _, alignment = zimtohrli_details(reference=signal, degraded=signal, return_alignment=True)
    for count in (1, 3):
        windows = alignment.windows(count, clock="later")
        assert windows.total_frames.sum(-1).tolist() == [spectrogram_steps(samples)]
        assert torch.equal(windows.step_counts.sum(-1), alignment.lengths)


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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_log_rounding_preserves_peak_tie_and_next_step(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    # Winning energies from delay-5077, then one binary32 step above the
    # second energy. Google scales only the last pair. The final scores
    # alone miss a spurious rescale when the two peaks should tie.
    energy = torch.zeros(3, 1, 128, device=device)
    energy[:, 0, 92] = torch.tensor(
        [10770685362176, 10770688507904, 10770689556480], device=device
    )
    bins = perceptual(energy, 564)
    trace = scale_fingerprint(bins[:1].expand(2, -1, -1), bins[1:])
    assert trace.branch.tolist() == [0, -1]
    assert trace.factors[0].tolist() == [1.0, 1.0]
    assert trace.factors[1, 1] < 1.0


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


# Scalar predictions from RescaleToMatchEnergy and Spectrogram::rescale.
# The C++ exponents and the factor argument are float. The ratio is double.
_GROW = 0.6310239126768997
_SHRINK = 0.5828284197882053


def _predict_factors(ratio, grow=_GROW, shrink=_SHRINK):
    return (
        c_float(math.pow(ratio, c_float(grow).value)).value,
        c_float(math.pow(1 / ratio, c_float(shrink).value)).value,
    )


def _words(values):
    return [pack(">f", x).hex() for x in values]


def test_scaling_precision_distinguishes_both_rounding_sites(monkeypatch):
    up, down = _predict_factors(7)
    # Independent high-precision derivation in docs/perceptual.md.
    with localcontext() as context:
        context.prec = 65
        predicted = [
            float(Decimal.from_float(ratio) ** Decimal.from_float(c_float(power).value))
            for ratio, power in ((7.0, _GROW), (1 / 7, _SHRINK))
        ]
    assert _words(predicted) == _words((up, down)) == ["405a80b8", "3ea4b609"]
    # Leaving the grow exponent wide and narrowing the shrink ratio early
    # each change one factor by one binary32 step on these operands.
    assert c_float(math.pow(7, _GROW)).value == up + 2**-22
    narrow_ratio = c_float(1 / 7).value
    assert c_float(math.pow(narrow_ratio, c_float(_SHRINK).value)).value == down + 2**-25

    # Unit bins expose the actual multipliers even on the side peaking at 7.
    reference = torch.tensor([[[1.0, 0.5]], [[1.0, 7.0]]])
    estimate = reference.flip(0)
    expected = torch.tensor([[up, down], [down, up]])
    trace = scale_fingerprint(reference, estimate)
    torch.testing.assert_close(trace.factors, expected, rtol=0, atol=0)
    a, b = scale_pair(reference, estimate)
    applied = torch.stack((a[:, 0, 0], b[:, 0, 0]), dim=1)
    torch.testing.assert_close(applied, expected, rtol=0, atol=0)

    # Narrow only the base at the power call, leaving the exponent and
    # evaluation precision unchanged. Only the reciprocal is inexact.
    power = torch.pow

    def round_before_power(ratio, exponent):
        assert ratio.tolist() == [[7, 1 / 7], [1 / 7, 7]]
        rounded = ratio.float().double()
        assert rounded.tolist() == [[7, narrow_ratio], [narrow_ratio, 7]]
        return power(rounded, exponent)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "pow", round_before_power)
        changed_a, changed_b = scale_pair(reference, estimate)
    assert (changed_a != a).nonzero().tolist() == [[1, 0, 0], [1, 0, 1]]
    assert (changed_b != b).nonzero().tolist() == [[0, 0, 0], [0, 0, 1]]
    assert _words(b[0, 0].tolist()) == ["3ea4b609", "40101f48"]
    assert _words(changed_b[0, 0].tolist()) == ["3ea4b60a", "40101f49"]
    assert torch.equal(changed_a, changed_b.flip(0))
    restored_a, restored_b = scale_pair(reference, estimate)
    assert torch.equal(restored_a, a) and torch.equal(restored_b, b)


@pytest.mark.parametrize("fault", ["swapped_powers", "equal_levels"])
def test_scaling_faults_before_alignment(monkeypatch, fault):
    # Only one band contributes to the successor costs in docs/perceptual.md.
    reference = torch.zeros(1, 3, 128)
    estimate = torch.zeros_like(reference)
    reference[0, :, 0] = torch.tensor([1, 0.25, 0.75])
    estimate[0, :, 0] = torch.tensor([4, 4, 1.5])

    def replay(factors, endpoint):
        a, b = scale_pair(reference, estimate)
        torch.testing.assert_close(a, reference * factors[0], rtol=0, atol=0)
        torch.testing.assert_close(b, estimate * factors[1], rtol=0, atol=0)
        paths, lengths = align(a, b)
        assert lengths.tolist() == [3]
        assert paths[0, :3].tolist() == [[0, 0], [1, 1], endpoint]
        return a, b

    baseline = replay(_predict_factors(4), [2, 1])
    grow, shrink = (_SHRINK, _GROW) if fault == "swapped_powers" else (0.5, 0.5)
    with monkeypatch.context() as patch:
        patch.setattr(_perceptual, "_UP", c_float(grow).value)
        patch.setattr(_perceptual, "_DOWN", c_float(shrink).value)
        endpoint = [2, 1] if fault == "swapped_powers" else [1, 2]
        changed = replay(_predict_factors(4, grow, shrink), endpoint)
        assert all(not torch.equal(x, y) for x, y in zip(baseline, changed, strict=True))
    replay(_predict_factors(4), [2, 1])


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
    assert torch.isfinite(reference.grad).all() and torch.isfinite(estimate.grad).all()
    for lane in (0, 1, 3):
        assert torch.equal(reference.grad[lane], torch.ones_like(reference[lane]))
        assert torch.equal(estimate.grad[lane], torch.ones_like(estimate[lane]))
    # Equal positive maxima keep the scale factors connected at the Clarke midpoint.
    mid = 0.5 * (_perceptual._DOWN + _perceptual._UP)
    torch.testing.assert_close(reference.grad[2], torch.tensor([[1.0 - 0.5 * mid, 1.0]]))
    torch.testing.assert_close(estimate.grad[2], torch.tensor([[1.0, 1.0 + 0.5 * mid]]))


def test_reference_scale_gradient_depends_on_estimate_winner():
    reference = torch.tensor([[[1.0, 0.5]]])
    estimate = torch.tensor([[[2.0, 4.0]]], requires_grad=True)
    scaled, _ = scale_pair(reference, estimate)
    scaled[0, 0, 1].backward()
    # d(0.5 * estimate_max^p)/d(estimate_max) for the active, unique winner.
    expected = 0.5 * 0.6310238838195801 * 2.3983592987060547 / 4.0
    torch.testing.assert_close(estimate.grad, torch.tensor([[[0.0, expected]]]))
