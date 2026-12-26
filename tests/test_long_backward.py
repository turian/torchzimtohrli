"""The gradient above the B*C*T ceiling: refused in public, and correct underneath.

Tracks https://github.com/turian/torchzimtohrli/issues/8. The public scorer
refuses gradients above 16,384 primal samples. We lift the ceiling inside one
test to check the backward pass that a longer limit would expose.
"""

import pytest
import torch
import torch.utils.checkpoint

from torchzimtohrli import _filterbank, _inputs, _perceptual, _resonator, zimtohrli
from torchzimtohrli._api import _diagnose, distance, distance_batch
from torchzimtohrli._nsim import nsim

RATE = 48_000


def signals(samples, lanes):
    """Unequal noisy pairs, so no scaling peak or alignment cost is tied."""
    generator = torch.Generator().manual_seed(8)
    reference = 0.3 * torch.randn(lanes, samples, generator=generator).clamp(-3, 3)
    noise = torch.randn(lanes, samples, generator=generator).clamp(-3, 3)
    return reference, 0.7 * reference + 0.05 * noise


def replay64(reference, estimate, paths, lengths):
    """Binary64 [lanes] distances on fixed alignment paths, with scaling winners.

    We repeat the perceptual and scaling steps because the public ones round
    their results to float32, which would turn finite differences into steps.
    """
    pcm = torch.cat((reference, estimate))
    drive = _resonator._run(
        (pcm[:, start : start + 2048] for start in range(0, pcm.shape[1], 2048)), pcm, None
    )
    coeff = _filterbank._coefficients(pcm.device)
    energy = _filterbank._run(
        drive, _filterbank._Coefficients(*(c.double() for c in coeff)), _filterbank._BLOCK
    )
    allocated = _perceptual.spectrogram_steps(reference.shape[1])
    noise = torch.tensor(_perceptual._NOISE, dtype=torch.float64)
    gain = torch.tensor(_perceptual._GAIN, dtype=torch.float64)
    bins = (energy[:, :allocated] + noise).log() * gain
    bins = torch.nn.functional.pad(bins, (0, 0, 0, allocated - bins.shape[1]))
    a, b = bins.chunk(2)
    maxima, winners = _perceptual._maxima(a, b)
    first, second = maxima.unbind(1)
    mid = 0.5 * (_perceptual._DOWN + _perceptual._UP)
    scaled = []
    for spectrum, own, other in ((a, first, second), (b, second, first)):
        power = torch.full_like(own, mid)
        power[own > other] = _perceptual._DOWN
        power[own < other] = _perceptual._UP
        scaled.append(spectrum * torch.pow(other / own, power)[:, None, None])
    return 1 - nsim(*scaled, paths, lengths), winners


def check_long_gradient(samples, lanes):
    """Compare the public float32 gradient with binary64 finite differences.

    The caller has lifted the ceiling. Return the slopes and the gradient.
    """
    reference, estimate = signals(samples, lanes)
    with torch.no_grad():
        trace = _diagnose(reference[:, None], estimate[:, None])
    paths, lengths = trace.paths, trace.lengths
    x = estimate.clone().requires_grad_()
    zimtohrli(x, reference).sum().backward()
    gradient = x.grad.double()

    reference, estimate = reference.double(), estimate.double()
    generator = torch.Generator().manual_seed(9)
    signs = torch.randint(0, 2, estimate.shape, generator=generator).double() * 2 - 1
    rows = []
    # One direction follows the gradient and one ignores it.
    for direction in (gradient / gradient.abs().amax(), signs):
        projected = float((gradient * direction).sum())
        for step in (1e-6, 5e-7):
            with torch.no_grad():
                up, up_winners = replay64(reference, estimate + step * direction, paths, lengths)
                down, down_winners = replay64(reference, estimate - step * direction, paths, lengths)
            assert torch.equal(up_winners, down_winners), "a scaling maximum moved"
            rows.append((float((up - down).sum()) / (2 * step), projected))
    return rows, x.grad


def test_backward_above_the_ceiling_matches_binary64_differences(monkeypatch):
    # One second, mono. About three times the longest length the tests reach otherwise.
    monkeypatch.setattr(_inputs, "_MAX_GRAD_LANE_SAMPLES", RATE)
    rows, gradient = check_long_gradient(RATE, 1)
    assert torch.isfinite(gradient).all()
    # Every tenth of the clip receives a gradient.
    assert (gradient.reshape(10, -1).abs().amax(1) > 0).all()
    for measured, projected in rows:
        assert abs(projected) > 0
        assert measured == pytest.approx(projected, rel=2e-3)

    # Negative control: drop the gradient of the second half of the clip.
    half = gradient.clone()
    half[:, RATE // 2 :] = 0
    measured, projected = rows[0]
    wrong = float((half.double() * gradient.double()).sum() / gradient.abs().amax())
    assert measured != pytest.approx(wrong, rel=2e-3)
    assert projected != pytest.approx(wrong, rel=2e-3)


@pytest.mark.parametrize("samples", [RATE, 10 * RATE])
@pytest.mark.parametrize("shape", [(), (2,), (4, 2)], ids=["mono", "stereo", "batch"])
def test_clips_of_one_to_ten_seconds_are_refused_not_silently_scored(samples, shape):
    zero = torch.zeros(())
    target = zero.expand(*shape, samples)
    preds = target.clone().requires_grad_()
    channel_dim = -2 if shape else None
    calls = [lambda: zimtohrli(preds, target, channel_dim=channel_dim)]
    if len(shape) == 2:
        calls.append(lambda: distance_batch(target, preds))
    else:
        calls.append(lambda: distance(target, preds))
    for call in calls:
        with pytest.raises(ValueError, match=r"autograd requires B\*C\*T <= 16384"):
            call()


def test_reentrant_checkpoint_refuses_a_long_clip_in_backward():
    # The reentrant forward runs without gradients, so the ceiling passes there.
    reference, estimate = signals(RATE, 1)
    x = estimate.clone().requires_grad_()
    score = torch.utils.checkpoint.checkpoint(
        lambda e: zimtohrli(e, reference), x, use_reentrant=True
    )
    with pytest.raises(ValueError, match="autograd requires"):
        score.sum().backward()
    assert x.grad is None
