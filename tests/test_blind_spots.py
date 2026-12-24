"""CPU controls for inherited blind spots of the score.

Each test supplies its own waveforms and pins a behavior of the pinned forward
profile that a user might not expect. A failure means the profile changed, so
the README text that cites this file needs another look.
"""

import math

import pytest
import torch

from torchzimtohrli._api import _diagnose, distance
from torchzimtohrli._resonator import drive

RATE = 48_000
FRAME = 564


def _sine(samples: int, hz: float) -> torch.Tensor:
    t = torch.arange(samples, dtype=torch.float64) / RATE
    return torch.sin(2 * math.pi * hz * t).float()


def _score(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    with torch.no_grad():
        return distance(reference, estimate).item()


def test_forward_walk_can_skip_most_of_the_reference():
    samples = 20 * FRAME
    reference = torch.zeros(samples)
    reference[31] = 1.0
    chord = 0.25 * (_sine(samples, 440) + _sine(samples, 880))
    reference[6 * FRAME :] = chord[6 * FRAME :]
    estimate = reference.clone()
    estimate[6 * FRAME :] = 0

    trace = _diagnose(reference[None, None], estimate[None, None])
    path = trace.paths[0, : int(trace.lengths[0])]
    # The walk reaches the last estimate frame and stops. Reference frames 6 to
    # 19, which hold the whole chord, never enter the similarity.
    assert path.amax(dim=0).tolist() == [5, 19]
    skipped = _score(reference, estimate)
    compared = _score(reference[6 * FRAME :], estimate[6 * FRAME :])
    assert compared > 0.005
    assert 0 < skipped < compared / 50


@pytest.mark.parametrize(
    "hz, decibels",
    [
        (0, 2.21),
        (400, 1.62),
        (1078.1, -26.77),
        (2800.8, -25.41),
        (13_000, 15.42),
        (22_000, 8.84),
        (24_000, 6.56),
    ],
)
def test_front_end_gain_has_notches_and_boosts(hz, decibels):
    impulse = torch.zeros(1 << 16)
    impulse[100] = 1
    response = drive(impulse[None])[0].double()
    angle = 2 * math.pi * hz / RATE * torch.arange(response.numel(), dtype=torch.float64)
    gain = torch.hypot((response * angle.cos()).sum(), (response * angle.sin()).sum())
    assert 20 * math.log10(gain.item()) == pytest.approx(decibels, abs=0.02)


def test_constant_offset_and_nyquist_outscore_an_audible_gain_change():
    samples = 20 * FRAME
    tone = 0.5 * _sine(samples, 1000)
    gain_change = _score(tone, tone * 10 ** (-6 / 20))
    silence = torch.zeros(samples)
    offset = torch.full((samples,), 0.5)
    nyquist = offset.clone()
    nyquist[1::2] = -0.5
    assert 0 < gain_change < 0.0005
    assert _score(silence, offset) > 20 * gain_change
    assert _score(silence, nyquist) > 50 * gain_change


def test_descending_the_distance_can_move_a_quiet_peak_further_away():
    samples = 8 * FRAME
    carrier = _sine(samples, 1000)
    peak = torch.zeros(samples)
    peak[2 * FRAME : 3 * FRAME] = 1
    reference = carrier * (0.4 * (1 - peak) + peak)

    def estimate(gain):
        return carrier * (0.15 * (1 - peak) + gain * peak)

    # The reference peak is 1.0. The estimate peak starts too quiet at 0.85.
    gain = torch.tensor(0.85, requires_grad=True)
    optimizer = torch.optim.SGD([gain], lr=20.0)
    start = _score(reference, estimate(0.85))
    for _ in range(7):
        optimizer.zero_grad()
        distance(reference, estimate(gain)).backward()
        optimizer.step()
    assert gain.item() < 0.65
    assert _score(reference, estimate(gain.item())) < start / 2
    # The score itself prefers the wrong direction, without any gradient.
    assert _score(reference, estimate(1.0)) > start


def test_a_mixture_can_score_further_than_its_far_endpoint():
    samples = 8 * FRAME
    low, high = 0.5 * _sine(samples, 1000), 0.3 * _sine(samples, 3000)
    reference, other = low + high, low - high
    half = _score(reference, 0.5 * reference + 0.5 * other)
    assert half > 10 * _score(reference, other) > 0
