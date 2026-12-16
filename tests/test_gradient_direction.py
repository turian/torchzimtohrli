"""Direction and liveness of the waveform gradient on short seeded clips.

Each case is a mono 4,096-sample clip at 48 kHz (eight frames), inside the
16,384-sample autograd limit. We compare the gradient with the distance
itself, never with a second gradient implementation.
"""

import math

import pytest
import torch

from torchzimtohrli import _api, _perceptual, distance
from torchzimtohrli._api import _diagnose
from torchzimtohrli._nsim import nsim

N = 4096
ROUTE_ISSUE = "https://github.com/turian/torchzimtohrli/issues/216"
CLAMP_ISSUE = "https://github.com/turian/torchzimtohrli/issues/212"


def _rng(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def noise(seed: int = 1) -> torch.Tensor:
    """Gaussian noise at 0.3 with linear fades over the first and last quarter."""
    x = torch.randn(N, generator=_rng(seed)) * 0.3
    ramp = torch.linspace(0, 1, N // 4)
    x[: N // 4] *= ramp
    x[-(N // 4) :] *= ramp.flip(0)
    return x.clamp(-1, 1)


def tones(seed: int = 1) -> torch.Tensor:
    """Four unfaded sines between 100 Hz and 4.1 kHz with seeded phases."""
    g = _rng(seed)
    t = torch.arange(N, dtype=torch.float64) / 48_000
    f = 100 + 4000 * torch.rand(4, generator=g, dtype=torch.float64)
    phase = 2 * math.pi * torch.rand(4, generator=g, dtype=torch.float64)
    return (sum(torch.sin(2 * math.pi * f[k] * t + phase[k]) for k in range(4)) / 8).float()


def chirp(seed: int = 1) -> torch.Tensor:
    g = _rng(seed)
    f0 = 100 + 400 * float(torch.rand(1, generator=g))
    f1 = 3000 + 5000 * float(torch.rand(1, generator=g))
    t = torch.arange(N, dtype=torch.float64) / 48_000
    phase = 2 * math.pi * (f0 * t + (f1 - f0) * t * t / (2 * N / 48_000))
    return (0.4 * torch.sin(phase)).float()


def degrade(reference: torch.Tensor, family: str) -> torch.Tensor:
    if family.startswith("att"):
        return reference * 10 ** (-float(family[3:]) / 20)
    if family == "snr20":
        n = torch.randn(N, generator=_rng(1001))
        return (reference + n * reference.norm() / n.norm() / 10).clamp(-1, 1)
    if family == "clip":
        c = 0.5 * reference.abs().max()
        return reference.clamp(-c, c)
    raise ValueError(family)


def score(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    with torch.no_grad():
        return distance(reference, estimate).item()


def gradient(reference: torch.Tensor, estimate: torch.Tensor) -> tuple[float, torch.Tensor]:
    x = estimate.detach().clone().requires_grad_()
    value = distance(reference, x)
    (g,) = torch.autograd.grad(value, x)
    return value.item(), g


def route(reference: torch.Tensor, estimate: torch.Tensor) -> list[list[int]]:
    trace = _diagnose(reference[None, None], estimate[None, None])
    return trace.paths[0, : int(trace.lengths[0])].tolist()


@pytest.mark.parametrize(
    ("make", "family"),
    [(noise, "att3"), (noise, "snr20"), (tones, "att3"), (chirp, "att12")],
)
def test_gradient_and_secant_agree_toward_the_reference(make, family):
    # BP1. Along v = reference - estimate the projection and the secant over
    # 1% and 10% of the way must both be negative on these routes.
    reference = make()
    estimate = degrade(reference, family)
    v = reference - estimate
    d0, g = gradient(reference, estimate)
    assert d0 > 0
    assert g.double() @ v.double() < 0
    for step in (0.01, 0.1):
        assert score(reference, estimate + step * v) < d0


def test_scaling_term_carries_the_descent_sign_for_an_attenuated_tone(monkeypatch):
    # Negative control for the check above. On the attenuated tone the path
    # through the maxima decides the sign: without it the projection is positive.
    reference = tones()
    estimate = degrade(reference, "att3")
    v = (reference - estimate).double()
    _, g = gradient(reference, estimate)
    maxima = _perceptual._maxima

    def detached(a, b):
        values, indices = maxima(a, b)
        return values.detach(), indices

    monkeypatch.setattr(_perceptual, "_maxima", detached)
    _, without = gradient(reference, estimate)
    assert g.double() @ v < 0 < without.double() @ v
    # The two gradients differ only in the frames that feed the maximal cell.
    changed = (g != without).nonzero().flatten()
    assert changed.max() < 2 * 564


def _clipped_tone():
    reference = tones()
    estimate = degrade(reference, "clip")
    d0, g = gradient(reference, estimate)
    return reference, estimate, d0, g


def _sign_step(estimate: torch.Tensor, g: torch.Tensor, h: float):
    x = (estimate - h * torch.sign(g)).clamp(-1, 1)
    return x, float(g.double() @ (x - estimate).double())


def test_sign_descent_on_the_clipped_tone_crosses_a_route_change():
    # BZ1 characterization, https://github.com/turian/torchzimtohrli/issues/216,
    # observed on macOS arm64. Each per-sample step h is a fraction of one
    # Adam step at learning rate 1e-3. Below the change the secant follows the
    # projection; from h = 1e-5 on, the route differs from the start.
    reference, estimate, d0, g = _clipped_tone()
    start = route(reference, estimate)
    small, projected = _sign_step(estimate, g, 3e-6)
    assert route(reference, small) == start
    assert projected < 0
    assert abs((score(reference, small) - d0) - projected) < 0.1 * abs(projected)
    for h in (1e-5, 1e-4):
        x, projected = _sign_step(estimate, g, h)
        assert route(reference, x) != start
        assert projected < 0


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=ROUTE_ISSUE)
def test_sign_descent_on_the_clipped_tone_does_not_raise_the_distance():
    # The fixed-route gradient promises a decrease of 4e-6 at h = 1e-5. The
    # route changes before that step and the distance jumps by about 1.3e-4.
    reference, estimate, d0, g = _clipped_tone()
    for h in (1e-5, 3e-5, 1e-4):
        x, projected = _sign_step(estimate, g, h)
        assert projected < 0
        assert score(reference, x) <= d0


def _advanced_noise(tail_gain: float) -> tuple[torch.Tensor, torch.Tensor]:
    reference = noise()
    advance = 2 * 564
    tail = 0.3 * tail_gain * torch.randn(advance, generator=_rng(advance))
    return reference, torch.cat((reference[advance:], tail)).clamp(-1, 1)


def test_estimate_frames_after_the_first_edge_stop_get_no_gradient():
    # BP4 characterization, https://github.com/turian/torchzimtohrli/issues/217.
    # The estimate leads by two frames, so the route reaches the last
    # reference frame first and never visits estimate frames 6 and 7. Every
    # sample that feeds only those frames has an exactly zero derivative,
    # although its content changes the distance.
    reference, estimate = _advanced_noise(1.0)
    path = route(reference, estimate)
    assert path[-1] == [7, 5]
    d0, g = gradient(reference, estimate)
    # Frame 5 ends at 6 * 564 = 3384. The FIR reads 31 samples ahead.
    first_unread = 6 * 564 + 30
    assert d0 > 0
    assert torch.count_nonzero(g[:first_unread]) == first_unread
    assert torch.count_nonzero(g[first_unread:]) == 0
    louder = _advanced_noise(2.0)[1]
    assert torch.equal(louder[:2968], estimate[:2968])
    assert score(reference, louder) > 1.2 * d0
    # Doubling the tail moves the estimate maximum into frame 6, and the
    # gradient reaches the tail through the scaling factor.
    assert route(reference, louder)[-1][1] == 7
    assert torch.count_nonzero(gradient(reference, louder)[1][first_unread:]) > 0


def _pre_clamp(reference: torch.Tensor, estimate: torch.Tensor) -> tuple[float, torch.Tensor]:
    """Differentiate the similarity before the final clamp, using the public stages."""
    x = estimate.detach().clone().requires_grad_()
    trace = _diagnose(reference[None, None], x[None, None])
    stats = {}
    nsim(trace.scaled_reference, trace.scaled_estimate, trace.paths, trace.lengths, trace=stats)
    (g,) = torch.autograd.grad(1 - stats["pre_clamp"].sum(), x)
    return stats["pre_clamp"].item(), g


@pytest.mark.parametrize("make", [noise, tones, chirp])
def test_a_tenth_of_a_decibel_rounds_the_similarity_to_one(make):
    # BZ2 characterization. A 0.1 dB attenuation scores exactly zero with an
    # exactly zero gradient. The binary32 similarity is exactly one before the
    # clamp, and the clamp's derivative at its bound is zero. The same quantity
    # before the clamp has a nonzero derivative toward the reference.
    reference = make()
    estimate = reference * 10 ** (-0.1 / 20)
    d0, g = gradient(reference, estimate)
    assert d0 == 0 and torch.count_nonzero(g) == 0
    similarity, before = _pre_clamp(reference, estimate)
    assert similarity == 1.0
    assert before.double() @ (reference - estimate).double() < 0


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=CLAMP_ISSUE)
def test_a_tenth_of_a_decibel_has_a_descent_direction():
    reference = noise()
    estimate = reference * 10 ** (-0.1 / 20)
    _, g = gradient(reference, estimate)
    assert g.double() @ (reference - estimate).double() < 0


@pytest.mark.parametrize("samples", [3, 31, 32, 33, 565])
def test_every_sample_of_a_short_generic_input_has_a_gradient(samples):
    # BZ13. The last drive sample never reaches the third accumulator, but the
    # 31-sample FIR lookahead feeds every input sample into earlier drives.
    g = _rng(samples)
    reference = (torch.rand(samples, generator=g) * 2 - 1) * 0.9
    estimate = (torch.rand(samples, generator=g) * 2 - 1) * 0.9
    d0, grad = gradient(reference, estimate)
    assert d0 > 0 and torch.count_nonzero(grad) == samples


def test_a_detached_last_sample_is_detected(monkeypatch):
    # Negative control for the structural zero check above.
    drive = _api.drive

    def detach_last(waveforms, **kwargs):
        cut = torch.cat((waveforms[:, :-1], waveforms[:, -1:].detach()), 1)
        return drive(cut, **kwargs)

    monkeypatch.setattr(_api, "drive", detach_last)
    g = _rng(33)
    reference = (torch.rand(33, generator=g) * 2 - 1) * 0.9
    estimate = (torch.rand(33, generator=g) * 2 - 1) * 0.9
    _, grad = gradient(reference, estimate)
    assert grad[-1] == 0 and torch.count_nonzero(grad[:-1]) == 32


def test_a_single_sample_is_never_read():
    # A one-sample drive never reaches the last accumulator. Both spectrograms
    # equal the loudness of silence, so every pair scores exactly zero.
    for value in (-1.0, -0.25, 0.5, 1.0):
        d0, g = gradient(torch.tensor([value]), torch.tensor([-value / 2]))
        assert d0 == 0 and g.item() == 0
