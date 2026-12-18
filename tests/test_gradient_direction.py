"""Direction and liveness of the waveform gradient on short seeded clips.

The direction, route, tail and clamp cases are mono 4,096-sample clips at
48 kHz (eight frames); the short-input cases use 1 to 565 samples. Every case
is inside the 16,384-sample autograd limit. We compare the gradient with the
distance itself, never with a second gradient implementation.
"""

import math

import pytest
import torch

from torchzimtohrli import _api, _perceptual, distance, distance_batch
from torchzimtohrli._api import _diagnose
from torchzimtohrli._nsim import nsim

N = 4096
ROUTE_ISSUE = "https://github.com/turian/torchzimtohrli/issues/216"
ROUTE_XFAIL_REASON = (
    f"{ROUTE_ISSUE}: cannot pass while the forward profile is pinned; "
    "an XPASS means the witness moved, not that the discontinuity was resolved"
)
CLAMP_ISSUE = "https://github.com/turian/torchzimtohrli/issues/212"


def _clamp_boundary_zero() -> bool:
    """Return True when torch.clamp(0, 1) emits subgradient 0 at x == 1.0 (PyTorch >= 2.14)."""
    probe = torch.tensor(1.0, requires_grad=True)
    return torch.autograd.grad(probe.clamp(0, 1), probe)[0].item() == 0.0


_CLAMP_BOUNDARY_ZERO = _clamp_boundary_zero()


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


def _score_batch(references: torch.Tensor, estimates: torch.Tensor) -> list[float]:
    with torch.no_grad():
        values = distance_batch(references[:, None], estimates[:, None], reduction="none")
    return values.squeeze(1).tolist()


def gradient(reference: torch.Tensor, estimate: torch.Tensor) -> tuple[float, torch.Tensor]:
    x = estimate.detach().clone().requires_grad_()
    value = distance(reference, x)
    (g,) = torch.autograd.grad(value, x)
    return value.item(), g.detach()


def _gradient_batch(
    references: torch.Tensor, estimates: torch.Tensor
) -> tuple[list[float], torch.Tensor]:
    x = estimates.detach().clone().requires_grad_()
    values = distance_batch(references[:, None], x[:, None], reduction="none").squeeze(1)
    (g,) = torch.autograd.grad(values.sum(), x)
    return values.detach().tolist(), g.detach()


def _routes_batch(references: torch.Tensor, estimates: torch.Tensor) -> list[list[list[int]]]:
    with torch.no_grad():
        trace = _diagnose(references[:, None], estimates[:, None])
    return [
        trace.paths[i, : int(trace.lengths[i])].tolist()
        for i in range(references.shape[0])
    ]


# Secant steps whose decrease is at least 10 binary32 spacings of
# 1 - similarity (2**-24): at 1%, noise/att3, tones/att3 and noise/snr20
# decrease by only 2, 2 and 9 spacings on macOS arm64 (1, 2 and 8 on Linux
# x86-64), whereas at 10% they decrease by 13, 26 and 83 spacings (13, 26
# and 82 on Linux x86-64), and chirp/att12 decreases by 118 spacings at 1%
# and 912 (911 on Linux x86-64) at 10%.
_DESCENT_SPECS = (
    ("noise-att3", noise, "att3", (0.1,)),
    ("noise-snr20", noise, "snr20", (0.1,)),
    ("tones-att3", tones, "att3", (0.1,)),
    ("chirp-att12", chirp, "att12", (0.01, 0.1)),
)


@pytest.fixture(scope="module")
def _descent_cache() -> dict[
    str, tuple[torch.Tensor, torch.Tensor, float, torch.Tensor, dict[float, float]]
]:
    # Batch through distance_batch (single-pair distance is exercised by
    # _clipped_tone and the short-input tests). Four 4,096-sample clips reach
    # the 16,384 B*C*T autograd limit; a fifth case would need a second batch.
    references = torch.stack([make() for _, make, _, _ in _DESCENT_SPECS])
    estimates = torch.stack(
        [degrade(references[i], family) for i, (_, _, family, _) in enumerate(_DESCENT_SPECS)]
    )
    distances, grads = _gradient_batch(references, estimates)

    secant_refs = []
    secant_ests = []
    secant_index = []
    for i, (name, _, _, steps) in enumerate(_DESCENT_SPECS):
        direction = references[i] - estimates[i]
        for step in steps:
            secant_refs.append(references[i])
            secant_ests.append(estimates[i] + step * direction)
            secant_index.append((name, step))
    secant_values = _score_batch(torch.stack(secant_refs), torch.stack(secant_ests))
    secants_by_case: dict[str, dict[float, float]] = {name: {} for name, _, _, _ in _DESCENT_SPECS}
    for (name, step), value in zip(secant_index, secant_values, strict=True):
        secants_by_case[name][step] = value

    return {
        name: (
            references[i].detach(),
            estimates[i].detach(),
            distances[i],
            grads[i].detach(),
            secants_by_case[name],
        )
        for i, (name, _, _, _) in enumerate(_DESCENT_SPECS)
    }


@pytest.fixture
def descent_case(_descent_cache):
    def get(name: str):
        reference, estimate, d0, g, secants = _descent_cache[name]
        return reference.clone(), estimate.clone(), d0, g.clone(), dict(secants)

    return get


@pytest.mark.parametrize("name", [name for name, _, _, _ in _DESCENT_SPECS])
def test_gradient_and_secant_agree_toward_the_reference(name, descent_case):
    # Along v = reference - estimate the projection and each checked
    # secant must both be negative on these routes.
    reference, estimate, d0, g, secants = descent_case(name)
    v = reference - estimate
    assert d0 > 0
    assert g.double() @ v.double() < 0
    for step_score in secants.values():
        assert step_score < d0


def test_scaling_term_carries_the_descent_sign_for_an_attenuated_tone(monkeypatch, descent_case):
    # Negative control for the check above. On the attenuated tone the path
    # through the maxima decides the sign: without it the projection is positive.
    reference, estimate, _, g, _ = descent_case("tones-att3")
    v = (reference - estimate).double()
    maxima = _perceptual._maxima

    def detached(a, b):
        values, indices = maxima(a, b)
        return values.detach(), indices

    monkeypatch.setattr(_perceptual, "_maxima", detached)
    _, without_batch = _gradient_batch(reference[None], estimate[None])
    without = without_batch[0]
    assert g.double() @ v < 0 < without.double() @ v
    # The two gradients differ only in frame 0 plus the 31-sample FIR lookahead
    # that feeds the maximal cell.
    changed = (g != without).nonzero().flatten()
    assert changed.max() < 564 + 31


def _clipped_tone() -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
    reference = tones()
    estimate = degrade(reference, "clip")
    d0, g = gradient(reference, estimate)
    return reference.detach(), estimate.detach(), d0, g.detach()


@pytest.fixture(scope="module")
def _clipped_tone_cache() -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
    return _clipped_tone()


@pytest.fixture
def clipped_tone(_clipped_tone_cache) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
    reference, estimate, d0, g = _clipped_tone_cache
    return reference.clone(), estimate.clone(), d0, g.clone()


def _sign_step(estimate: torch.Tensor, g: torch.Tensor, h: float):
    x = (estimate - h * torch.sign(g)).clamp(-1, 1)
    return x, float(g.double() @ (x - estimate).double())


def test_sign_descent_on_the_clipped_tone_crosses_a_route_change(clipped_tone):
    # Route-change characterization, https://github.com/turian/torchzimtohrli/issues/216,
    # observed on macOS arm64 and Linux x86-64 CI. Each per-sample step h is a
    # fraction of one Adam step at learning rate 1e-3. Below the change
    # (h = 3e-6, a 20-spacing binary32 decrease; the 10% tolerance accepts 19
    # to 22 spacings) the secant follows the projection; from h = 1e-5 on, the
    # route differs from the start.
    reference, estimate, d0, g = clipped_tone
    small, small_projected = _sign_step(estimate, g, 3e-6)
    step_1e5, proj_1e5 = _sign_step(estimate, g, 1e-5)
    step_1e4, proj_1e4 = _sign_step(estimate, g, 1e-4)
    start, small_route, route_1e5, route_1e4 = _routes_batch(
        reference.expand(4, -1), torch.stack((estimate, small, step_1e5, step_1e4))
    )
    assert small_route == start
    assert small_projected < 0
    assert abs((score(reference, small) - d0) - small_projected) < 0.1 * abs(small_projected)
    for step_route, projected in ((route_1e5, proj_1e5), (route_1e4, proj_1e4)):
        assert step_route != start
        assert projected < 0


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=ROUTE_XFAIL_REASON)
def test_sign_descent_on_the_clipped_tone_does_not_raise_the_distance(clipped_tone):
    # The fixed-route gradient promises a decrease of 4e-6 at h = 1e-5. The
    # route changes before that step and the distance jumps by about 1.3e-4.
    # This check cannot pass while the forward profile is pinned; an unexpected
    # pass means the witness moved rather than that #216 was resolved.
    reference, estimate, d0, g = clipped_tone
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
    # First-edge-stop characterization, https://github.com/turian/torchzimtohrli/issues/217.
    # The estimate leads by two frames, so the route reaches the last
    # reference frame first and never visits estimate frames 6 and 7. Every
    # sample that feeds only those frames has an exactly zero derivative:
    # zeroing the unread tail leaves the distance unchanged, whereas zeroing
    # the preceding read frame changes it and doubling the tail moves the
    # maximum and route and raises the distance.
    reference, estimate = _advanced_noise(1.0)
    louder = _advanced_noise(2.0)[1]
    assert torch.equal(louder[:2968], estimate[:2968])

    refs = reference.expand(2, -1)
    pair = torch.stack((estimate, louder))
    path, louder_path = _routes_batch(refs, pair)
    assert path[-1] == [7, 5]
    (d0, d_louder), grads = _gradient_batch(refs, pair)
    g, g_louder = grads[0], grads[1]

    # Frame 5 ends at 6 * 564 = 3384. The FIR reads 31 samples ahead.
    first_unread = 6 * 564 + 30
    assert d0 > 0
    assert torch.count_nonzero(g[:first_unread]) == first_unread
    assert torch.count_nonzero(g[first_unread:]) == 0

    # Zeroing the unread tail leaves the distance bitwise unchanged, whereas
    # zeroing the 564 read samples just before it changes the distance
    # (positive control). This shows the distance does not depend on the tail
    # over this range; the exact zero from autograd is the structural evidence.
    zeroed_tail = estimate.clone()
    zeroed_tail[first_unread:] = 0
    assert not torch.equal(zeroed_tail[first_unread:], estimate[first_unread:])
    zeroed_read = estimate.clone()
    zeroed_read[first_unread - 564 : first_unread] = 0
    d_zeroed_tail, d_zeroed_read = _score_batch(
        refs, torch.stack((zeroed_tail, zeroed_read))
    )
    assert d_zeroed_tail == d0
    assert d_zeroed_read != d0

    assert d_louder > 1.2 * d0
    # Doubling the tail moves the estimate maximum into frame 6 and extends the
    # route to frame 7, so the gradient reaches the tail through NSIM on the
    # new route and through the scaling factor.
    assert louder_path[-1][1] == 7
    assert torch.count_nonzero(g_louder[first_unread:]) > 0


def _pre_clamp(reference: torch.Tensor, estimate: torch.Tensor) -> tuple[float, torch.Tensor]:
    """Differentiate the similarity before the final clamp, using the public stages."""
    x = estimate.detach().clone().requires_grad_()
    trace = _diagnose(reference[None, None], x[None, None])
    stats = {}
    nsim(trace.scaled_reference, trace.scaled_estimate, trace.paths, trace.lengths, trace=stats)
    (g,) = torch.autograd.grad(1 - stats["pre_clamp"].sum(), x)
    return stats["pre_clamp"].item(), g.detach()


def _pre_clamp_batch(
    references: torch.Tensor, estimates: torch.Tensor
) -> tuple[list[float], torch.Tensor]:
    x = estimates.detach().clone().requires_grad_()
    trace = _diagnose(references[:, None], x[:, None])
    stats = {}
    nsim(trace.scaled_reference, trace.scaled_estimate, trace.paths, trace.lengths, trace=stats)
    (g,) = torch.autograd.grad((1 - stats["pre_clamp"]).sum(), x)
    return stats["pre_clamp"].detach().tolist(), g.detach()


_TENTH_DB_NAMES = ("noise", "tones", "chirp")


@pytest.fixture(scope="module")
def _tenth_db_cache() -> dict[str, tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]]:
    # Batch the three 0.1 dB clamp-boundary cases through distance_batch to keep CI time low.
    references = torch.stack((noise(), tones(), chirp()))
    estimates = references * 10 ** (-0.1 / 20)
    distances, grads = _gradient_batch(references, estimates)
    return {
        name: (references[i].detach(), estimates[i].detach(), distances[i], grads[i].detach())
        for i, name in enumerate(_TENTH_DB_NAMES)
    }


@pytest.fixture(scope="module")
def _tenth_db_pre_clamp_cache(_tenth_db_cache) -> dict[str, tuple[float, torch.Tensor]]:
    references = torch.stack([_tenth_db_cache[name][0] for name in _TENTH_DB_NAMES])
    estimates = torch.stack([_tenth_db_cache[name][1] for name in _TENTH_DB_NAMES])
    similarities, before_grads = _pre_clamp_batch(references, estimates)
    return {
        name: (similarities[i], before_grads[i].detach())
        for i, name in enumerate(_TENTH_DB_NAMES)
    }


@pytest.fixture
def tenth_db_case(_tenth_db_cache):
    def get(name: str):
        reference, estimate, d0, g = _tenth_db_cache[name]
        return reference.clone(), estimate.clone(), d0, g.clone()

    return get


@pytest.fixture
def tenth_db_pre_clamp(_tenth_db_pre_clamp_cache):
    def get(name: str):
        similarity, before = _tenth_db_pre_clamp_cache[name]
        return similarity, before.clone()

    return get


@pytest.mark.parametrize("name", _TENTH_DB_NAMES)
def test_a_tenth_of_a_decibel_rounds_the_similarity_to_one(
    name, tenth_db_case, tenth_db_pre_clamp
):
    # Clamp-boundary characterization, observed on macOS arm64 and Linux x86-64 CI.
    # A 0.1 dB attenuation scores exactly zero with an exactly zero gradient.
    # The dead zone has no single radius (rounding in individual binary32
    # cells governs whether pre_clamp hits 1.0 at a given attenuation; on
    # macOS arm64 four sines and chirp are live at 0.15 dB and dead again at
    # 0.2 dB, while noise stays dead through 0.25 dB), so this exact 1.0
    # witness depends on binary32 platform rounding. Before the clamp the
    # derivative toward the reference is nonzero, while the clamp's derivative
    # at its upper bound is zero.
    reference, estimate, d0, g = tenth_db_case(name)
    similarity, before = tenth_db_pre_clamp(name)
    assert d0 == 0 and similarity == 1.0
    assert before.double() @ (reference - estimate).double() < 0
    if _CLAMP_BOUNDARY_ZERO:
        assert torch.count_nonzero(g) == 0
    else:
        assert torch.equal(g, before)


@pytest.mark.xfail(
    condition=_CLAMP_BOUNDARY_ZERO,
    strict=True,
    raises=AssertionError,
    reason=CLAMP_ISSUE,
)
def test_a_tenth_of_a_decibel_has_a_descent_direction(tenth_db_case):
    # Subject to the same binary32 clamp-bound rounding as above; noise stays
    # dead through 0.25 dB on macOS arm64.
    reference, estimate, _, g = tenth_db_case("noise")
    assert g.double() @ (reference - estimate).double() < 0


@pytest.mark.parametrize("samples", [3, 31, 32, 33, 565])
def test_every_sample_of_a_short_generic_input_has_a_gradient(samples):
    # The last drive sample never reaches the third accumulator, but the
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
    # equal the loudness of silence and the pre-clamp derivative is zero,
    # separating "never read" from the clamp dead zone.
    for value in (-1.0, -0.25, 0.5, 1.0):
        reference = torch.tensor([value])
        estimate = torch.tensor([-value / 2])
        d0, g = gradient(reference, estimate)
        assert d0 == 0 and g.item() == 0
        with torch.no_grad():
            trace = _diagnose(reference[None, None], estimate[None, None])
        assert torch.equal(trace.reference, trace.estimate)
        similarity, before = _pre_clamp(reference, estimate)
        assert similarity == 1.0 and before.item() == 0
