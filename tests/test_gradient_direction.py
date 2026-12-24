"""Direction and liveness of the waveform gradient on short seeded clips.

The direction, route, tail and clamp cases are mono 4,096-sample clips at
48 kHz (eight frames); the short-input cases use 1 to 565 samples, and the
long-clip cases 16,384 samples (thirty frames). Every case
is inside the 16,384-sample autograd limit. We compare the gradient with the
distance itself, never with a second gradient implementation.
"""

import math

import pytest
import torch
from torch.autograd import forward_ad

from tools.probe_gradients import clamp_boundary_zero
from torchzimtohrli import _api, _filterbank, _perceptual
from torchzimtohrli._api import distance, distance_batch
from torchzimtohrli._api import _diagnose
from torchzimtohrli._nsim import nsim
from torchzimtohrli._perceptual import scale_fingerprint

N = 4096
ROUTE_ISSUE = "https://github.com/turian/torchzimtohrli/issues/216"
ROUTE_XFAIL_REASON = (
    f"{ROUTE_ISSUE}: cannot pass while the forward profile is pinned; "
    "an XPASS means the witness moved, not that the discontinuity was resolved"
)
CLAMP_ISSUE = "https://github.com/turian/torchzimtohrli/issues/212"
_CLAMP_BOUNDARY_ZERO = clamp_boundary_zero()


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


def test_estimate_frames_after_the_first_edge_stop_get_no_gradient(monkeypatch):
    # First-edge-stop characterization, https://github.com/turian/torchzimtohrli/issues/217
    # and https://github.com/turian/torchzimtohrli/issues/357.
    # The estimate leads by two frames, so the route reaches the last
    # reference frame first and never visits estimate frames 6 and 7.
    # Frame 5 ends at step 6 * 564 - 1 = 3383; its final energy uses drive[3382],
    # and the 32-tap FIR reads 31 samples ahead (up to sample 3413), so every
    # sample from first_unread = 6 * 564 + 30 = 3414 onward feeds only unvisited
    # frames 6 and 7.
    reference, estimate = _advanced_noise(1.0)
    first_unread = 6 * 564 + 30
    assert first_unread == 3414

    # Perturb strictly inside [first_unread:]—specifically [frame7_start:] = [3978:],
    # which feeds only unvisited frame 7—with a loud tone at 5,745.49 Hz (band 92,
    # the maximum-gain perceptual band). This moves the estimate's global peak
    # into frame 7 while leaving unscaled frames 0-6 bitwise unchanged.
    frame7_start = 7 * 564 + 30
    assert frame7_start == 3978 and frame7_start > first_unread
    scaled_tail = estimate.clone()
    t_tail = torch.arange(N - frame7_start, dtype=torch.float32) / 48_000.0
    scaled_tail[frame7_start:] = 0.95 * torch.sin(2.0 * math.pi * 5_745.49 * t_tail)
    assert torch.equal(scaled_tail[:first_unread], estimate[:first_unread])
    assert torch.equal(scaled_tail[:frame7_start], estimate[:frame7_start])

    refs = reference.expand(2, -1)
    pair = torch.stack((estimate, scaled_tail))
    with torch.no_grad():
        diag = _diagnose(refs[:, None], pair[:, None])
    fp = scale_fingerprint(diag.reference, diag.estimate)
    path = diag.paths[0, : int(diag.lengths[0])].tolist()
    scaled_path = diag.paths[1, : int(diag.lengths[1])].tolist()

    assert path[-1] == [7, 5]
    # Unscaled frames 0-6 are bitwise identical because only [frame7_start:] changed.
    assert torch.equal(diag.estimate[0, :7], diag.estimate[1, :7])

    (d0, d_scaled), grads = _gradient_batch(refs, pair)
    g, g_scaled = grads[0], grads[1]

    assert d0 > 0
    assert torch.count_nonzero(g[:first_unread]) == first_unread
    assert torch.count_nonzero(g[first_unread:]) == 0

    # Zeroing the unread tail leaves the distance bitwise unchanged, whereas
    # zeroing the 564 read samples just before it changes the distance
    # (positive control).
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

    # Pure scaling-mediated effect from strictly [frame7_start:] (subset of
    # [first_unread:]): the estimate maximum moves from visited frames (< 6 * 128)
    # into unvisited frame 7 (>= 7 * 128), while frame 7 remains unvisited by
    # the alignment route (scaled_path[-1][1] < 7). Even with the baseline
    # [7, 5] route held fixed, the rescaled spectrograms change the distance,
    # and detaching _perceptual._maxima restores exact zero gradient on
    # [frame7_start:]—proving the gradient there is 100% scaling-mediated.
    assert int(fp.indices[0, 1]) < 6 * 128
    assert int(fp.indices[1, 1]) >= 7 * 128
    assert scaled_path[-1][1] < 7
    assert d_scaled != d0
    with torch.no_grad():
        d_fixed_route = (
            1.0
            - nsim(
                diag.scaled_reference[1:2],
                diag.scaled_estimate[1:2],
                diag.paths[0:1],
                diag.lengths[0:1],
            )[0]
        ).item()
    assert d_fixed_route != d0
    assert torch.count_nonzero(g_scaled[frame7_start:]) > 0

    maxima = _perceptual._maxima

    def detached(a, b):
        values, indices = maxima(a, b)
        return values.detach(), indices

    monkeypatch.setattr(_perceptual, "_maxima", detached)
    _, g_scaled_no_max = _gradient_batch(reference[None], scaled_tail[None])
    assert torch.count_nonzero(g_scaled_no_max[0, frame7_start:]) == 0


def test_unread_tail_alignment_mediated_flip_without_scaling_change():
    # Companion to the scaling-mediated test above (https://github.com/turian/torchzimtohrli/issues/357):
    # isolate a purely alignment-mediated dependence strictly in [first_unread:]
    # without altering the global scaling peak or factors.
    t = torch.arange(N, dtype=torch.float32) / 48_000.0
    s200 = torch.sin(2.0 * math.pi * 200.0 * t)
    s300 = torch.sin(2.0 * math.pi * 300.0 * t)
    s600 = torch.sin(2.0 * math.pi * 600.0 * t)
    s900 = torch.sin(2.0 * math.pi * 900.0 * t)
    s1200 = torch.sin(2.0 * math.pi * 1_200.0 * t)
    s1500 = torch.sin(2.0 * math.pi * 1_500.0 * t)
    s2400 = torch.sin(2.0 * math.pi * 2_400.0 * t)
    s5745 = torch.sin(2.0 * math.pi * 5_745.49 * t)
    s8000 = torch.sin(2.0 * math.pi * 8_000.0 * t)

    # Lock the global scaling peak identically on both sides with a 0.85-amp
    # 5,745.49 Hz burst (band 92) at reference frame 2 / estimate frame 1.
    # Estimate leads reference by 1 frame across frames 1..5 so the greedy walk
    # follows the zero-delta shifted diagonal (2, 1) -> (3, 2) -> (4, 3) ->
    # (5, 4) -> (6, 5). At (6, 5), a mismatched 8,000 + 200 Hz tail in [3414:]
    # drives the walk down to [7, 5] (exact zero gradient on [3414:]), whereas
    # replacing strictly [3414:] with an energy-matched 2,400 Hz tone matches
    # reference[7] (which shares the same 1,500 Hz overlap) and flips the route
    # to [7, 6] with bitwise unchanged scale_fingerprint.
    reference = torch.zeros(N, dtype=torch.float32)
    reference[0 : 2 * 564] = 0.25 * s300[0 : 2 * 564]
    reference[2 * 564 : 3 * 564] = 0.85 * s5745[2 * 564 : 3 * 564]
    reference[3 * 564 : 4 * 564] = 0.25 * s600[3 * 564 : 4 * 564]
    reference[4 * 564 : 5 * 564] = 0.25 * s900[4 * 564 : 5 * 564]
    reference[5 * 564 : 6 * 564] = 0.25 * s1200[5 * 564 : 6 * 564]
    reference[6 * 564 : 7 * 564] = 0.25 * s1500[6 * 564 : 7 * 564]
    reference[7 * 564 :] = 0.35 * s2400[7 * 564 :]

    first_unread = 6 * 564 + 30
    assert first_unread == 3414

    estimate = torch.zeros(N, dtype=torch.float32)
    estimate[0:564] = reference[0:564]
    estimate[564 : 6 * 564] = reference[2 * 564 : 7 * 564]
    estimate[first_unread:] = (
        0.45 * s8000[first_unread:] + 0.30 * s200[first_unread:]
    )

    aligned_tail = estimate.clone()
    aligned_tail[first_unread:] = 0.18 * s2400[first_unread:]
    assert torch.equal(aligned_tail[:first_unread], estimate[:first_unread])

    refs = reference.expand(2, -1)
    pair = torch.stack((estimate, aligned_tail))
    with torch.no_grad():
        diag = _diagnose(refs[:, None], pair[:, None])
    fp = scale_fingerprint(diag.reference, diag.estimate)
    base_path = diag.paths[0, : int(diag.lengths[0])].tolist()
    aligned_path = diag.paths[1, : int(diag.lengths[1])].tolist()

    assert torch.equal(diag.estimate[0, :6], diag.estimate[1, :6])
    # Scaling maxima, winner indices, factors, and branch are bitwise identical:
    # zero scaling-mediated change.
    assert torch.equal(fp.maxima[0], fp.maxima[1])
    assert torch.equal(fp.indices[0], fp.indices[1])
    assert torch.all(fp.indices[:, 1] < 6 * 128)
    assert torch.equal(fp.factors[0], fp.factors[1])
    assert torch.equal(fp.branch[0], fp.branch[1])

    (d0, d_aligned), grads = _gradient_batch(refs, pair)
    g_base, g_aligned = grads[0], grads[1]

    assert d0 > 0
    assert base_path[-2] == [6, 5]
    assert base_path[-1] == [7, 5]
    assert torch.count_nonzero(g_base[:first_unread]) == first_unread
    assert torch.count_nonzero(g_base[first_unread:]) == 0

    # The route now visits estimate frame 6, activating the tail via NSIM.
    assert aligned_path[-1] == [7, 6]
    assert d_aligned != d0
    assert torch.count_nonzero(g_aligned[first_unread:]) > 0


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


_clamp_devices = pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
        ),
    ],
)


@_clamp_devices
def test_clamp_boundary_and_adjacent_ulps_reverse_and_forward_ad(device):
    # Characterize the final similarity clamp pre_clamp.clamp(0, 1) (_nsim.py:357)
    # at both lower (0.0) and upper (1.0) boundaries and their adjacent binary32
    # ULPs across reverse-mode AD and forward-mode AD (jvp, jacfwd, forward_ad).
    # CUDA runs when a GPU is available; CPU PR CI leaves CUDA UNMEASURED.
    dev = torch.device(device)
    zero = torch.tensor(0.0, dtype=torch.float32, device=dev)
    one = torch.tensor(1.0, dtype=torch.float32, device=dev)
    two = torch.tensor(2.0, dtype=torch.float32, device=dev)
    smallest_normal = torch.tensor(
        torch.finfo(torch.float32).smallest_normal, dtype=torch.float32, device=dev
    )
    boundary_expected = 0.0 if _CLAMP_BOUNDARY_ZERO else 1.0

    points = (
        ("below-0-ulp", torch.nextafter(zero, -one), 0.0),
        ("at-0", zero, boundary_expected),
        ("above-0-ulp", torch.nextafter(zero, one), 1.0),
        ("above-0-normal", smallest_normal, 1.0),
        ("below-1-ulp", torch.nextafter(one, zero), 1.0),
        ("at-1", one, boundary_expected),
        ("above-1-ulp", torch.nextafter(one, two), 0.0),
    )

    fn = lambda t: t.clamp(0, 1)
    for label, point, expected in points:
        x = point.clone().requires_grad_(True)
        (rev_grad,) = torch.autograd.grad(fn(x), x)
        _, jvp_out = torch.func.jvp(fn, (point,), (one,))
        jacfwd_out = torch.func.jacfwd(fn)(point)
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(point, one)
            fwd_tangent = forward_ad.unpack_dual(fn(dual)).tangent

        assert rev_grad.item() == expected, f"{device} {label} rev={rev_grad.item()}"
        assert jvp_out.item() == expected, f"{device} {label} jvp={jvp_out.item()}"
        assert jacfwd_out.item() == expected, f"{device} {label} jacfwd={jacfwd_out.item()}"
        assert fwd_tangent is not None and fwd_tangent.item() == expected, (
            f"{device} {label} forward_ad={fwd_tangent}"
        )


@_clamp_devices
def test_nsim_lower_clamp_and_interior_slope(device):
    # A padded lane with zero active steps reaches the final clamp with exact
    # +0.0. Its input gradient is masked on both versions of Torch. Inspect the
    # actual clamp edge instead, alongside a live one-step lane on the same path.
    a = torch.full((2, 1, 1), 16.0, dtype=torch.float32, device=device)
    b = torch.full_like(a, 1.0, requires_grad=True)
    paths = torch.zeros((2, 1, 2), dtype=torch.long, device=device)
    lengths = torch.tensor([0, 1], dtype=torch.long, device=device)
    trace = {}
    score = nsim(a, b, paths, lengths, trace=trace)
    raw = trace["pre_clamp"]
    assert raw[0].item() == 0.0 and not raw[0].signbit().item()
    assert 0 < raw[1].item() < 1
    assert torch.equal(score, raw)
    slope, input_grad = torch.autograd.grad(score.sum(), (raw, b))
    assert slope.tolist() == [0.0 if _CLAMP_BOUNDARY_ZERO else 1.0, 1.0]
    assert input_grad[0].item() == 0 and input_grad[1].item() > 0


@_clamp_devices
def test_nsim_upper_clamp_and_adjacent_ulp_reverse_and_forward_ad(device):
    # Exercise _nsim.nsim directly at pre_clamp == 1.0 and at the adjacent
    # binary32 ULP below 1.0 (1 - 2^-24) using jacrev, jacfwd, jvp, and forward_ad.
    dev = torch.device(device)
    a = torch.tensor([[[15.0, 14.0, 13.0, 12.0, 11.0]]], dtype=torch.float32, device=dev)
    paths = torch.zeros((1, 1, 2), dtype=torch.long, device=dev)
    lengths = torch.ones((1,), dtype=torch.long, device=dev)
    one_ulp_below = torch.nextafter(
        torch.tensor(1.0, dtype=torch.float32, device=dev),
        torch.tensor(0.0, dtype=torch.float32, device=dev),
    )

    def nsim_scalar(est: torch.Tensor) -> torch.Tensor:
        return nsim(a, est, paths, lengths)[0]

    def pre_clamp_scalar(est: torch.Tensor) -> torch.Tensor:
        stats: dict[str, torch.Tensor] = {}
        nsim(a, est, paths, lengths, trace=stats)
        return stats["pre_clamp"][0]

    # Boundary witness: b = 0.9995 * a rounds pre_clamp to exact 1.0 in float32
    # while pre_clamp still has a strictly nonzero derivative toward a.
    b_boundary = (a * 0.9995).contiguous()
    v_boundary = a - b_boundary
    pre_val = pre_clamp_scalar(b_boundary)
    assert pre_val.item() == 1.0
    pre_jacrev = torch.func.jacrev(pre_clamp_scalar)(b_boundary)
    assert float((pre_jacrev.double() * v_boundary.double()).sum()) > 0

    clamped_jacrev = torch.func.jacrev(nsim_scalar)(b_boundary)
    clamped_jacfwd = torch.func.jacfwd(nsim_scalar)(b_boundary)
    primal_jvp, tangent_jvp = torch.func.jvp(nsim_scalar, (b_boundary,), (v_boundary,))
    with forward_ad.dual_level():
        dual = forward_ad.make_dual(b_boundary, v_boundary)
        fwd_out = forward_ad.unpack_dual(nsim_scalar(dual))

    assert primal_jvp.item() == 1.0 and fwd_out.primal.item() == 1.0
    assert fwd_out.tangent is not None
    if _CLAMP_BOUNDARY_ZERO:
        assert torch.count_nonzero(clamped_jacrev) == 0
        assert torch.count_nonzero(clamped_jacfwd) == 0
        assert tangent_jvp.item() == 0.0
        assert fwd_out.tangent.item() == 0.0
    else:
        torch.testing.assert_close(clamped_jacrev, pre_jacrev, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(clamped_jacfwd, pre_jacrev, rtol=1e-6, atol=1e-7)
        expected_dir = float((pre_jacrev.double() * v_boundary.double()).sum())
        assert tangent_jvp.item() == pytest.approx(expected_dir, rel=1e-5, abs=1e-7)
        assert fwd_out.tangent.item() == pytest.approx(expected_dir, rel=1e-5, abs=1e-7)

    # Adjacent-ULP interior witness: b = 0.9990 * a lands at 1 - 2^-24 (strictly
    # inside (0, 1)), so reverse and forward AD both recover the live pre-clamp slope.
    b_interior = (a * 0.9990).contiguous()
    v_interior = a - b_interior
    assert torch.equal(pre_clamp_scalar(b_interior), one_ulp_below)
    pre_int_jac = torch.func.jacrev(pre_clamp_scalar)(b_interior)
    int_jacrev = torch.func.jacrev(nsim_scalar)(b_interior)
    int_jacfwd = torch.func.jacfwd(nsim_scalar)(b_interior)
    _, int_jvp = torch.func.jvp(nsim_scalar, (b_interior,), (v_interior,))
    expected_int_dir = float((pre_int_jac.double() * v_interior.double()).sum())
    assert expected_int_dir > 0
    torch.testing.assert_close(int_jacrev, pre_int_jac, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(int_jacfwd, pre_int_jac, rtol=1e-5, atol=1e-7)
    assert int_jvp.item() == pytest.approx(expected_int_dir, rel=1e-5, abs=1e-7)


def test_a_tenth_of_a_decibel_forward_mode_ad_matches_clamp_boundary(
    tenth_db_case, tenth_db_pre_clamp
):
    # Extend the full 4,096-sample upper-clamp witness to forward-mode AD
    # (torch.func.jvp and torch.autograd.forward_ad) along v = reference - estimate.
    reference, estimate, d0, g = tenth_db_case("noise")
    similarity, before = tenth_db_pre_clamp("noise")
    v = reference - estimate
    assert d0 == 0.0 and similarity == 1.0
    pre_dir = float(before.double() @ v.double())
    assert pre_dir < 0

    primal_jvp, tangent_jvp = torch.func.jvp(
        lambda x: distance(reference, x), (estimate,), (v,)
    )
    with forward_ad.dual_level():
        dual = forward_ad.make_dual(estimate, v)
        fwd_out = forward_ad.unpack_dual(distance(reference, dual))

    assert primal_jvp.item() == 0.0 and fwd_out.primal.item() == 0.0
    assert fwd_out.tangent is not None
    if _CLAMP_BOUNDARY_ZERO:
        assert float(g.double() @ v.double()) == 0.0
        assert tangent_jvp.item() == 0.0
        assert fwd_out.tangent.item() == 0.0
    else:
        assert tangent_jvp.item() == pytest.approx(pre_dir, rel=1e-4, abs=1e-7)
        assert fwd_out.tangent.item() == pytest.approx(pre_dir, rel=1e-4, abs=1e-7)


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


def _long_pair(family: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The longest clip that autograd accepts: thirty frames, the last partial."""
    samples = 16_384
    reference = (torch.rand(samples, generator=_rng(0)) * 2 - 1) * 0.4
    other = torch.rand(samples, generator=_rng(3)) * 2 - 1
    dropped = reference.clone()
    dropped[samples // 3 : samples // 2] = 0
    estimate = {
        "gain": reference * 0.5,
        "noise": reference + 0.05 * other,
        "lowpass": (reference + reference.roll(1) + reference.roll(2)) / 3,
        "clip": reference.clamp(-0.15, 0.15),
        "dropout": dropped,
    }[family]
    return reference, estimate


def _secant_and_slope(
    reference: torch.Tensor, estimate: torch.Tensor, g: torch.Tensor, direction: torch.Tensor
) -> tuple[float, float]:
    step = 3e-3
    direction = direction / direction.abs().max()
    points = torch.stack((estimate, estimate - step * direction, estimate + step * direction))
    references = reference.expand(3, -1)
    routes = _routes_batch(references, points)
    assert routes[0] == routes[1] == routes[2]
    _, low, high = _score_batch(references, points)
    return (high - low) / (2 * step), float(g @ direction)


@pytest.mark.parametrize("family", ["gain", "noise", "lowpass", "clip", "dropout"])
def test_gradient_matches_the_secant_over_thirty_frames(family):
    """On a route that stays fixed, along the gradient and toward the reference."""
    reference, estimate = _long_pair(family)
    _, g = gradient(reference, estimate)
    assert g.any()
    # A step along the gradient alone never probes samples where it is zero.
    for direction in (-g, reference - estimate):
        secant, slope = _secant_and_slope(reference, estimate, g, direction)
        # Curvature and binary32 spacing, on Linux CPU.
        assert secant == pytest.approx(slope, rel=0.15)


@pytest.mark.parametrize("family", ["gain", "noise"])
def test_a_gradient_erased_from_the_ninth_frame_is_detected(monkeypatch, family):
    reference, estimate = _long_pair(family)
    adjoint = _filterbank._adjoint
    start = 8 * _filterbank._BLOCK

    def erased(*args):
        result = adjoint(*args)
        result[:, start:] = 0
        return result

    monkeypatch.setattr(_filterbank, "_adjoint", erased)
    _, g = gradient(reference, estimate)
    # The resonator's lookahead carries a few live samples past the cut.
    assert g[: start - 64].any() and not g[start + 64 :].any()
    secant, slope = _secant_and_slope(reference, estimate, g, reference - estimate)
    assert secant != pytest.approx(slope, rel=0.5)
