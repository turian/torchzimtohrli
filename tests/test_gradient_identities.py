"""Derivative identities and float64 shadows that resolve below a float32 secant.

A centered float32 difference rarely resolves the slope of a short clip. We
compare autograd with itself across modes and with float64 shadows. The
shadows repeat the product's update order and import its coefficients and
constants, so they bound float32 precision and show that derivatives flow.
They do not check the recurrence, the coefficients or the similarity
themselves, and an error shared with the product would pass. Each bound lies
between the observed error and the error of its fault case; none is derived.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tools.probe_gradients import waveform_pair
from torchzimtohrli import _filterbank, _nsim, _perceptual, _resonator
from torchzimtohrli._api import distance
from torchzimtohrli._alignment import align


def _signs(n, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0)


def _reverse(reference, estimate):
    r, e = reference.clone().requires_grad_(), estimate.clone().requires_grad_()
    return torch.autograd.grad(distance(r, e), (r, e))


def _dot(gradients, tangents):
    return sum(float(g.double() @ t.double()) for g, t in zip(gradients, tangents))


@pytest.fixture(scope="module")
def forward_mode():
    a, x = waveform_pair(600)
    tangents = (_signs(600, 1), _signs(600, 2))
    _, jvp = torch.func.jvp(lambda r, e: distance(r, e), (a, x), tangents)
    return a, x, tangents, jvp


@pytest.mark.parametrize("fault", [False, True])
def test_forward_mode_matches_reverse_mode_on_both_inputs(forward_mode, fault):
    # Reverse-mode <grad, v> equals the forward-mode tangent.
    a, x, tangents, jvp = forward_mode
    r, e = a.clone().requires_grad_(), x.clone().requires_grad_()
    if fault:
        # Corrupt only the reverse-mode estimate gradient by 2^-8.
        e.register_hook(lambda g: g * (1 + 2**-8))
    vjp = _dot(torch.autograd.grad(distance(r, e), (r, e)), tangents)
    assert abs(vjp) > 1e-3
    agrees = abs(float(jvp) - vjp) <= 1e-4 * abs(vjp)
    assert agrees != fault, (float(jvp), vjp)


def _hvp_residual(a, x, v):
    estimate = x.clone().requires_grad_()
    (g,) = torch.autograd.grad(distance(a, estimate), estimate, create_graph=True)
    (hv,) = torch.autograd.grad(g @ v, estimate)
    h = 2**-10
    fd = (_reverse(a, x + h * v)[1] - _reverse(a, x - h * v)[1]) / (2 * h)
    assert torch.isfinite(hv).all() and fd.norm() > 0
    return float((fd - hv).norm() / fd.norm())


def _first_order_sqrt(values):
    # Same value and first derivative, but no curvature from the square root.
    zero = values == 0
    root = values.detach().masked_fill(zero, 1).sqrt()
    return (root + (values - values.detach()) / (2 * root)).masked_fill(zero, 0)


def test_double_backward_matches_a_difference_of_gradients(monkeypatch):
    # The Hessian-vector product agrees with a centered difference of
    # first derivatives (observed residual 0.003 on macOS arm64).
    a, x = waveform_pair(96)
    v = _signs(96, 1)
    assert _hvp_residual(a, x, v) < 0.02
    monkeypatch.setattr(_nsim, "_sqrt", _first_order_sqrt)
    assert _hvp_residual(a, x, v) > 0.5


class _SkewedRoot(torch.autograd.Function):
    """A square root whose forward-mode derivative alone is 1% too large."""

    generate_vmap_rule = True

    @staticmethod
    def forward(values):
        return values.sqrt()

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(output)
        ctx.save_for_forward(output)

    @staticmethod
    def backward(ctx, grad):
        (root,) = ctx.saved_tensors
        return grad / (2 * root)

    @staticmethod
    def jvp(ctx, tangent):
        (root,) = ctx.saved_tensors
        return tangent / (2 * root) * 1.01


def _skewed_sqrt(values):
    zero = values == 0
    return _SkewedRoot.apply(values.masked_fill(zero, 1)).masked_fill(zero, 0)


@pytest.mark.parametrize("case", ["pair", "silent-estimate", "fault"])
def test_hessian_is_symmetric_and_forward_over_reverse_agrees(monkeypatch, case):
    # Hessian symmetry and forward-over-reverse agreement. Observed 1e-6 of the largest entry on macOS arm64; the
    # fault leaves reverse mode intact and moves forward-over-reverse by 2e-2.
    a, x = waveform_pair(48)
    if case == "silent-estimate":
        x = torch.zeros_like(x)
    if case == "fault":
        monkeypatch.setattr(_nsim, "_sqrt", _skewed_sqrt)
    f = lambda e: distance(a, e)  # noqa: E731
    reverse = torch.func.jacrev(torch.func.jacrev(f))(x)
    mixed = torch.func.jacfwd(torch.func.jacrev(f))(x)
    scale = reverse.abs().amax()
    assert torch.isfinite(reverse).all() and torch.isfinite(mixed).all() and scale > 0
    assert (reverse - reverse.T).abs().amax() <= 1e-4 * scale
    assert ((reverse - mixed).abs().amax() <= 1e-4 * scale) != (case == "fault")
    # The off-diagonal coupling is large enough for the symmetry check to bind.
    assert (reverse - reverse.tril()).abs().amax() > 1e-2 * scale


def _push(f, v):
    return lambda x: torch.func.jvp(f, (x,), (v,))[1]


def _relative_error(got, want):
    return float((got - want).norm() / want.norm())


def _leave_forward_mode_off(monkeypatch):
    # PyTorch turns forward mode off inside a jvp. If a case with this fault fails, it no longer does,
    # and _TrailingSum.jvp no longer needs to turn it on.
    off = SimpleNamespace(_set_fwd_grad_enabled=lambda _: nullcontext())
    monkeypatch.setattr(_nsim, "forward_ad", off)


@pytest.mark.parametrize("fault", [False, True])
@pytest.mark.parametrize("case", ["trailing-sum", "score", "rms-score"])
def test_nested_forward_mode_agrees_with_reverse_mode(monkeypatch, case, fault):
    # torch.func.jvp of jvp, and so jacfwd of jacfwd. On similar inputs we observed errors of at most
    # 1e-6 for the float32 scores, against 0.2 to 1.4 with the fault.
    if fault:
        _leave_forward_mode_off(monkeypatch)
    a, x = waveform_pair(32)
    if case == "trailing-sum":
        x = x[:8].double() + 1
        f = lambda e: _nsim._trailing_sum((e * e)[None], 3, 1).pow(3).sum()  # noqa: E731
    elif case == "score":
        f = lambda e: distance(a, e)  # noqa: E731
    else:
        stereo = torch.stack([a, a.flip(0)])
        f = lambda e: distance(stereo, torch.stack([e, e.flip(0) / 2]), reduction="rms")  # noqa: E731
    reverse = torch.func.jacrev(torch.func.jacrev(f))(x)
    nested = torch.func.jacfwd(torch.func.jacfwd(f))(x)
    assert reverse.norm() > 0
    assert (_relative_error(nested, reverse) < 1e-4) != fault
    if case == "trailing-sum" and not fault:
        # Each order agrees with a centered difference of the one before it.
        v, h = _signs(8, 1).double(), 1e-5
        for _ in range(3):
            derivative = _push(f, v)
            difference = (f(x + h * v) - f(x - h * v)) / (2 * h)
            assert _relative_error(derivative(x), difference) < 1e-6
            f = derivative


@pytest.mark.parametrize("fault", [False, True])
def test_nested_forward_mode_matches_a_difference_of_gradients(monkeypatch, fault):
    # Float32 differences resolve the score's second derivative to about 0.003.
    if fault:
        _leave_forward_mode_off(monkeypatch)
    a, x = waveform_pair(96)
    v, h = _signs(96, 1), 2**-10
    difference = (_reverse(a, x + h * v)[1] - _reverse(a, x - h * v)[1]) / (2 * h)
    nested = torch.func.jacfwd(_push(lambda e: distance(a, e), v))(x)
    assert (_relative_error(nested, difference) < 0.02) != fault


# Float64 shadow replay in the product's update order, with its coefficients.
def _shadow_drive(w):
    window = torch.cat([w, w.new_zeros(31)]).unfold(0, 32, 1)
    excitation = window @ w.new_tensor(_resonator._RESONATOR)
    linear = window @ w.new_tensor(_resonator._LINEAR)
    x = y = w.new_zeros(())
    out = []
    for u in excitation:
        x = _resonator._MUL0 * x + _resonator._MUL1 * y + u
        y = y + x
        out.append(x)
    return torch.stack(out) + linear


def _shadow_energy(drive, coefficients):
    decay, gain, cos, nsin, weight, comp = (c.double() for c in coefficients)
    re, im = gain, torch.zeros_like(gain)
    zero = torch.zeros_like(gain)
    f1r = f1i = f2r = f2i = f3r = f3i = current = pending = zero
    frames, offset = [], 0
    for s in drive:
        dr, di = f1r * decay, f1i * decay
        f2r, f2i = dr + f2r * decay, di + f2i * decay
        f3r, f3i = f2r + f3r * decay, f2i + f3i * decay
        f1r, f1i = dr + re * s, di + im * s
        re, im = cos * re - nsin * im, cos * im + nsin * re
        energy = f3r * f3r + f3i * f3i
        current, pending = current + weight[offset] * energy, pending + comp[offset] * energy
        offset += 1
        if offset == 564:
            frames.append(current)
            current, pending, offset = pending, zero, 0
            norm = (re * re + im * im).sqrt()
            re, im = re * gain / norm, im * gain / norm
    if offset:
        frames.append(current + pending)
    return torch.stack(frames)


def test_front_end_gradient_tracks_a_float64_shadow(monkeypatch):
    # 1,700 samples cross two frame boundaries. Observed relative error
    # 5e-7 on macOS arm64. Decay one float32 step lower gives 3.6e-6.
    gen = torch.Generator().manual_seed(0)
    x = (torch.rand(1700, generator=gen) * 2 - 1) * 0.5
    weights = torch.rand(4, 128, generator=gen, dtype=torch.float64)
    coefficients = _filterbank._coefficients(torch.device("cpu"))
    x64 = x.double().requires_grad_()
    energy64 = _shadow_energy(_shadow_drive(x64), coefficients)
    (expected,) = torch.autograd.grad((energy64 * weights).sum(), x64)

    def error():
        x32 = x.clone().requires_grad_()
        energy = _filterbank.frame_energy(_resonator.drive(x32[None]))[0]
        (actual,) = torch.autograd.grad((energy * weights.float()).sum(), x32)
        return float((actual.double() - expected).norm() / expected.norm())

    assert error() < 2e-6

    def lower_decay(device):
        c = coefficients
        return c._replace(decay=torch.nextafter(c.decay, torch.zeros_like(c.decay)))

    monkeypatch.setattr(_filterbank, "_coefficients", lower_decay)
    assert error() > 2e-6


def _shadow_similarity_distance(energy, samples, paths, lengths):
    # Fixed route, float64 loudness, pair scaling and NSIM following
    # docs/nsim.md, with the product's constants and window order.
    allocated = _perceptual.spectrogram_steps(samples)
    noise, gain = (energy.new_tensor(v) for v in (_perceptual._NOISE, _perceptual._GAIN))
    bins = (energy[:, :allocated] + noise).log() * gain
    bins = torch.nn.functional.pad(bins, (0, 0, 0, allocated - bins.shape[1]))
    out = []
    for lane, (a, b) in enumerate(zip(*bins.chunk(2))):
        ma, mb = a.abs().max(), b.abs().max()
        if ma > 0 and mb > 0:
            mid = 0.5 * (_perceptual._DOWN + _perceptual._UP)
            pa = _perceptual._DOWN if ma > mb else (_perceptual._UP if ma < mb else mid)
            pb = _perceptual._DOWN if mb > ma else (_perceptual._UP if mb < ma else mid)
            a = a * (mb / ma) ** pa
            b = b * (ma / mb) ** pb
        steps = int(lengths[lane])
        path = paths[lane, :steps]
        x, y = a[path[:, 0]], b[path[:, 1]]
        h, w = min(8, steps), 5

        def mean(v):
            rows = v.cumsum(0)
            rows = rows - torch.nn.functional.pad(rows, (0, 0, h, 0))[:steps]
            cells = rows.cumsum(1)
            return (cells - torch.nn.functional.pad(cells, (w, 0))[:, :128]) / (h * w)

        mx, my = mean(x), mean(y)
        dx, dy = x - mx, y - my
        vx, vy, cov = mean(dx * dx), mean(dy * dy), mean(dx * dy)
        c1, c3 = 26.426389124321354, 1.9522719384622791
        intensity = ((2 * (mx * my).sqrt() + c1) / (mx.abs() + my.abs() + c1)) ** 1.0500187278772866
        structure = ((cov + c3) / (vx.sqrt() * vy.sqrt() + c3)).clamp_min(_nsim.STRUCTURE_FLOOR)
        out.append(1 - (intensity * structure**0.25808223975919764).mean().clamp(0, 1))
    return torch.stack(out)


@pytest.mark.parametrize("fault", ["none", "sqrt", "scaling"])
def test_back_end_gradient_tracks_a_float64_shadow(monkeypatch, fault):
    # Float64 shadow check on the loudness, scaling and similarity stages with the route fixed.
    # Observed on macOS arm64: relative error 3e-6 over each lane, 6e-5 at
    # the four peak cells. Both faults keep every score.
    gen = torch.Generator().manual_seed(5)
    n = 2400
    ref = torch.rand(2, n, generator=gen) * 1.6 - 0.8
    est = torch.stack([ref[0] * 0.5 + 0.05 * (torch.rand(n, generator=gen) - 0.5), ref[1].roll(700)])
    with torch.no_grad():
        energy = _filterbank.frame_energy(_resonator.drive(torch.cat([ref, est])))
        bins = _perceptual.perceptual(energy, n)
    assert bins.shape[1] <= energy.shape[1]
    if fault == "sqrt":
        # A masked square root that also drops its derivative.
        root = _nsim._sqrt
        monkeypatch.setattr(_nsim, "_sqrt", lambda values: root(values).detach())
    elif fault == "scaling":
        factors = _perceptual._factors
        monkeypatch.setattr(_perceptual, "_factors", lambda maxima: factors(maxima).detach())
    e32 = energy.clone().requires_grad_()
    a, b = _perceptual.scale_pair(*_perceptual.perceptual(e32, n).chunk(2))
    with torch.no_grad():
        paths, lengths = align(a, b)
    actual = 1 - _nsim.nsim(a, b, paths, lengths)
    e64 = energy.double().requires_grad_()
    expected = _shadow_similarity_distance(e64, n, paths, lengths)
    # One minus a float32 similarity resolves distances only to about 6e-8.
    torch.testing.assert_close(actual.double(), expected, rtol=1e-4, atol=2**-23)
    errors = []
    for lane in range(2):
        (g32,) = torch.autograd.grad(actual[lane], e32, retain_graph=True)
        (g64,) = torch.autograd.grad(expected[lane], e64, retain_graph=True)
        errors.append(float((g32.double() - g64).norm() / g64.norm()))
    # The pair-scaling derivative reaches the waveform only through each
    # side's peak cell and is far below the lane-norm resolution. We compare
    # the gradient at the four peak cells, where it dominates.
    (g32,) = torch.autograd.grad(actual.sum(), e32)
    (g64,) = torch.autograd.grad(expected.sum(), e64)
    peaks = bins.flatten(1).abs().argmax(dim=1, keepdim=True)
    at32, at64 = (g[:, : bins.shape[1]].flatten(1).gather(1, peaks).double() for g in (g32, g64))
    peak = float(((at32 - at64).abs() / at64.abs()).amax())
    lanes_agree, peaks_agree = max(errors) < 1e-4, peak < 1e-3
    if fault == "none":
        assert lanes_agree and peaks_agree, (errors, peak)
    elif fault == "sqrt":
        assert not lanes_agree, errors
    else:
        # The lane norms cannot see this fault. The peak cells move by 100%.
        assert lanes_agree and not peaks_agree, (errors, peak)
