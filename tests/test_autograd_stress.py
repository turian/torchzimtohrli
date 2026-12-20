"""Adversarial autograd and boundary stress checks for _perceptual and _nsim."""

import math
from itertools import accumulate

import pytest
import torch
from torch.autograd import forward_ad
from torch.utils._python_dispatch import TorchDispatchMode

from torchzimtohrli._api import distance
from torchzimtohrli._api import _diagnose
from torchzimtohrli._nsim import _sqrt, _trailing_sum, nsim, reduce_channels
from torchzimtohrli._perceptual import (
    _DOWN,
    _UP,
    perceptual,
    scale_fingerprint,
    scale_pair,
    spectrogram_steps,
)


def _reference_trailing_sum(values: torch.Tensor, width: int, dim: int) -> torch.Tensor:
    """Exact left-to-right prefix-sum reference for forward parity checks."""
    prefix = torch.stack(tuple(accumulate(values.unbind(dim))), dim=dim)
    if width >= values.size(dim):
        return prefix
    head = prefix.narrow(dim, 0, width)
    tail = prefix.narrow(dim, width, values.size(dim) - width)
    past = prefix.narrow(dim, 0, values.size(dim) - width)
    return torch.cat((head, tail - past), dim=dim)


def test_scale_pair_peak_tie_matches_clarke_subdifferential():
    a = torch.tensor([[[1.0, *([0.8] * 7)]]], dtype=torch.float32)
    b = torch.tensor([[[1.0, *([0.8] * 7)]]], dtype=torch.float32, requires_grad=True)
    sa, sb = scale_pair(a, b)
    assert torch.equal(sa, a)
    assert torch.equal(sb, b)

    # b[0, 0, 0] affects sb[0, 0, 1:] only through the scale factor.
    sb[0, 0, 1:].sum().backward()
    assert b.grad is not None
    grad_peak = b.grad[0, 0, 0].item()
    low, high = -5.6 * _UP, -5.6 * _DOWN
    assert -3.6 < low <= grad_peak <= high < -3.2

    # For (sa - sb), left and right derivatives agree at 5.6 * (_UP + _DOWN).
    b2 = torch.tensor([[[1.0, *([0.8] * 7)]]], dtype=torch.float32, requires_grad=True)
    sa2, sb2 = scale_pair(a, b2)
    (sa2[0, 0, 1:] - sb2[0, 0, 1:]).sum().backward()
    expected = 5.6 * (_UP + _DOWN)
    assert b2.grad is not None
    assert b2.grad[0, 0, 0].item() == pytest.approx(expected, rel=1e-5)

    # Zero-peak lanes stay inactive without contaminating backward.
    z_a = torch.tensor([[[0.0, 0.0]], [[2.0, 1.0]]], requires_grad=True)
    z_b = torch.tensor([[[3.0, 1.0]], [[0.0, 0.0]]], requires_grad=True)
    sza, szb = scale_pair(z_a, z_b)
    (sza.sum() + szb.sum()).backward()
    assert torch.equal(z_a.grad, torch.ones_like(z_a))
    assert torch.equal(z_b.grad, torch.ones_like(z_b))


def test_public_distance_peak_tie_matches_one_sided_finite_differences():
    t = torch.arange(2256, dtype=torch.float32)
    ref = torch.zeros(2256, dtype=torch.float32)
    ref[:450] = 0.6 * torch.sin(2 * math.pi * 2000.0 * t[:450] / 48_000.0)
    est = ref.clone()
    ref[1128:] = 0.08 * torch.sin(2 * math.pi * 1000.0 * t[1128:] / 48_000.0)

    trace = _diagnose(ref[None, None], est[None, None])
    fp = scale_fingerprint(trace.reference, trace.estimate)
    assert fp.branch.tolist() == [0]
    assert fp.maxima[0, 0] == fp.maxima[0, 1] > 0
    assert torch.equal(trace.scaled_reference, trace.reference)
    assert torch.equal(trace.scaled_estimate, trace.estimate)

    est_g = est.clone().requires_grad_(True)
    d0 = distance(ref, est_g)
    assert torch.equal(d0.detach(), trace.distances[0, 0])
    d0.backward()

    # Negating the opening burst flips both one-sided slopes negative.
    v = torch.zeros_like(est)
    v[:450] = -est[:450]
    assert est_g.grad is not None
    ag_dir = float((est_g.grad * v).sum())

    h = 2**-4
    dp = float(distance(ref, est + h * v))
    dm = float(distance(ref, est - h * v))
    fd_left = (float(d0.detach()) - dm) / h
    fd_right = (dp - float(d0.detach())) / h

    assert fd_left < 0 and fd_right < 0
    assert ag_dir < 0
    low, high = min(fd_left, fd_right), max(fd_left, fd_right)
    margin = 0.05 * max(abs(fd_left), abs(fd_right))
    assert low - margin <= ag_dir <= high + margin


def test_trailing_sum_backward_is_strictly_local_under_large_upstream():
    x = torch.ones(1, 20, 1, dtype=torch.float32, requires_grad=True)
    y = _trailing_sum(x, 8, 1)
    g_out = torch.zeros_like(y)
    g_out[:, 10, :] = 1.0
    g_out[:, 15, :] = 1e8
    y.backward(g_out)

    assert x.grad is not None
    assert x.grad[0, 5, 0].item() == 1.0
    assert x.grad[0, :3, 0].tolist() == [0.0, 0.0, 0.0]
    assert x.grad[0, 3:8, 0].tolist() == [1.0] * 5


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_trailing_sum_backward_does_not_poison_earlier_frames(bad):
    x = torch.ones(1, 20, 1, dtype=torch.float32, requires_grad=True)
    y = _trailing_sum(x, 8, 1)
    g_out = torch.zeros_like(y)
    g_out[:, 0, :] = 1.0
    g_out[:, 15, :] = bad
    y.backward(g_out)

    assert x.grad is not None
    assert x.grad[0, :8, 0].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_trailing_sum_forward_parity_double_backward_and_forward_ad():
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(2, 17, 9, generator=gen, dtype=torch.float32)
    for dim in (1, 2, -1):
        for width in (1, 3, 8, 17, 25):
            actual = _trailing_sum(x, width, dim)
            expected = _reference_trailing_sum(x, width, dim)
            assert torch.equal(actual, expected)

    # Double-backward (create_graph=True) matches float64 Hessian-vector product.
    x32 = x.clone().requires_grad_(True)
    y32 = _trailing_sum(x32, 5, 1)
    (g32,) = torch.autograd.grad((y32 * y32).sum(), x32, create_graph=True)
    v = torch.randn_like(x32)
    (hvp32,) = torch.autograd.grad((g32 * v).sum(), x32)

    x64 = x.double().requires_grad_(True)
    y64 = _reference_trailing_sum(x64, 5, 1)
    (g64,) = torch.autograd.grad((y64 * y64).sum(), x64, create_graph=True)
    (hvp64,) = torch.autograd.grad((g64 * v.double()).sum(), x64)
    torch.testing.assert_close(hvp32, hvp64.float(), rtol=1e-5, atol=1e-5)

    # Forward-mode AD (JVP) is strictly local and exact.
    tangent = torch.zeros(1, 20, 1, dtype=torch.float32)
    tangent[:, 10, :] = 1.0
    tangent[:, 0, :] = 1e8
    with forward_ad.dual_level():
        dual = forward_ad.make_dual(torch.ones_like(tangent), tangent)
        out = _trailing_sum(dual, 8, 1)
        primal, jvp = forward_ad.unpack_dual(out)
    assert torch.equal(primal, _reference_trailing_sum(torch.ones_like(tangent), 8, 1))
    assert jvp is not None
    assert jvp[0, 12, 0].item() == 1.0

    # vmap and jacfwd over _trailing_sum match unbatched forward and reverse.
    batched = torch.randn(3, 2, 10, 5, generator=gen, dtype=torch.float32)
    vm = torch.func.vmap(lambda z: _trailing_sum(z, 4, 1))(batched)
    ref_vm = torch.stack([_trailing_sum(batched[i], 4, 1) for i in range(3)])
    assert torch.equal(vm, ref_vm)
    vg = torch.func.vmap(
        torch.func.grad(lambda z: _trailing_sum(z, 4, 1).square().sum())
    )(batched)
    ref_vg = torch.stack(
        [
            torch.func.grad(lambda z: _trailing_sum(z, 4, 1).square().sum())(batched[i])
            for i in range(3)
        ]
    )
    assert torch.equal(vg, ref_vg)
    jf = torch.func.jacfwd(lambda z: _trailing_sum(z, 4, 1).sum(dim=2))(batched[0])
    jr = torch.func.jacrev(lambda z: _trailing_sum(z, 4, 1).sum(dim=2))(batched[0])
    torch.testing.assert_close(jf, jr, rtol=1e-6, atol=1e-6)


def test_nsim_end_to_end_quiet_prefix_loud_suffix_matches_float64():
    gen = torch.Generator().manual_seed(0)
    a_spec = torch.empty(1, 30, 8, dtype=torch.float32).uniform_(1.0, 2.0, generator=gen) * 1e-6
    b_spec = torch.empty(1, 30, 8, dtype=torch.float32).uniform_(1.0, 2.0, generator=gen) * 1e-6
    a_spec[:, 20:, :] = (
        torch.empty(1, 10, 8, dtype=torch.float32).uniform_(1.0, 2.0, generator=gen) * 1e-12
    )
    b_spec[:, 20:, :] = torch.empty(1, 10, 8, dtype=torch.float32).uniform_(
        20.0, 30.0, generator=gen
    )
    paths = torch.arange(30).repeat(1, 2, 1).transpose(1, 2)
    lengths = torch.tensor([30])

    a32 = a_spec.clone().requires_grad_(True)
    nsim(a32, b_spec, paths, lengths).sum().backward()

    a64 = a_spec.double().requires_grad_(True)
    nsim(a64, b_spec.double(), paths, lengths).sum().backward()

    assert a32.grad is not None and a64.grad is not None
    g32 = a32.grad[0, :5, 2]
    g64 = a64.grad[0, :5, 2].float()
    assert torch.equal(g32.sign(), g64.sign())
    torch.testing.assert_close(g32, g64, rtol=1e-4, atol=1e-8)


def test_nsim_sqrt_masks_negative_inputs_without_nan():
    values = torch.tensor([-4.0, -1e-6, 0.0, 4.0], dtype=torch.float32, requires_grad=True)
    out = _sqrt(values)
    assert out.tolist() == [0.0, 0.0, 0.0, 2.0]
    out.sum().backward()
    assert values.grad is not None
    assert values.grad.tolist() == [0.0, 0.0, 0.0, 0.25]
    assert torch.isnan(_sqrt(torch.tensor([float("nan")]))).all()

    a = torch.full((1, 4, 3), 2.0, dtype=torch.float32, requires_grad=True)
    b = torch.full((1, 4, 3), -2.0, dtype=torch.float32, requires_grad=True)
    paths = torch.arange(4).repeat(1, 2, 1).transpose(1, 2)
    sim = nsim(a, b, paths, torch.tensor([4]))
    assert torch.isfinite(sim).all()
    sim.sum().backward()
    assert a.grad is not None and torch.isfinite(a.grad).all()
    assert b.grad is not None and torch.isfinite(b.grad).all()


@pytest.mark.parametrize(
    ("steps", "bins", "step_window", "channel_window"),
    [(0, 5, 8, 5), (4, 0, 8, 5), (4, 5, 0, 5), (4, 5, 8, 0)],
)
@pytest.mark.parametrize("grad_flags", [(True, False), (False, True), (True, True)])
def test_nsim_empty_axis_preserves_requires_grad(
    steps, bins, step_window, channel_window, grad_flags
):
    req_a, req_b = grad_flags
    frames = max(steps, 1)
    a = torch.ones(2, frames, bins, dtype=torch.float32, requires_grad=req_a)
    b = torch.ones(2, frames, bins, dtype=torch.float32, requires_grad=req_b)
    paths = torch.zeros(2, steps, 2, dtype=torch.long)
    lengths = torch.full((2,), steps, dtype=torch.long)

    out = nsim(a, b, paths, lengths, step_window=step_window, channel_window=channel_window)
    assert out.shape == (2,)
    assert out.requires_grad is True
    assert torch.equal(out.detach(), torch.zeros(2))
    out.sum().backward()
    if req_a:
        assert a.grad is not None and torch.equal(a.grad, torch.zeros_like(a))
    if req_b:
        assert b.grad is not None and torch.equal(b.grad, torch.zeros_like(b))


def test_nsim_input_validation():
    a = torch.ones(1, 3, 4, dtype=torch.float32)
    b = torch.ones(1, 3, 4, dtype=torch.float32)
    paths = torch.arange(3).repeat(1, 2, 1).transpose(1, 2)

    with pytest.raises(ValueError, match="step_window|channel_window"):
        nsim(a, b, paths, torch.tensor([3]), step_window=-1)
    with pytest.raises(ValueError, match="step_window|channel_window"):
        nsim(a, b, paths, torch.tensor([3]), channel_window=-1)
    with pytest.raises(ValueError, match="lengths"):
        nsim(a, b, paths, torch.tensor([-1]))
    with pytest.raises(ValueError, match="lengths"):
        nsim(a, b, paths, torch.tensor([10]))
    with pytest.raises(ValueError, match="lengths"):
        nsim(a, b, paths[:, :0], torch.tensor([1]))


def test_nsim_float64_count_avoids_float16_rounding():
    # 1 * 2051 = 2051 rounds up to 2052 in float16, so dividing in float16
    # yields 2051 / 2052 -> 0.99951171875 instead of 1.0. Keeping count in
    # products.dtype (float64) preserves exact 1.0.
    paths = torch.zeros(1, 1, 2, dtype=torch.long)
    ones = torch.ones(1, 1, 2051, dtype=torch.float16)
    trace: dict[str, torch.Tensor] = {}
    out = nsim(ones, ones, paths, torch.tensor([1]), trace=trace)
    assert trace["pre_clamp"].item() == 1.0
    assert out.item() == 1.0


def _assert_positive_rms_close(
    actual: torch.Tensor, expected: torch.Tensor, *, rtol: float = 1e-6
) -> None:
    """Assert finite, strictly positive RMS values within a pure relative tolerance."""
    if not torch.isfinite(actual).all() or not (actual > 0.0).all():
        raise AssertionError(f"expected finite strictly positive RMS, got {actual!r}")
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=0.0)


def test_reduce_channels_rms_underflow_overflow_and_normal_bit_exactness():
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    under = torch.tensor([[1e-23, 0.0]], dtype=torch.float32, requires_grad=True)
    rms_under = reduce_channels(under, "rms")
    assert rms_under.item() > 0.0
    assert rms_under.item() == pytest.approx(1e-23 * inv_sqrt2, rel=1e-6, abs=0.0)
    rms_under.sum().backward()
    assert under.grad is not None
    torch.testing.assert_close(under.grad, torch.tensor([[inv_sqrt2, 0.0]]))

    over = torch.tensor([[1e20, 0.0]], dtype=torch.float32, requires_grad=True)
    rms_over = reduce_channels(over, "rms")
    assert rms_over.item() > 0.0
    assert rms_over.item() == pytest.approx(1e20 * inv_sqrt2, rel=1e-6, abs=0.0)
    rms_over.sum().backward()
    assert over.grad is not None
    torch.testing.assert_close(over.grad, torch.tensor([[inv_sqrt2, 0.0]]))

    # Extreme near-max multi-channel row must not overflow in backward.
    near_max = torch.zeros(1, 100, dtype=torch.float32)
    near_max[0, 0] = 3e38
    near_max.requires_grad_(True)
    rms_near_max = reduce_channels(near_max, "rms")
    assert rms_near_max.item() > 0.0
    assert rms_near_max.item() == pytest.approx(3e37, rel=1e-6, abs=0.0)
    rms_near_max.sum().backward()
    assert near_max.grad is not None
    assert torch.isfinite(near_max.grad).all()
    assert near_max.grad[0, 0].item() == pytest.approx(0.1, rel=1e-5, abs=0.0)

    # Normal [0, 1] rows remain bit-identical to unscaled square-mean-sqrt.
    normal = torch.tensor([[0.3, 0.4], [0.0012841821, 0.0017243028]], dtype=torch.float32)
    expected_normal = normal.square().mean(dim=1).sqrt()
    assert torch.equal(reduce_channels(normal, "rms"), expected_normal)

    # Mixed batch preserves normal row bit-exactness alongside extreme and zero rows.
    mixed = torch.tensor(
        [[0.3, 0.4], [0.0, 0.0], [-1e-23, 0.0], [1e20, 0.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    rms_mixed = reduce_channels(mixed, "rms")
    assert torch.equal(rms_mixed[0].detach(), expected_normal[0])
    assert rms_mixed[1].item() == 0.0
    assert rms_mixed[2].item() > 0.0
    assert rms_mixed[2].item() == pytest.approx(1e-23 * inv_sqrt2, rel=1e-6, abs=0.0)
    assert rms_mixed[3].item() > 0.0
    assert rms_mixed[3].item() == pytest.approx(1e20 * inv_sqrt2, rel=1e-6, abs=0.0)
    rms_mixed.sum().backward()
    assert mixed.grad is not None
    assert torch.isfinite(mixed.grad).all()
    torch.testing.assert_close(mixed.grad[1], torch.zeros(2))
    torch.testing.assert_close(mixed.grad[2], torch.tensor([-inv_sqrt2, 0.0]))
    torch.testing.assert_close(mixed.grad[3], torch.tensor([inv_sqrt2, 0.0]))

    # Non-finite input preserves inf instead of producing inf / inf = nan.
    inf_row = torch.tensor([[float("inf"), 1.0]], dtype=torch.float32)
    assert torch.isinf(reduce_channels(inf_row, "rms")).all()

    # Forward-mode AD on extreme magnitudes matches 1 / sqrt(2) without overflow.
    with forward_ad.dual_level():
        dual = forward_ad.make_dual(
            torch.tensor([[1e-23, 0.0], [1e20, 0.0]], dtype=torch.float32),
            torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32),
        )
        primal, jvp = forward_ad.unpack_dual(reduce_channels(dual, "rms"))
    expected_primal = torch.tensor([1e-23 * inv_sqrt2, 1e20 * inv_sqrt2], dtype=torch.float32)
    _assert_positive_rms_close(primal, expected_primal, rtol=1e-6)
    assert jvp is not None
    torch.testing.assert_close(jvp, torch.tensor([inv_sqrt2, inv_sqrt2]))

    # Planted zero-return negative controls: naive float32 squaring underflows 1e-23 to 0.0,
    # and both pure-relative checks must reject 0.0 loudly.
    naive_under = under.detach().square().mean(dim=1).sqrt()
    assert naive_under.item() == 0.0
    # The default 1e-12 absolute tolerance accepted complete underflow.
    assert 0.0 == pytest.approx(1e-23 * inv_sqrt2)
    assert naive_under.item() != pytest.approx(1e-23 * inv_sqrt2, rel=1e-6, abs=0.0)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(
            torch.tensor([0.0, 1e20 * inv_sqrt2], dtype=torch.float32),
            expected_primal,
            rtol=1e-6,
            atol=0.0,
        )
    with pytest.raises(AssertionError, match="strictly positive"):
        _assert_positive_rms_close(
            torch.tensor([0.0, 1e20 * inv_sqrt2], dtype=torch.float32),
            expected_primal,
            rtol=1e-6,
        )
    with pytest.raises(AssertionError, match="strictly positive"):
        _assert_positive_rms_close(
            naive_under,
            torch.tensor([1e-23 * inv_sqrt2], dtype=torch.float32),
            rtol=1e-6,
        )


class _ScalarReadCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.scalar_reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.scalar_reads += 1
        return func(*args, **(kwargs or {}))


def test_reduce_channels_rms_vmap_grad_jacfwd_and_no_scalar_reads():
    batched = torch.tensor(
        [
            [[0.3, 0.4], [0.0, 0.0], [-1e-23, 0.0], [1e20, 0.0]],
            [[0.5, 1.2], [1e-24, 1e-24], [3e38, 0.0], [0.1, 0.2]],
        ],
        dtype=torch.float32,
    )
    vm = torch.func.vmap(lambda z: reduce_channels(z, "rms"))(batched)
    ref_vm = torch.stack([reduce_channels(batched[i], "rms") for i in range(2)])
    assert torch.equal(vm, ref_vm)

    vg = torch.func.vmap(torch.func.grad(lambda z: reduce_channels(z, "rms").sum()))(
        batched
    )
    ref_vg = torch.stack(
        [
            torch.func.grad(lambda z: reduce_channels(z, "rms").sum())(batched[i])
            for i in range(2)
        ]
    )
    assert torch.isfinite(vg).all()
    assert torch.equal(vg, ref_vg)

    jf = torch.func.jacfwd(lambda z: reduce_channels(z, "rms"))(batched[0])
    jr = torch.func.jacrev(lambda z: reduce_channels(z, "rms"))(batched[0])
    torch.testing.assert_close(jf, jr, rtol=1e-5, atol=1e-6)

    with _ScalarReadCounter() as counter:
        for row in batched:
            reduce_channels(row, "rms")
    assert counter.scalar_reads == 0


def test_nsim_vmap_handles_batched_lengths():
    gen = torch.Generator().manual_seed(11)
    a = torch.rand(2, 1, 5, 4, generator=gen, dtype=torch.float32) + 0.5
    b = torch.rand(2, 1, 5, 4, generator=gen, dtype=torch.float32) + 0.5
    paths = torch.arange(5).repeat(2, 1, 2, 1).transpose(2, 3)
    lengths = torch.tensor([[3], [5]])

    vm = torch.func.vmap(nsim)(a, b, paths, lengths)
    ref = torch.stack([nsim(a[i], b[i], paths[i], lengths[i]) for i in range(2)])
    assert torch.equal(vm, ref)

    bad_lengths = torch.tensor([[-1], [6]])
    bad = torch.func.vmap(nsim)(a, b, paths, bad_lengths)
    assert torch.isnan(bad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_nsim_and_rms_have_no_scalar_reads():
    device = torch.device("cuda", torch.cuda.current_device())
    a = torch.ones(2, 3, 4, device=device, dtype=torch.float32)
    b = torch.full((2, 3, 4), 2.0, device=device, dtype=torch.float32)
    paths = torch.arange(3, device=device).repeat(2, 2, 1).transpose(1, 2)
    valid_lengths = torch.tensor([3, 2], device=device)
    neg_lengths = torch.tensor([-1, 2], device=device)
    hi_lengths = torch.tensor([3, 10], device=device)
    empty_lengths = torch.tensor([0, 1], device=device)
    mixed = torch.tensor(
        [[0.3, 0.4], [0.0, 0.0], [1e-23, 0.0], [1e20, 0.0]],
        device=device,
        dtype=torch.float32,
    )

    with _ScalarReadCounter() as counter:
        valid = nsim(a, b, paths, valid_lengths)
        bad_neg = nsim(a, b, paths, neg_lengths)
        bad_hi = nsim(a, b, paths, hi_lengths)
        bad_empty = nsim(a, b, paths[:, :0], empty_lengths)
        rms = reduce_channels(mixed, "rms")
    assert counter.scalar_reads == 0
    assert torch.isfinite(valid).all()
    assert torch.isnan(bad_neg[0]) and torch.isfinite(bad_neg[1])
    assert torch.isfinite(bad_hi[0]) and torch.isnan(bad_hi[1])
    assert bad_empty[0].item() == 0.0 and torch.isnan(bad_empty[1])
    assert torch.isfinite(rms).all()
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    assert rms[2].item() > 0.0
    assert rms[2].item() == pytest.approx(1e-23 * inv_sqrt2, rel=1e-6, abs=0.0)
    assert rms[3].item() > 0.0
    assert rms[3].item() == pytest.approx(1e20 * inv_sqrt2, rel=1e-6, abs=0.0)


def test_scale_fingerprint_small_and_empty_spectrograms():
    a = torch.tensor([[[1.0]], [[4.0]]], dtype=torch.float32)
    b = torch.tensor([[[4.0]], [[4.0]]], dtype=torch.float32)
    fp = scale_fingerprint(a, b)
    assert fp.maxima.tolist() == [[1.0, 4.0], [4.0, 4.0]]
    assert fp.indices.tolist() == [[0, 0], [0, 0]]
    assert fp.branch.tolist() == [-1, 0]
    assert torch.isfinite(fp.margins).all()
    assert (fp.margins >= 0).all()

    # Asymmetric shape: one side has 1 element, the other has 2.
    b_two = torch.tensor([[[4.0], [1.0]], [[4.0], [3.0]]], dtype=torch.float32)
    fp_asym = scale_fingerprint(a, b_two)
    assert fp_asym.margins[:, 1].tolist() == [3.0, 1.0]
    assert torch.isfinite(fp_asym.margins).all()

    # Empty spectrogram does not crash scale_fingerprint or scale_pair.
    empty_a = torch.zeros(2, 0, 128, dtype=torch.float32, requires_grad=True)
    empty_b = torch.zeros(2, 0, 128, dtype=torch.float32, requires_grad=True)
    fp_empty = scale_fingerprint(empty_a, empty_b)
    assert fp_empty.branch.tolist() == [0, 0]
    assert fp_empty.factors.tolist() == [[1.0, 1.0], [1.0, 1.0]]
    sa, sb = scale_pair(empty_a, empty_b)
    assert sa.shape == empty_a.shape and sb.shape == empty_b.shape
    (sa.sum() + sb.sum()).backward()
    assert empty_a.grad is not None and empty_b.grad is not None


def test_perceptual_rejects_negative_num_samples():
    with pytest.raises(ValueError, match="num_samples"):
        perceptual(torch.zeros(1, 0, 128), -1)
    with pytest.raises(ValueError, match="num_samples"):
        perceptual(torch.zeros(1, 0, 128), -564)
    with pytest.raises(ValueError, match="num_samples"):
        spectrogram_steps(-1)
