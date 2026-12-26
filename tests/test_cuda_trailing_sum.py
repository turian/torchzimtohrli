"""The CUDA window sum kernel must return the bits of the recorded left-to-right loop."""

import pytest
import torch

from torchzimtohrli import _cuda_fused, _nsim
from torchzimtohrli.functional import zimtohrli

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def _assert_same_bits(actual, expected, name=""):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
    # Compare words, so that -0.0 and 0.0 differ. Either NaN payload is a NaN.
    both_nan = actual.isnan() & expected.isnan()
    differs = (actual.view(torch.int32) != expected.view(torch.int32)) & ~both_nan
    assert not differs.any(), f"{name}: {int(differs.sum())} words differ"


def _values(shape, *, device="cuda"):
    # Magnitudes over many binades, so that any other order of additions rounds apart.
    g = torch.Generator().manual_seed(289)
    values = torch.rand(shape, generator=g) - 0.3
    scales = torch.randint(-6, 17, shape, generator=g)
    return torch.ldexp(values, scales).to(device)


@cuda
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 1),
        (1, 7, 4),
        (2, 9, 6),
        (3, 257, 128),
        (64, 1447, 128),  # The largest batch.
        (2, 2893, 128),  # The longest path of a 17-second clip.
    ],
)
def test_kernel_matches_the_loop(shape):
    values = _values(shape)
    for dim in (0, 1, 2):
        length = shape[dim]
        for width in {1, 5, 8, max(1, length - 1), length, length + 3, 2**40}:
            _assert_same_bits(
                _nsim._trailing_sum(values, width, dim, fused=True),
                _nsim._trailing_sum(values, width, dim),
                f"dim={dim} width={width}",
            )


@cuda
def test_kernel_matches_the_loop_on_special_values_and_cpu():
    tiny = 2.0**-149
    column = torch.tensor(
        [-0.0, -0.0, tiny, tiny, -tiny, 1e38, 3e38, 3e38, float("inf"), float("-inf"), 1.0,
         float("nan"), 2.0]
    )
    values = column[None, :, None].expand(2, -1, 3)
    for width in (1, 2, 8, 20):
        expected = _nsim._trailing_sum(values, width, 1)
        actual = _nsim._trailing_sum(values.cuda(), width, 1, fused=True)
        _assert_same_bits(actual, _nsim._trailing_sum(values.cuda(), width, 1), f"width={width}")
        _assert_same_bits(actual.cpu(), expected, f"width={width} CPU")
    # A view with another layout and a lazy negation must reach the kernel as values.
    strided = _values((3, 40, 10))[:, :, ::2]
    negated = torch._neg_view(strided)
    assert negated.is_neg() and not strided.is_contiguous()
    _assert_same_bits(
        _nsim._trailing_sum(negated, 8, 1, fused=True), _nsim._trailing_sum(-strided, 8, 1)
    )


@cuda
def test_derivatives_and_transforms_keep_their_rules():
    values, seed = _values((2, 40, 128)), _values((2, 40, 128)).flip(1)

    def both(function):
        return [function(fused) for fused in (True, False)]

    def reverse(fused):
        leaf = values.clone().requires_grad_()
        output = _nsim._trailing_sum(leaf, 8, 1, fused=fused)
        (gradient,) = torch.autograd.grad(output, leaf, seed)
        return output.detach(), gradient

    def forward(fused):
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(values, seed)
            output = _nsim._trailing_sum(dual, 8, 1, fused=fused)
            return torch.autograd.forward_ad.unpack_dual(output)

    def mapped(fused):
        return (torch.func.vmap(lambda x: _nsim._trailing_sum(x, 8, 0, fused=fused))(values),)

    def functional(fused):
        return torch.func.jvp(
            lambda x: _nsim._trailing_sum(x, 8, 1, fused=fused), (values,), (seed,)
        )

    for function in (reverse, forward, mapped, functional):
        for actual, expected in zip(*both(function), strict=True):
            _assert_same_bits(actual, expected, function.__name__)


def _burst_and_quiet_tail():
    # A full-scale burst, then 16.5 quiet seconds: the shape of the input on which
    # other summation orders left Google's result (torchzimtohrli issue 289).
    g = torch.Generator().manual_seed(2890)
    burst = torch.rand(24_000, generator=g) * 2 - 1
    reference = torch.cat((burst, torch.zeros(792_000)))
    estimate = torch.cat((burst, torch.full((792_000,), 1e-3)))
    return reference.cuda(), estimate.cuda()


def _noise(batch, samples):
    g = torch.Generator().manual_seed(93)
    data = torch.rand((2, batch, 1, samples), generator=g) - 0.5
    return data[0].cuda(), data[1].cuda()


def _score_both(monkeypatch, reference, estimate, *, gradient=False):
    """Score with the kernel, then with the loop in its place, and count launches."""
    kernel, calls, results = _nsim._kernel_trailing_sum, [], []

    def count(values, width, dim):
        calls.append(dim)
        return kernel(values, width, dim)

    for replacement in (count, _nsim._loop_trailing_sum):
        monkeypatch.setattr(_nsim, "_kernel_trailing_sum", replacement)
        leaf = estimate.clone().requires_grad_(gradient)
        scores = zimtohrli(leaf, reference)
        results.append([scores.detach()])
        if gradient:
            results[-1].append(torch.autograd.grad(scores.sum(), leaf)[0])
        monkeypatch.undo()
    # Five window means, each over steps and then over bands. The loop control adds none.
    assert calls == [1, 2] * 5
    for actual, expected in zip(*results, strict=True):
        _assert_same_bits(actual, expected)


@cuda
@pytest.mark.parametrize("case", ["one", "large-batch", "long-batch", "witness"])
def test_public_scores_match_the_loop(monkeypatch, case):
    if case == "witness":
        reference, estimate = _burst_and_quiet_tail()
    else:
        reference, estimate = _noise(
            *{"one": (1, 48_000), "large-batch": (64, 48_000), "long-batch": (28, 816_000)}[case]
        )
    _score_both(monkeypatch, reference, estimate)


@cuda
@pytest.mark.parametrize("batch,samples", [(1, 16_384), (16, 1024)])
def test_public_gradients_match_the_loop(monkeypatch, batch, samples):
    # CUDA backward may add in any order by default, so even the loop can differ from itself.
    before = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        _score_both(monkeypatch, *_noise(batch, samples), gradient=True)
    finally:
        torch.use_deterministic_algorithms(before[0], warn_only=before[1])


@cuda
@pytest.mark.parametrize(
    "right,wrong",
    [
        ("float running = v[0];", "double running = v[0];"),
        ("t >= width; --t", "t > width; --t"),
    ],
)
def test_a_planted_mistake_in_the_kernel_is_seen(monkeypatch, right, wrong):
    values = _values((2, 64, 128))
    expected = _nsim._trailing_sum(values, 8, 1)
    assert _nsim._SUM_SOURCE.count(right) == 1
    _cuda_fused._kernels.cache_clear()
    try:
        monkeypatch.setattr(_nsim, "_SUM_SOURCE", _nsim._SUM_SOURCE.replace(right, wrong))
        with pytest.raises(AssertionError, match="words differ"):
            _assert_same_bits(_nsim._trailing_sum(values, 8, 1, fused=True), expected)
    finally:
        monkeypatch.undo()
        _cuda_fused._kernels.cache_clear()
    _assert_same_bits(_nsim._trailing_sum(values, 8, 1, fused=True), expected)
