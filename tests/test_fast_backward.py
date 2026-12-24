"""Compare the hand-derived front-end adjoints with PyTorch's recorded graph.

Both paths run the same forward operations, so energies and scores must agree
bitwise. The adjoints also repeat autograd's order of operations, so first
derivatives must agree bitwise too. We plant each mistake in the source of the
adjoint itself and require the comparison to reject it. Hessian products sum
in a different order and agree within a stated rounding bound.
"""

import inspect
import math

import pytest
import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from tools.probe_gradients import waveform_pair
from torchzimtohrli import _filterbank, _perceptual, _resonator
from torchzimtohrli._api import distance, distance_batch

BLOCK = _filterbank._BLOCK


def _recorded(patch):
    """Send both recurrences through ordinary autograd."""
    for module in (_filterbank, _resonator):
        patch.setattr(module, "_plain_reverse", lambda *tensors: False)


def _signals(samples):
    t = torch.arange(samples) / 48_000
    noise = torch.rand(samples, generator=torch.Generator().manual_seed(samples)) * 2 - 1
    impulse = torch.zeros(samples)
    impulse[samples // 2] = 1
    square = torch.where(torch.arange(samples) % 48 < 24, 1.0, -1.0)
    tone = 0.5 * torch.sin(math.tau * 440 * t)
    return torch.stack((noise, noise * 1e-4, tone, impulse, square, torch.zeros(samples)))


def _front_end(waveforms, *, chunk_size=None):
    """Energy and its vector-Jacobian product for one fixed random cotangent."""
    x = waveforms.clone().requires_grad_()
    energy = _filterbank.frame_energy(
        _resonator.drive(x, chunk_size=chunk_size), chunk_size=chunk_size
    )
    gen = torch.Generator().manual_seed(7)
    cotangent = torch.rand(energy.shape, generator=gen) * 2 - 1
    (grad,) = torch.autograd.grad(energy, x, cotangent)
    return energy.detach(), grad


def _both(monkeypatch, call):
    fast = call()
    with monkeypatch.context() as patch:
        _recorded(patch)
        recorded = call()
    return fast, recorded


@pytest.mark.parametrize("samples", [1, 2, 33, BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK, 1700, 2080])
def test_front_end_matches_the_recorded_graph(monkeypatch, samples):
    (energy, grad), (expected, wanted) = _both(monkeypatch, lambda: _front_end(_signals(samples)))
    assert torch.equal(energy, expected)
    assert torch.isfinite(wanted).all() and torch.equal(grad, wanted)
    # Silence has a zero gradient. Every other lane is live after one sample.
    assert not grad[-1].any()
    assert samples == 1 or grad[:-1].any(dim=1).all()


@pytest.mark.parametrize("chunk_size", [1, 17, BLOCK + 1])
def test_front_end_matches_across_chunk_sizes(monkeypatch, chunk_size):
    call = lambda: _front_end(_signals(BLOCK + 40), chunk_size=chunk_size)
    (energy, grad), (expected, wanted) = _both(monkeypatch, call)
    assert torch.equal(energy, expected) and torch.equal(grad, wanted)


def _plant(patch, module, name, correct, mistake):
    """Replace one line of the installed source and rebuild that object."""
    source = inspect.getsource(getattr(module, name))
    assert source.count(correct) == 1
    scope = dict(vars(module))
    exec(source.replace(correct, mistake), scope)
    patch.setattr(module, name, scope[name])


MISTAKES = {
    "resonator carry dropped": (
        _resonator, "_Resonate", "carry_x = _MUL0 * adjoint_x", "carry_x = 0 * adjoint_x"),
    "filter carry dropped between groups": (
        _filterbank, "_adjoint", "firsts = []",
        "firsts = []; first, second, third = (0 * c for c in (first, second, third))"),
    "overlap into the next frame dropped": (
        _filterbank, "_adjoint", " + complement * following[:, frame]", ""),
    "partial frame loses its complement": (
        _filterbank, "_adjoint", "if samples % _BLOCK else", "if False else"),
    "decay detached from one accumulator": (
        _filterbank, "_adjoint", "second = second * decay", "second = second"),
    "time reversed": (
        _filterbank, "_adjoint", "reversed(injected.unbind())", "injected.unbind()"),
    "phase components reversed": (
        _filterbank, "_adjoint", "torch.stack(phases[start:stop])",
        "torch.stack(phases[start:stop]).flip(1)"),
}


@pytest.mark.parametrize("mistake", MISTAKES)
def test_each_planted_mistake_changes_only_the_gradient(monkeypatch, mistake):
    # The complement is appreciable by the middle of the partial frame.
    waveforms = _signals(BLOCK + 400)
    energy, grad = _front_end(waveforms)
    with monkeypatch.context() as patch:
        _plant(patch, *MISTAKES[mistake])
        same, broken = _front_end(waveforms)
    assert torch.equal(same, energy)
    assert (broken - grad).norm() > 1e-3 * grad.norm()
    assert torch.equal(_front_end(waveforms)[1], grad)


def _score(reference, estimate):
    r, e = reference.clone().requires_grad_(), estimate.clone().requires_grad_()
    scores = distance_batch(r, e, reduction="none")
    return scores.detach(), *torch.autograd.grad(scores.sum(), (r, e))


@pytest.mark.parametrize("samples", [BLOCK, BLOCK + 1, 2900])
def test_public_score_and_both_gradients_match(monkeypatch, samples):
    signals = _signals(samples)[:4, None]
    pair = signals, signals.flip(0) / 2
    fast, recorded = _both(monkeypatch, lambda: _score(*pair))
    assert recorded[1].any() and recorded[2].any()
    assert all(torch.equal(a, b) for a, b in zip(fast, recorded, strict=True))
    # Detaching the pair scale leaves the scores alone and must be noticed.
    factors = _perceptual._factors
    monkeypatch.setattr(_perceptual, "_factors", lambda maxima: factors(maxima).detach())
    detached = _score(*pair)
    assert torch.equal(detached[0], recorded[0]) and not torch.equal(detached[2], recorded[2])


def _hessian_product(reference, estimate, v):
    e = estimate.clone().requires_grad_()
    (g,) = torch.autograd.grad(distance(reference, e), e, create_graph=True)
    return g.detach(), torch.autograd.grad(g @ v, e)[0]


@pytest.mark.parametrize("samples", [96, BLOCK + 40])
def test_hessian_product_matches_within_rounding(monkeypatch, record_property, samples):
    # Two paths meet at the drive, and the single node changes the order of
    # that sum. The first derivative still matches bitwise.
    a, x = waveform_pair(samples)
    v = torch.where(torch.arange(samples) % 3 == 0, 1.0, -1.0)
    (g, hv), (recorded_g, recorded_hv) = _both(monkeypatch, lambda: _hessian_product(a, x, v))
    assert recorded_g.any() and torch.equal(g, recorded_g)

    def error(actual):
        return float((actual - recorded_hv).norm() / recorded_hv.norm())

    record_property("relative_error", error(hv))
    # Observed 1.2e-6 and 6.3e-7 on Linux x86-64. The mistake gives 0.8.
    assert error(hv) < 1e-5
    # The outer pass crosses the adjoint, so the same bound rejects a mistake.
    _plant(monkeypatch, *MISTAKES["decay detached from one accumulator"])
    assert error(_hessian_product(a, x, v)[1]) > 1e-5


def _batched_rows(reference, estimate, v):
    e = estimate.clone().requires_grad_()
    d = distance(reference, e)
    return torch.autograd.grad(d, e, torch.tensor([1.0, -2.0]), is_grads_batched=True)


def _dual_cotangent(reference, estimate, v):
    e = estimate.clone().requires_grad_()
    d = distance(reference, e)
    with torch.autograd.forward_ad.dual_level():
        seed = torch.autograd.forward_ad.make_dual(torch.tensor(1.0), torch.tensor(3.0))
        (g,) = torch.autograd.grad(d, e, seed)
        return tuple(torch.autograd.forward_ad.unpack_dual(g))


def _forward_mode(reference, estimate, v):
    return torch.func.jvp(lambda e: distance(reference, e), (estimate,), (v,))


def _forward_over_reverse(reference, estimate, v):
    return torch.func.jvp(torch.func.grad(lambda e: distance(reference, e)), (estimate,), (v,))


def _closed_over(reference, estimate, v):
    # The transform is active but wraps neither waveform.
    e = estimate.clone().requires_grad_()
    rows = torch.func.vmap(lambda c: c * distance(reference, e))(torch.tensor([1.0, -2.0]))
    return rows.detach(), torch.autograd.grad(rows.sum(), e)[0]


def _twice(reference, estimate, v):
    e = estimate.clone().requires_grad_()
    d = distance(reference, e)
    return [torch.autograd.grad(d, e, retain_graph=True)[0] for _ in range(2)]


def _recomputed(reference, estimate, v):
    e = estimate.clone().requires_grad_()
    d = checkpoint(distance, reference, e, use_reentrant=False)
    return torch.autograd.grad(d, e)


@pytest.mark.parametrize("transform,adjoints", [
    (_forward_mode, 0), (_forward_over_reverse, 0), (_closed_over, 0),
    (_batched_rows, 1), (_dual_cotangent, 1), (_twice, 2), (_recomputed, 1),
])
def test_other_derivatives_match_and_use_the_expected_path(monkeypatch, transform, adjoints):
    a, x = waveform_pair(BLOCK + 40)
    v = torch.where(torch.arange(x.numel()) % 3 == 0, 1.0, -1.0)
    adjoint, calls = _filterbank._adjoint, []
    monkeypatch.setattr(
        _filterbank, "_adjoint", lambda *args: calls.append(1) or adjoint(*args)
    )
    fast, recorded = _both(monkeypatch, lambda: transform(a, x, v))
    assert len(calls) == adjoints
    for left, right in zip(fast, recorded, strict=True):
        assert right.any() and torch.equal(left, right)


def _vmap_pullback(score, estimate, seeds):
    return torch.func.vmap(lambda c: torch.autograd.grad(score, estimate, c)[0])(seeds)


def _batched_pullback(score, estimate, seeds):
    return torch.autograd.grad(score, estimate, seeds, is_grads_batched=True)[0]


def _checkpointed_outcome(monkeypatch, pullback, shape, check, early_stop):
    """Compare batched gradients through a checkpoint with the recorded rows."""
    gen = torch.Generator().manual_seed(3)
    reference = torch.rand(shape, generator=gen) * 1.6 - 0.8
    e = (reference * 0.5 + 0.1 * torch.rand(shape, generator=gen)).requires_grad_()
    seeds = (torch.arange(2.0 * shape[0] * shape[1]) - 1.25).reshape(2, *shape[:2])
    score = lambda e: distance_batch(reference, e, reduction="none")
    with monkeypatch.context() as patch:
        _recorded(patch)
        recorded = score(e)
        rows = [torch.autograd.grad(recorded, e, c, retain_graph=True)[0] for c in seeds]
    with set_checkpoint_early_stop(early_stop):
        checkpointed = checkpoint(score, e, use_reentrant=False, determinism_check=check)
        try:
            actual = pullback(checkpointed, e, seeds)
        except RuntimeError:  # CheckpointError is a subclass.
            return "raised"
    return "equal" if torch.equal(actual, torch.stack(rows)) else "different"


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("check", ["default", "none"])
@pytest.mark.parametrize("shape", [(1, 1, 300), (2, 2, BLOCK + 40)])
def test_batched_backward_through_a_checkpoint_is_equal_or_raises(
    monkeypatch, shape, check, early_stop
):
    # Under torch.func.vmap the recomputation records other operations, and
    # determinism_check="none" stops PyTorch from comparing the saved tensors.
    settings = shape, check, early_stop
    assert _checkpointed_outcome(monkeypatch, _vmap_pullback, *settings) in ("equal", "raised")
    assert _checkpointed_outcome(monkeypatch, _batched_pullback, *settings) == "equal"
    # A wrong gradient that raises nothing must be reported as different.
    _plant(monkeypatch, *MISTAKES["decay detached from one accumulator"])
    assert _checkpointed_outcome(monkeypatch, _batched_pullback, *settings) == "different"
