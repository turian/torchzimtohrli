"""Compare the hand-derived front-end adjoints with PyTorch's recorded graph.

Both paths run the same forward operations, so energies and scores must agree
bitwise. The adjoints also repeat autograd's order of operations, so first
derivatives must agree bitwise on these inputs too. We plant each mistake in the source of the
adjoint itself and require the comparison to reject it. Hessian products sum
in a different order and agree within a stated rounding bound.
"""

from contextlib import nullcontext
import inspect
import math
import subprocess
import sys
from types import SimpleNamespace
import warnings

import pytest
import torch
import torch.autograd.forward_ad as forward_ad
from torch.utils import checkpoint as checkpointing
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import CheckpointError, checkpoint, set_checkpoint_early_stop

from tools.probe_gradients import waveform_pair
from torchzimtohrli import _api, _cuda_fused, _filterbank, _perceptual, _resonator
from torchzimtohrli._api import distance, distance_batch

BLOCK = _filterbank._BLOCK
# PyTorch 2.12 fixed one error in nested checkpoints under forward mode, not all of
# them. TorchVersion orders pre-releases before the release. We do not read the
# package's own setting here.
HAS_NESTING_FIX = torch.__version__ >= "2.12"
transforms_under_hooks = pytest.mark.skipif(
    torch.__version__ < "2.5", reason="PyTorch 2.4 refuses torch.func inside a checkpoint")
selective_checkpoints = pytest.mark.skipif(
    not hasattr(checkpointing, "create_selective_checkpoint_contexts"),
    reason="PyTorch 2.4 has no selective checkpoints")


def _recorded(patch):
    """Send both recurrences through ordinary autograd."""
    patch.setattr(_resonator, "_plain_reverse", lambda *tensors: False)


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


@pytest.mark.parametrize("samples", [1, 2])
@pytest.mark.parametrize("wrap", [lambda f, e: f(e), lambda f, e: checkpoint(f, e, use_reentrant=False)],
                         ids=["plain", "checkpoint"])
def test_second_derivatives_of_the_shortest_clips_stay_connected(samples, wrap):
    # One sample never reaches the output, so its gradient is zero, not absent.
    # Without the connection, torch.autograd.grad raises here.
    reference, estimate = _random_pair((1, 1, samples))
    a, e = reference.requires_grad_(), estimate.requires_grad_()
    out = wrap(lambda e: distance_batch(a, e).sum(), e)
    first, = torch.autograd.grad(out, e, create_graph=True)
    second = torch.autograd.grad(first.square().sum(), (a, e))
    assert all(bool(s.any()) == (samples > 1) for s in second)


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


def _offloaded(reference, estimate, v):
    e = estimate.clone().requires_grad_()
    with torch.autograd.graph.save_on_cpu():
        d = distance(reference, e)
    return torch.autograd.grad(d, e)


@pytest.mark.parametrize("transform,adjoints", [
    (_forward_mode, 0), (_forward_over_reverse, 0), (_closed_over, 0),
    (_batched_rows, 1), (_dual_cotangent, 1), (_twice, 2),
    (_recomputed, int(HAS_NESTING_FIX)), (_offloaded, 0),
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


def _by_vmap(out, wrt, seeds):
    return torch.func.vmap(lambda c: torch.autograd.grad(out, wrt, c)[0])(seeds)


def _by_nested_vmap(out, wrt, seeds):
    inner = torch.func.vmap(lambda c: torch.autograd.grad(out, wrt, c)[0])
    return torch.func.vmap(inner)(seeds[None])[0]


def _by_batch(out, wrt, seeds):
    return torch.autograd.grad(out, wrt, seeds, is_grads_batched=True)[0]


def _by_jacfwd(out, wrt, seeds):
    row = torch.func.jacfwd(lambda c: torch.autograd.grad(out, wrt, c)[0])(torch.tensor(1.0))
    return torch.stack([c * row for c in seeds])


def _by_jvp(out, wrt, seeds):
    one = torch.tensor(1.0)
    row = torch.func.jvp(lambda c: torch.autograd.grad(out, wrt, c)[0], (one,), (one,))[1]
    return torch.stack([c * row for c in seeds])


def _random_pair(shape):
    gen = torch.Generator().manual_seed(3)
    reference = torch.rand(shape, generator=gen) * 1.6 - 0.8
    return reference, reference * 0.5 + 0.1 * torch.rand(shape, generator=gen)


def _penalty(reference, estimate):
    d = distance_batch(reference, estimate).sum()
    return torch.autograd.grad(d, estimate, create_graph=True)[0].square().sum()


# Function of the reference, estimate and a weight, the weight's shape, and the
# operand to differentiate. Work outside the score saves tensors of its own.
REGIONS = {
    "scalar weight after": (lambda a, e, w: distance_batch(a, e).sum() + w.sin(), (), "w"),
    "128 weights after": (lambda a, e, w: distance_batch(a, e).sum() + w.sin().sum(), (128,), "w"),
    "one weight after": (lambda a, e, w: distance_batch(a, e).sum() + w.sin().sum(), (1,), "w"),
    "learned loss weight": (lambda a, e, w: distance_batch(a, e).sum() * w.exp() + w, (), "w"),
    "second loss after": (
        lambda a, e, w: distance_batch(a, e).sum() + (e - a).square().mean(), (), "e"),
    "weight before": (lambda a, e, w: w.sin() + distance_batch(a, e).sum(), (), "w"),
    "gradient penalty": (lambda a, e, w: _penalty(a, e) + w.sin(), (), "w"),
}


def _region_gradients(monkeypatch, region, shape, pullback, early_stop=True, check="default"):
    """Gradients through a checkpoint, then through the recorded graph."""
    function, weights, operand = REGIONS[region]
    reference, estimate = _random_pair(shape)
    e = estimate.requires_grad_()
    w = torch.linspace(0.2, 0.9, max((1, *weights))).reshape(weights).requires_grad_()
    wrt, seeds = {"e": e, "w": w}[operand], torch.tensor([1.0, -2.0])
    with monkeypatch.context() as patch:
        _recorded(patch)
        out = function(reference, e, w)
        rows = [torch.autograd.grad(out, wrt, c, retain_graph=True)[0] for c in seeds]
    with set_checkpoint_early_stop(early_stop):
        out = checkpoint(
            lambda e, w: function(reference, e, w), e, w,
            use_reentrant=False, determinism_check=check,
        )
        return pullback(out, wrt, seeds), torch.stack(rows)


@transforms_under_hooks
@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("shape", [(1, 1, 2), (1, 1, 300), (2, 2, BLOCK + 1)])
@pytest.mark.parametrize("region", REGIONS)
def test_checkpointed_regions_match_inside_vmap(monkeypatch, region, shape, early_stop):
    for pullback in (_by_vmap, _by_nested_vmap, _by_batch):
        actual, expected = _region_gradients(monkeypatch, region, shape, pullback, early_stop)
        assert expected.any() and torch.equal(actual, expected), pullback.__name__


@transforms_under_hooks
@pytest.mark.parametrize("pullback", [_by_vmap, _by_jacfwd])
def test_a_checkpoint_that_sees_two_paths_gives_a_wrong_gradient(monkeypatch, pullback):
    call = lambda check: _region_gradients(
        monkeypatch, "scalar weight after", (1, 1, 300), pullback, check=check)
    actual, expected = call("default")
    assert torch.equal(actual, expected)
    # Without the hook test, the checkpoint sees what we save. A recomputation
    # inside a transform uses the recorded graph and the forward does not, so
    # this region fails silently unless PyTorch compares the shapes.
    monkeypatch.setattr(_resonator, "_saved_tensors_hooks_active", lambda: False)
    actual, expected = call("none")
    assert (actual - expected).abs().amax() > 1e-2


def _penalty_gradients(pullback):
    reference, estimate = _random_pair((1, 1, 300))
    e = estimate.requires_grad_()
    out = _penalty(reference, e)
    seeds = torch.tensor([1.0, -2.0])
    rows = torch.stack([torch.autograd.grad(out, e, c, retain_graph=True)[0] for c in seeds])
    out = checkpoint(
        lambda e: _penalty(reference, e), e, use_reentrant=False)
    return pullback(out, e, seeds), rows


@transforms_under_hooks
def test_gradient_penalty_in_a_checkpoint_needs_one_path(monkeypatch):
    # A recomputation inside vmap must choose the adjoint, as the forward did.
    for pullback in (_by_vmap, _by_nested_vmap, _by_batch):
        actual, expected = _penalty_gradients(pullback)
        assert (actual - expected).norm() < 1e-5 * expected.norm() and expected.any()
    if not HAS_NESTING_FIX:
        return  # These versions keep the recorded graph, whatever the transforms.
    _plant(monkeypatch, _resonator, "_context_allows_adjoint",
           "return _checkpoint_uses_adjoint()",
           "return _checkpoint_uses_adjoint() and not _transforms_active()")
    try:
        actual, expected = _penalty_gradients(_by_vmap)
    except (RuntimeError, AssertionError):
        return  # The checkpoint noticed that the two passes differ.
    assert (actual - expected).norm() > 1e-2 * expected.norm()


@pytest.mark.skipif(not HAS_NESTING_FIX, reason="PyTorch cannot recompute these")
# PyTorch can return a wrong gradient for save_on_cpu and jacfwd together.
@pytest.mark.parametrize("outer,pullback", [
    ("checkpoint", _by_vmap), ("checkpoint", _by_jacfwd), ("save_on_cpu", _by_vmap)])
def test_a_gradient_penalty_works_in_a_surrounded_checkpoint(monkeypatch, outer, pullback):
    # Forward mode wraps the score when it recomputes a nested checkpoint, but
    # not in the forward pass, so the forward pass must not use the adjoint.
    reference, estimate = _random_pair((1, 1, 300))
    e, w = estimate.requires_grad_(), torch.tensor(0.2, requires_grad=True)
    region = lambda e, w: _penalty(reference, e) * w.sin()
    inner = lambda e, w: checkpoint(region, e, w, use_reentrant=False)
    seeds = torch.tensor([1.0, -2.0])
    with monkeypatch.context() as patch:
        _recorded(patch)
        out = region(e, w)
        expected = torch.stack([torch.autograd.grad(out, w, c, retain_graph=True)[0] for c in seeds])

    def call():
        if outer == "checkpoint":
            out = checkpoint(inner, e, w, use_reentrant=False)
        else:
            with torch.autograd.graph.save_on_cpu():
                out = inner(e, w)
        return pullback(out, w, seeds)

    calls = _count_adjoints(monkeypatch)
    assert expected.any() and torch.equal(call(), expected) and not calls


@pytest.mark.skipif(not HAS_NESTING_FIX, reason="these versions keep the recorded graph")
@pytest.mark.parametrize("records", ["forward", "recomputation"])
def test_a_recomputation_that_changes_path_is_refused(monkeypatch, records):
    # We force one pass onto the other path.
    reference, estimate = _random_pair((1, 1, 64))
    e, w = estimate.requires_grad_(), torch.tensor(0.7, requires_grad=True)
    score = lambda e: distance_batch(reference, e).sum()

    def gradient(region):
        with monkeypatch.context() as patch:
            if records == "forward":
                _recorded(patch)
            out = _checkpoint(region, e, w)
        with monkeypatch.context() as patch:
            if records == "recomputation":
                _recorded(patch)
            return torch.autograd.grad(out, w)[0]

    with pytest.raises(CheckpointError, match="in another way than its forward pass"):
        gradient(OWN_LEAVES["gradient norm"](score))
    if records == "recomputation":
        # Backward needs nothing from this score on, so the difference does no harm.
        assert torch.equal(gradient(lambda e, w: (w.sin(), score(e))[0]), w.detach().cos())
        # Without our comparison PyTorch pairs the wrong tensors and says nothing.
        monkeypatch.setattr(_resonator, "_compare_passes", lambda saves: None)
        wrong = gradient(OWN_LEAVES["gradient norm"](score))
        right = torch.autograd.grad(OWN_LEAVES["gradient norm"](score)(e, w), w)[0]
        assert _error(wrong, right) > 0.5


def _extra_score_gradients(
    region_score, extra, tail_shapes, early_stop=True, around=nullcontext, check="default"
):
    """The gradients of later terms when only the recomputation runs an extra score.

    extra(score, e, w) runs that score. The tails' gradient is their cosine.
    """
    reference, estimate = _random_pair((1, 1, 5))
    e, w = estimate.requires_grad_(), torch.tensor(0.7, requires_grad=True)
    generator = torch.Generator().manual_seed(4)
    tails = [(3 * torch.rand(shape, generator=generator)).requires_grad_() for shape in tail_shapes]
    score = lambda e: distance_batch(reference, e).sum()
    passes = []

    def region(e, w, *tails):
        passes.append(None)
        out = w.sin() + (score(e.detach() * w) if region_score else 0)
        if len(passes) > 1:
            extra(score, e, w)
        return out + sum(tail.sin().sum() for tail in tails)

    with set_checkpoint_early_stop(early_stop), around():
        out = checkpoint(region, e, w, *tails, use_reentrant=False, determinism_check=check)
    gradients = torch.autograd.grad(out, tails, retain_graph=True)
    assert len(passes) == 2
    return gradients, [tail.detach().cos() for tail in tails]


# Each score with the first tensors that it saves for backward. The first is the
# waveform, saved by the caller's own product with w.
EXTRA_SCORES = {
    "of a product": (lambda score, e, w: score(e.detach() * w), [(1, 1, 5), (32,), (32,), (2, 5)]),
    "of a leaf": (lambda score, e, w: score(e), [(32,), (32,), (2, 5)]),
}


@pytest.mark.skipif(not HAS_NESTING_FIX, reason="these versions keep the recorded graph")
@pytest.mark.parametrize("extra,later,region_score", [
    ("of a product", 4, True), ("of a product", 3, True), ("of a product", 2, True),
    ("of a leaf", 3, True), ("of a leaf", 2, True), ("of a leaf", 1, True),
    # The first score decides that a checkpoint uses the adjoint, so here the extra one is recorded.
    ("of a product", 3, False), ("of a leaf", 1, False)])
def test_an_extra_score_in_the_recomputation_is_refused(monkeypatch, extra, later, region_score):
    run, shapes = EXTRA_SCORES[extra]
    for early_stop in (True, False):
        with pytest.raises(CheckpointError, match="in another way than its forward pass"):
            _extra_score_gradients(region_score, run, shapes[:later], early_stop)
    monkeypatch.setattr(_api, "_refuse_extra_score", lambda waveforms: None)
    if later == len(shapes):
        # Backward still needs a tensor when the extra score reaches its first filter, whose
        # call is beyond the forward pass's list.
        with pytest.raises(CheckpointError, match="in another way than its forward pass"):
            _extra_score_gradients(region_score, run, shapes[:later])
    # Without our checks PyTorch pairs the extra score's tensors with the later terms.
    monkeypatch.setattr(_resonator, "_refuse_if_needed", lambda pack, frame: None)
    wrong, right = _extra_score_gradients(region_score, run, shapes[:later])
    assert min(map(_error, wrong, right)) > 0.1


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("grad,detach", [(False, False), (True, True)], ids=["no_grad", "plain waveforms"])
def test_an_extra_score_that_saves_nothing_is_allowed(grad, detach, early_stop):
    def run(score, e, w):
        with torch.set_grad_enabled(grad):
            score(e.detach() if detach else e * w)

    actual, expected = _extra_score_gradients(True, run, EXTRA_SCORES["of a leaf"][1], early_stop)
    assert all(map(torch.equal, actual, expected))


@pytest.mark.skipif(not HAS_NESTING_FIX, reason="we compare the two passes from PyTorch 2.12")
def test_an_extra_score_keeps_its_outcome_if_the_checkpoint_compares_no_shapes(monkeypatch):
    # The caller turned PyTorch's comparison off, so we leave the value as PyTorch gives it.
    run, shapes = EXTRA_SCORES["of a leaf"]
    call = lambda: _extra_score_gradients(True, run, shapes[:1], check="none")
    (actual,), (right,) = call()
    monkeypatch.setattr(_api, "_refuse_extra_score", lambda waveforms: None)
    (expected,), _ = call()
    assert torch.equal(actual, expected) and _error(actual, right) > 0.1


@pytest.mark.skipif(not HAS_NESTING_FIX, reason="we compare the two passes from PyTorch 2.12")
def test_an_extra_score_is_refused_in_a_checkpoint_that_keeps_the_recorded_graph(monkeypatch):
    run, shapes = EXTRA_SCORES["of a leaf"]
    call = lambda: _extra_score_gradients(True, run, shapes[:1], around=torch.autograd.graph.save_on_cpu)
    calls = _count_adjoints(monkeypatch)
    with pytest.raises(CheckpointError, match="in another way than its forward pass"):
        call()
    monkeypatch.setattr(_api, "_refuse_extra_score", lambda waveforms: None)
    assert min(map(_error, *call())) > 0.1 and not calls


def test_comparing_shapes_runs_no_operation():
    # A selective checkpoint's policy would see it.
    class Refuse(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            raise AssertionError(f"ran {func}")

    with Refuse():
        with pytest.raises(AssertionError, match="aten.empty"):
            torch.empty(1)
        for describe, compares in ((lambda t: t.shape, True), (lambda t: None, False), (None, False)):
            assert _resonator._compares_shapes(SimpleNamespace(metadata_fn=describe)) is compares


# From 2.13, PyTorch refuses these two programs itself.
only_in_2_12 = pytest.mark.skipif(
    not torch.__version__ >= "2.12" or torch.__version__ >= "2.13", reason="only PyTorch 2.12 allows this program")


@only_in_2_12
def test_a_selective_policy_does_not_see_the_check_for_an_extra_score():
    # The policy saves the operation that makes an empty tensor.
    reference, estimate = _random_pair((1, 1, 5))
    e, tail = estimate.requires_grad_(), torch.linspace(0, 3, 32).requires_grad_()
    saved = torch.ops.aten.empty.memory_format
    passes = []

    def region(e, tail):
        passes.append(None)
        if len(passes) > 1:
            distance_batch(reference, e)
        return tail.sin().sum()

    out = _keep(region, e, tail, saved=saved)
    with pytest.raises(CheckpointError, match="in another way than its forward pass"):
        torch.autograd.grad(out, tail)


@only_in_2_12
def test_a_selective_checkpoint_may_take_a_gradient_before_its_score():
    # That gradient recomputes the region while its forward pass is unfinished. Without
    # early stop the recomputation reaches the score first, though both passes are the same.
    reference, estimate = _random_pair((1, 1, 300))
    e = estimate.requires_grad_()

    def region(e):
        gradient, = torch.autograd.grad(e.sin().sum(), e, create_graph=True)
        return (gradient * e).sum() + distance_batch(reference, e).sum()

    with set_checkpoint_early_stop(False):
        out = _keep(region, e, saved=torch.ops.aten.empty.memory_format)
        actual, = torch.autograd.grad(out, e)
    expected, = torch.autograd.grad(region(e), e)
    assert torch.equal(actual, expected) and expected.any()


def test_an_extra_score_that_backward_does_not_need_is_allowed():
    # PyTorch stops the recomputation before this score, or no later tensor is needed.
    reference, estimate = _random_pair((1, 1, 300))
    e, w = estimate.requires_grad_(), torch.tensor(0.7, requires_grad=True)
    score = lambda e: distance_batch(reference, e).sum()
    for later in (False, True):
        passes = []

        def region(e, w):
            passes.append(None)
            out = score(e) * w
            if len(passes) > 1:
                score(e * w)
            unused = (e * w).sin() if later else None
            return out, unused

        out, _ = _checkpoint(region, e, w)
        del _
        actual = torch.autograd.grad(out, (e, w))
        expected = torch.autograd.grad(score(e) * w, (e, w))
        assert len(passes) == 2 and all(map(torch.equal, actual, expected))


def _own_leaf(value):
    # PyTorch refuses requires_grad_() inside a transform, but not this.
    leaf = value.detach()
    leaf.requires_grad = True
    return leaf


def _slope(score, value):
    leaf = _own_leaf(value)
    return torch.autograd.grad(score(leaf), leaf)[0]


def _slope_at_zero(score, value):
    shift = torch.zeros_like(value, requires_grad=True)
    return torch.autograd.grad(score(value + shift), shift)[0]


# Regions that differentiate the score at a leaf of their own, without create_graph.
OWN_LEAVES = {
    "gradient norm": lambda score: lambda e, w: w * _slope(score, e).norm(),
    "added leaf": lambda score: lambda e, w: w * _slope_at_zero(score, e.detach()).norm(),
    "attack, then score": lambda score: lambda e, w: score(e * w + 0.01 * _slope(score, e).sign()),
    "slope not used": lambda score: lambda e, w: (_slope(score, e), (w * e).sin().sum())[1],
    # The first score decides that the checkpoint uses the adjoint, before any transform.
    "inside jvp": lambda score: lambda e, w: w * score(e) + torch.func.jvp(
        lambda w: w * _slope(score, e).norm(), (w,), (torch.ones_like(w),))[0],
}


@transforms_under_hooks
@pytest.mark.parametrize("check", ["default", "none"])
@pytest.mark.parametrize("pullback", [_by_vmap, _by_jacfwd, _by_jvp])
@pytest.mark.parametrize("region", OWN_LEAVES)
def test_a_region_may_differentiate_at_its_own_leaf(monkeypatch, region, pullback, check):
    # torch.func.jvp over the backward pass wraps the recomputed leaf, and the wrapper
    # needs the gradient. The adjoint must take it, or the two passes differ.
    reference, estimate = _random_pair((1, 1, 64))
    function = OWN_LEAVES[region](lambda e: distance_batch(reference, e).sum())
    e, w = estimate.requires_grad_(), torch.tensor(0.7, requires_grad=True)
    expected = torch.autograd.grad(function(e, w), w)[0]
    calls = _count_adjoints(monkeypatch)
    out = checkpoint(function, e, w, use_reentrant=False, determinism_check=check)
    forward = len(calls)
    actual = pullback(out, w, torch.tensor([1.0, -2.0]))
    assert expected and torch.allclose(actual, torch.stack([expected, -2 * expected]), rtol=1e-6, atol=0)
    assert (forward > 0) == (len(calls) > forward) == (HAS_NESTING_FIX and check == "default")


@pytest.mark.parametrize("operand", ["e", "w"])
def test_nested_checkpoints_under_jvp(operand):
    # Before 2.12, PyTorch recomputes this layout with the wrong saved tensors. For the
    # weight it returns a wrong gradient on its own. For the estimate it raises,
    # and hiding our tensors turned that error into a wrong gradient.
    if operand == "w" and not HAS_NESTING_FIX:
        pytest.skip("this PyTorch returns a wrong gradient without our package too")
    reference, estimate = _random_pair((1, 1, 64))
    e, w = estimate.requires_grad_(), torch.tensor(0.2, requires_grad=True)
    wrt = {"e": e, "w": w}[operand]
    keep = lambda region: lambda e, w: checkpoint(
        region, e, w, use_reentrant=False, determinism_check="none")
    score = lambda e: distance_batch(reference, e).sum()

    def descent(e, w):
        return (torch.autograd.grad(score(e), e)[0] * e).sum() + w.sin()

    def pair(first, second):
        return lambda e, w: first(e, w) + second(e, w)

    def row(out):
        return lambda c: torch.autograd.grad(out, wrt, c, retain_graph=True)[0]

    first, one = lambda e, w: score(e) + w, torch.tensor(1.0)
    expected = row(pair(first, descent)(e, w))(one)
    out = keep(pair(keep(first), keep(descent)))(e, w)
    if not HAS_NESTING_FIX:
        with pytest.raises(RuntimeError):
            torch.func.jvp(row(out), (one,), (one,))
        return
    actual = torch.func.jvp(row(out), (one,), (one,))[1]
    assert expected.any() and torch.allclose(actual, expected, rtol=1e-4, atol=1e-6)


# A score, further work and a nested checkpoint, all inside one outer checkpoint.
AROUND = {
    "score, then inner": lambda score, inner, e, w: score(e) * w.sin() + inner(e, w),
    "score, work, inner": lambda score, inner, e, w: inner(e * score(e), w),
    "work, inner, score": lambda score, inner, e, w: inner(e * w.sin(), w) + score(e),
}


@pytest.mark.parametrize("operand", ["e", "w"])
@pytest.mark.parametrize("check", ["none", "default"])
@pytest.mark.parametrize("layout", AROUND)
def test_a_score_around_a_nested_checkpoint_keeps_the_recorded_outcome(
    monkeypatch, layout, check, operand
):
    # The outer checkpoint stands alone, so its score uses the adjoints although
    # it holds another checkpoint. PyTorch gets some of these wrong under forward
    # mode, on 2.14 too. We must raise, or give the same gradient, as it does with
    # every operation recorded.
    reference, estimate = _random_pair((1, 1, 64))
    score = lambda e: distance_batch(reference, e).sum()

    def keep(region):
        return lambda *args: checkpoint(
            region, *args, use_reentrant=False, determinism_check=check)

    region = lambda e, w: AROUND[layout](score, keep(lambda v, w: v.square().sum() + w.sin()), e, w)

    def outcome():
        e, w = estimate.clone().requires_grad_(), torch.tensor(0.7, requires_grad=True)
        try:
            out = keep(region)(e, w)
            return _by_jacfwd(out, {"e": e, "w": w}[operand], torch.tensor([1.0]))
        except RuntimeError:
            return None

    calls = _count_adjoints(monkeypatch)
    actual = outcome()
    assert bool(calls) is (HAS_NESTING_FIX and check == "default")
    monkeypatch.setattr(_resonator, "_CHECKPOINT_ADJOINT", False)
    expected = outcome()
    assert (actual is None) == (expected is None)
    if expected is not None:
        assert torch.equal(actual, expected)


def _count_adjoints(monkeypatch):
    calls = []
    for node in (_resonator._CheckpointedResonate, _resonator._Resonate):
        apply = node.apply
        monkeypatch.setattr(node, "apply", lambda *args, f=apply: calls.append(1) or f(*args))
    return calls


def test_checkpoints_use_the_adjoint_exactly_with_the_nesting_fix(monkeypatch):
    # We compare versions here without the package's own check.
    assert _resonator._CHECKPOINT_ADJOINT is HAS_NESTING_FIX
    calls = _count_adjoints(monkeypatch)
    reference, estimate = _random_pair((1, 1, 64))
    e = estimate.requires_grad_()
    out = checkpoint(distance_batch, reference, e, use_reentrant=False)
    forward = len(calls)
    out.sum().backward()
    assert (forward > 0) == (len(calls) > forward) == HAS_NESTING_FIX
    # Without PyTorch's comparison of shapes we keep the recorded graph.
    calls.clear()
    checkpoint(
        distance_batch, reference, e, use_reentrant=False, determinism_check="none").sum().backward()
    assert not calls


def test_importing_the_package_loads_no_slow_torch_module():
    script = f"""
import sys
sys.path[:0] = {sys.path!r}
import torch
slow = {{"torch._dynamo", "torch.utils.checkpoint"}} - set(sys.modules)
import torchzimtohrli
assert not slow & set(sys.modules), slow
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize("version,expected", [
    ("2.4.0", False), ("2.11.0+cpu", False), ("2.12.0a0+gitabc1234", False),
    ("2.12.0.dev20260220+cpu", False), ("2.12.0rc1", False), ("2.12.0-custom", False),
    ("unknown", False), ("", False), ("2.12", False),
    ("2.12.0", True), ("2.12.0+cpu", True), ("2.12.1+cu128", True), ("2.12.0.post2", True),
    ("2.13.0a0+gitabc1234", True), ("2.16.0", True), ("3.0.0", True),
])
def test_only_versions_with_the_nesting_fix_use_the_adjoint(version, expected):
    assert _resonator._has_nesting_fix(version) is expected


def _keep(region, *args, saved=None):
    """Checkpoint a region. With a saved operation, use a selective policy."""
    options = {}
    if saved is not None:
        policy = lambda ctx, op, *_, **__: (
            checkpointing.CheckpointPolicy.MUST_SAVE if op is saved
            else checkpointing.CheckpointPolicy.PREFER_RECOMPUTE)
        options["context_fn"] = lambda: checkpointing.create_selective_checkpoint_contexts(policy)
    return checkpoint(
        region, *args, use_reentrant=False, **options)


# PyTorch refuses a gradient penalty when the policy saves mul or stack.
@selective_checkpoints
@pytest.mark.parametrize("op,penalty", [
    ("mul", False), ("stack", False), ("clone", False), ("clone", True)])
def test_selective_checkpoints_keep_the_recorded_graph(monkeypatch, op, penalty):
    # From 2.16, PyTorch refuses a policy that saves an operation under a hook
    # that it did not install, and it counts ours.
    saved = {"mul": torch.ops.aten.mul.Tensor, "stack": torch.ops.aten.stack.default,
             "clone": torch.ops.aten.clone.default}[op]
    calls = _count_adjoints(monkeypatch)
    reference, estimate = _random_pair((1, 1, 64))
    e, w = estimate.requires_grad_(), torch.tensor(0.2, requires_grad=True)
    score = _penalty if penalty else lambda a, e: distance_batch(a, e).sum()
    region = lambda e, w: score(reference, e) + w.sin()
    with warnings.catch_warnings():
        # PyTorch 2.14 and 2.15 warn about such a hook where 2.16 raises.
        warnings.simplefilter("error")
        actual = torch.autograd.grad(_keep(region, e, w, saved=saved), (e, w))
    assert not calls
    with monkeypatch.context() as patch:
        _recorded(patch)
        expected = torch.autograd.grad(region(e, w), (e, w))
    assert all(torch.equal(a, b) and b.any() for a, b in zip(actual, expected, strict=True))


@selective_checkpoints
@pytest.mark.parametrize("remembers", [True, False])
def test_a_checkpoint_inside_a_selective_one_remembers_its_path(monkeypatch, remembers):
    if not remembers:
        if not HAS_NESTING_FIX:
            pytest.skip("this PyTorch always keeps the recorded graph")
        # Decide again in each pass. The inner recomputation no longer sees the
        # outer checkpoint's dispatch mode, so it takes the other path.
        monkeypatch.setattr(_resonator, "_checkpoint_uses_adjoint",
                            lambda: torch._C._len_torch_dispatch_stack() == 0)
    reference, estimate = _random_pair((1, 1, 300))
    e, w = estimate.requires_grad_(), torch.tensor(0.2, requires_grad=True)
    region = lambda e, w: distance_batch(reference, e).sum() + w.sin()
    out = _keep(lambda e, w: _keep(region, e, w), e, w, saved=torch.ops.aten.sin.default)
    call = lambda: torch.autograd.grad(out, w)[0]
    if remembers:
        assert torch.equal(call(), w.detach().cos())
        return
    try:
        assert (call() - w.detach().cos()).abs() > 1e-2
    except RuntimeError:
        pass  # PyTorch noticed that the two passes differ.


def _redraws(change, region, pullback):
    """Gradients of a checkpoint whose second pass sees a changed estimate."""
    reference, estimate = _random_pair((1, 1, 300))
    e, seen = estimate.requires_grad_(), []

    def run(e):
        seen.append(torch.tensor(change(len(seen))))
        return region(reference, e * 0.5, seen[-1])

    out = checkpoint(run, e, use_reentrant=False)
    if pullback == "jacfwd":
        actual = _by_jacfwd(out, e, torch.ones(1))[0]
    else:
        actual = torch.autograd.grad(out, e)[0]
    return actual, [torch.autograd.grad(region(reference, e * 0.5, c), e)[0] for c in seen]


def _one_score(reference, estimate, change):
    return distance_batch(reference, estimate / (1 + change) + change * 0.01).sum()


def _two_scores(reference, estimate, change):
    first = _one_score(reference, estimate, change)
    return first + _one_score(reference, estimate * estimate, change) * first.detach()


def _penalized(reference, estimate, change):
    score = _one_score(reference, estimate, change)
    grad, = torch.autograd.grad(score, estimate, create_graph=True)
    return score + grad.square().sum()


@pytest.mark.skipif(not HAS_NESTING_FIX, reason="these versions keep the recorded graph")
@pytest.mark.parametrize("region", [_one_score, _two_scores, _penalized])
@pytest.mark.parametrize("size", [2**-22, 1e-3, 1.0], ids=["rounding", "half precision", "redraw"])
@pytest.mark.parametrize("pullback", ["reverse", "jacfwd"])
def test_a_changed_estimate_gives_the_recomputed_gradient(monkeypatch, region, size, pullback):
    # The recorded graph gives the gradient of the last pass. Match it, whether
    # an upstream operation rounded differently or drew another random number.
    if pullback == "jacfwd" and region is _penalized:
        pytest.skip("PyTorch does not support this")
    change = lambda i: float(size * i)
    actual, passes = _redraws(change, region, pullback)
    assert len(passes) > 1 and passes[-1].any()
    assert _error(actual, passes[-1]) < 1e-5
    if size == 1 and region is _one_score:
        # Keep the first pass's drive away from the checkpoint. We must notice.
        apply = _filterbank._UntapedFrameEnergy.apply

        def keep_first(*args):
            with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, lambda t: t):
                return apply(*args)

        monkeypatch.setattr(_filterbank._UntapedFrameEnergy, "apply", keep_first)
        mixed, passes = _redraws(change, region, pullback)
        assert min(_error(mixed, p) for p in passes) > 0.1


def _error(actual, expected):
    return float((actual - expected).norm() / expected.norm())


@pytest.mark.parametrize("context_fn", [None, pytest.param("selective", marks=selective_checkpoints)])
def test_both_passes_of_a_cuda_checkpoint_would_record(context_fn):
    # The kernels' check does not read the device, so we can run it without a GPU.
    # Meta tensors stand for any device other than the CPU.
    from torchzimtohrli import _cuda_fused

    chosen = []

    def region(x):
        cuda = torch.ones(1, 1, device="meta", requires_grad=True)
        adjoint = _resonator._adjoint_operands(cuda) is not None
        chosen.append((_cuda_fused.reverse_only(x), adjoint))
        return x.sin().square()

    x = torch.ones(3, requires_grad=True)
    region(x)
    assert chosen.pop()[0]
    save = lambda ctx, op, *args, **kwargs: checkpointing.CheckpointPolicy.PREFER_RECOMPUTE
    kwargs = {"context_fn": lambda: checkpointing.create_selective_checkpoint_contexts(save)} if context_fn else {}
    checkpoint(region, x, use_reentrant=False, **kwargs).sum().backward()
    assert chosen == [(False, False)] * 2


def test_forward_mode_transforms_and_saved_tensor_hooks_take_no_adjoint():
    from torchzimtohrli import _cuda_fused

    def routes(x):
        return _resonator._records_operations(x), _resonator._plain_reverse(x), _cuda_fused.reverse_only(x)

    x = torch.ones(3, requires_grad=True)
    assert routes(x) == (False, True, True)
    others = []
    with torch.autograd.forward_ad.dual_level():
        others.append(routes(torch.autograd.forward_ad.make_dual(x, torch.ones(3))))
    torch.func.grad(lambda y: others.append(routes(x)) or y.sum())(torch.ones(3))
    with torch.autograd.graph.save_on_cpu():
        others.append(routes(x))
    assert others == [(True, False, False)] * 3


def _graph_nodes(tensor):
    seen, todo = set(), [tensor.grad_fn]
    while todo:
        node = todo.pop()
        if node is not None and node not in seen:
            seen.add(node)
            todo.extend(edge for edge, _ in node.next_functions)
    return {type(node).__name__ for node in seen}


@pytest.mark.skipif(not HAS_NESTING_FIX, reason="this PyTorch keeps the recorded graph")
def test_a_checkpoint_records_no_tape():
    # The tape holds two tensors for every sample. A checkpoint exists to save
    # memory, so its front end saves the drive only.
    reference, estimate = _random_pair((1, 1, 2 * BLOCK))
    nodes = _graph_nodes(_checkpoint(distance_batch, reference, estimate.requires_grad_()))
    assert "_UntapedFrameEnergyBackward" in nodes and "_FrameEnergyBackward" not in nodes


@transforms_under_hooks
@pytest.mark.parametrize("samples", [1, 2, 5, 17, 40])
@pytest.mark.parametrize("batch,channels", [(1, 1), (2, 2)])
def test_short_checkpointed_scores_match_inside_vmap(monkeypatch, batch, channels, samples):
    reference, estimate = _random_pair((batch, channels, samples))
    e = estimate.requires_grad_()
    seeds = (torch.arange(2.0 * batch * channels) - 1.25).reshape(2, batch, channels)
    score = lambda e: distance_batch(reference, e, reduction="none")
    with monkeypatch.context() as patch:
        _recorded(patch)
        out = score(e)
        rows = [torch.autograd.grad(out, e, c, retain_graph=True)[0] for c in seeds]
    out = checkpoint(score, e, use_reentrant=False)
    assert torch.equal(_by_vmap(out, e, seeds), torch.stack(rows))


def _checkpoint(function, *args):
    return checkpoint(function, *args, use_reentrant=False)


def _under_user_hooks(function, e):
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
        return function(e)


# Each wraps the score in at least one checkpoint.
NESTINGS = {
    "one checkpoint": lambda f, e: _checkpoint(f, e),
    "nested checkpoints": lambda f, e: _checkpoint(lambda e: _checkpoint(f, e), e),
    "checkpoint inside user hooks": lambda f, e: _under_user_hooks(lambda e: _checkpoint(f, e), e),
    "user hooks inside a checkpoint": lambda f, e: _checkpoint(lambda e: _under_user_hooks(f, e), e),
}


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("nesting", NESTINGS)
def test_forward_and_recomputation_take_the_same_path(monkeypatch, nesting, early_stop):
    a, x = waveform_pair(BLOCK + 40)
    expected = _twice(a, x, None)[0]
    plain, choices = _resonator._plain_reverse, []

    def observed(*tensors):
        choices.append(plain(*tensors))
        return choices[-1]

    monkeypatch.setattr(_resonator, "_plain_reverse", observed)
    e = x.clone().requires_grad_()
    with set_checkpoint_early_stop(early_stop):
        d = NESTINGS[nesting](lambda e: distance(a, e), e)
        seen = len(choices)
        for retain in (True, False):
            before = len(choices)
            (grad,) = torch.autograd.grad(d, e, retain_graph=retain)
            assert torch.equal(grad, expected)
            # Each backward pass recomputes the score and chooses again, unless
            # the user's inner hooks kept its tensors from the checkpoint.
            assert (len(choices) > before) != (nesting == "user hooks inside a checkpoint")
        # Only a checkpoint that stands alone uses the adjoint.
        hidden = HAS_NESTING_FIX and nesting == "one checkpoint"
        assert seen and set(choices) == {hidden}
        if torch.__version__ < "2.5":
            return  # PyTorch 2.4 refuses torch.func inside a checkpoint.
        # A recomputation inside vmap must choose it too.
        d = NESTINGS["one checkpoint"](lambda e: distance(a, e), e)
        before = len(choices)
        rows = _by_vmap(d, e, torch.tensor([1.0, -2.0]))
        assert set(choices[before:]) == {HAS_NESTING_FIX}
        assert torch.equal(rows[0], expected)


@pytest.mark.parametrize("skipped", ["forward", "recomputation"])
def test_scores_without_gradients_may_differ_between_the_passes(monkeypatch, skipped):
    # Our metric makes such a call in its forward pass only. It saves nothing, so
    # we must not count it when we match the other calls by order.
    reference, estimate = _random_pair((1, 1, 300))
    short_reference, short = _random_pair((1, 1, 64))
    passes = []

    def region(e):
        passes.append(None)
        if (len(passes) == 1) == (skipped == "recomputation"):
            with torch.no_grad():
                distance_batch(short_reference, short)
        return distance_batch(reference, e).sum() + distance_batch(reference, e * 0.5).sum()

    def gradient(score):
        passes.clear()
        e = estimate.clone().requires_grad_()
        return torch.autograd.grad(score(e), e)[0]

    with monkeypatch.context() as patch:
        _recorded(patch)
        expected = gradient(region)
    actual = gradient(lambda e: _checkpoint(region, e))
    assert len(passes) == 2 and expected.any() and torch.equal(actual, expected)


# Each region goes through one checkpoint. We compare with the same checkpoint
# around the recorded graph, which is what PyTorch gives without our adjoints.


def _outcomes(monkeypatch, call):
    """The result of a call, then the result of the same call with every operation recorded."""
    actual = call()
    with monkeypatch.context() as patch:
        _recorded(patch)
        expected = call()
    return actual, expected


@pytest.mark.parametrize("extra", ["forward", "recomputation"])
def test_a_detached_score_in_one_pass_changes_nothing(monkeypatch, extra):
    # Gradient mode is on, but the call saves nothing.
    reference, estimate = _random_pair((1, 1, 300))

    def call():
        e, passes = estimate.clone().requires_grad_(), []

        def region(e):
            passes.append(None)
            if (len(passes) == 1) == (extra == "forward"):
                distance_batch(reference, estimate * 0.25)
            return distance_batch(reference, e).sum() + distance_batch(reference, e * 0.5).sum()

        return torch.autograd.grad(_checkpoint(region, e), e)[0]

    actual, expected = _outcomes(monkeypatch, call)
    assert expected.any() and torch.equal(actual, expected)


def test_overlapping_backward_passes_each_read_their_own_recomputation(monkeypatch):
    # Every pass sees another estimate, and a second backward pass runs from a
    # hook inside the first, after the first has recomputed.
    reference, estimate = _random_pair((1, 1, 300))

    def call():
        e, w = estimate.clone().requires_grad_(), torch.tensor(0.7, requires_grad=True)
        passes, inner, out = [], [], []

        def overlap(grad):
            if not inner:
                inner.append(None)
                inner[0] = torch.autograd.grad(out[0], e, retain_graph=True)[0]

        def region(e, w):
            passes.append(None)
            score = distance_batch(reference, e * (1 - 0.2 * len(passes))).sum()
            if len(passes) == 1:
                score.register_hook(overlap)
            return score * w

        out.append(checkpoint(region, e, w, use_reentrant=False))
        # The inner pass runs through the same graph, so the outer one must keep it.
        outer = torch.autograd.grad(out[0], e, retain_graph=True)[0]
        assert len(passes) == 3
        return torch.stack([outer, inner[0]])

    actual, expected = _outcomes(monkeypatch, call)
    assert not torch.equal(expected[0], expected[1])
    assert torch.equal(actual, expected)


def _jvp_then_reverse(row, e):
    tangent = torch.func.jvp(row, (torch.tensor(1.0),), (torch.tensor(1.0),))[1]
    return torch.autograd.grad(tangent.square().sum(), e)[0]


OVER_CREATE_GRAPH = {
    "jacfwd": lambda row, e: torch.func.jacfwd(row)(torch.tensor(1.0)),
    "jvp": lambda row, e: torch.func.jvp(row, (torch.tensor(1.0),), (torch.tensor(1.0),))[1],
    "vmap": lambda row, e: torch.func.vmap(row)(torch.tensor([1.0, -2.0])),
    "jvp, then reverse": _jvp_then_reverse,
}


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("wrap", [_checkpoint, lambda f, e: f(e)], ids=["checkpoint", "plain"])
@pytest.mark.parametrize("transform", OVER_CREATE_GRAPH)
def test_transforms_over_a_backward_that_records_its_graph(monkeypatch, transform, wrap, early_stop):
    # Under torch.func.jvp the operands that a node saved are constants, so the
    # node must not ask for the graph of a replay.
    reference, estimate = _random_pair((1, 1, 300))

    def call():
        e = estimate.clone().requires_grad_()
        with set_checkpoint_early_stop(early_stop):
            out = wrap(lambda e: distance_batch(reference, e).sum(), e)
        row = lambda c: torch.autograd.grad(out, e, c, create_graph=True)[0]
        return OVER_CREATE_GRAPH[transform](row, e).detach()

    if not HAS_NESTING_FIX and wrap is _checkpoint:
        pytest.skip("these versions keep the recorded graph")
    actual, expected = _outcomes(monkeypatch, call)
    assert expected.any() and torch.allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_only_wrappers_without_a_derivative_are_removed():
    # PyTorch refuses torch.func.grad inside a checkpoint today. Without its wrapper
    # the score would be a constant there, and the gradient silently zero.
    seen = []

    def look(x):
        seen.append(_resonator._without_wrappers(x) is x)
        return x.sum()

    x = torch.ones(3)
    torch.func.grad(look)(x)
    torch.func.jvp(look, (x,), (x,))
    torch.func.vmap(look)(x[None])
    assert seen == [True, True, True]

    def constant(c):
        # The transform wraps this, but it depends on nothing that is transformed.
        value = x.sin()
        assert _resonator._is_functorch_wrapped(value)
        assert not _resonator._is_functorch_wrapped(_resonator._without_wrappers(value))
        return c

    torch.func.jvp(constant, (x[0],), (x[0],))


@pytest.mark.parametrize("size", [1e-3, 0.3])
def test_a_gradient_penalty_over_a_changed_estimate_matches(monkeypatch, size):
    reference, estimate = _random_pair((1, 1, 300))

    def call():
        e, passes = estimate.clone().requires_grad_(), []

        def region(e):
            passes.append(None)
            return _penalty(reference, e * (1 - size * (len(passes) - 1)))

        gradient, = torch.autograd.grad(_checkpoint(region, e), e)
        return gradient, len(passes)

    # Every pass changes the estimate, so an extra recomputation would mix two of them.
    (actual, passes), (expected, recorded_passes) = _outcomes(monkeypatch, call)
    assert passes == recorded_passes == 3
    # Second derivatives sum in another order, so compare as for the Hessian product.
    assert expected.any() and _error(actual, expected) < 1e-5


def _inner_jvp(score, e):
    return torch.func.jvp(score, (e,), (torch.ones_like(e),))[1] + score(e)


def _inner_dual(score, e):
    with forward_ad.dual_level():
        dual = score(forward_ad.make_dual(e, torch.ones_like(e)))
        return forward_ad.unpack_dual(dual).tangent + score(e)


def _inner_vmap(score, e):
    return torch.func.vmap(lambda c: c * score(e))(torch.tensor([1.0, 0.5])).sum()


# Each takes the score of one estimate, the estimate and a weight.
CROSS = {
    "two scores": lambda score, e, w: score(e) + score(e * w.sin()) * w,
    "detached first": lambda score, e, w: score(e.detach() * 0.7) * w + score(e) * w.sin(),
    "penalty": lambda score, e, w: (
        torch.autograd.grad(score(e), e, create_graph=True)[0].square().sum() * w.cos()),
    "inner jvp": lambda score, e, w: _inner_jvp(score, e) * w,
    "inner dual": lambda score, e, w: _inner_dual(score, e) * w,
    "inner vmap": lambda score, e, w: _inner_vmap(score, e) * w + w.sin(),
    "own leaf": lambda score, e, w: score(e * w + 0.01 * _slope(score, e).sign()),
    # Two levels of the transform need this gradient, so PyTorch saves twice and refuses.
    "own leaf and operand": lambda score, e, w: (_slope_at_zero(score, e) * e).sum() * w,
}


def _rows(transform):
    def pull(out, inputs):
        return transform(lambda c: torch.autograd.grad(out, inputs, c, retain_graph=True))

    return pull


def _twice_backward(out, inputs):
    first = torch.autograd.grad(out, inputs, retain_graph=True)
    return first + torch.autograd.grad(out, inputs)


def _second_order(out, inputs):
    first = torch.autograd.grad(out, inputs, create_graph=True)
    return torch.autograd.grad(sum(g.square().sum() for g in first), inputs)


def _jacfwd_second_order(out, inputs):
    first = torch.autograd.grad(out, inputs, create_graph=True)
    total = sum(g.sum() for g in first)
    return torch.func.jacfwd(
        lambda c: torch.autograd.grad(total, inputs, c, retain_graph=True))(torch.tensor(1.0))


PULLBACKS = {
    "backward twice": _twice_backward,
    "vmap": _rows(lambda row: torch.func.vmap(row)(torch.tensor([1.0, -2.0]))),
    "jvp": _rows(lambda row: torch.func.jvp(row, (torch.tensor(1.0),), (torch.tensor(1.0),))[1]),
    "jacfwd": _rows(lambda row: torch.func.jacfwd(row)(torch.tensor(1.0))),
    "second order": _second_order,
    "jacfwd of second order": _jacfwd_second_order,
    "jvp of create_graph": lambda out, inputs: torch.func.jvp(
        lambda c: torch.autograd.grad(out, inputs, c, create_graph=True),
        (torch.tensor(1.0),), (torch.tensor(1.0),))[1],
}


@pytest.mark.parametrize("changes", [False, True], ids=["same estimate", "changed estimate"])
@pytest.mark.parametrize("check", ["default", "none"])
@pytest.mark.parametrize("pullback", PULLBACKS)
@pytest.mark.parametrize("region", CROSS)
def test_a_checkpoint_has_the_outcome_of_the_recorded_graph(
        monkeypatch, region, pullback, check, changes):
    # The same error, or the same values.
    reference, estimate = _random_pair((1, 1, 64))
    score = lambda e: distance_batch(reference, e).sum()

    def call():
        e, w = estimate.clone().requires_grad_(), torch.tensor(0.7, requires_grad=True)
        passes = []

        def run(e, w):
            passes.append(None)
            scale = 1 - 0.3 * (len(passes) - 1) if changes else 1
            return CROSS[region](score, e * scale, w)

        try:
            out = checkpoint(run, e, w, use_reentrant=False, determinism_check=check)
            return [t.detach() for t in PULLBACKS[pullback](out, (e, w))]
        except RuntimeError as error:
            return type(error)

    actual, expected = _outcomes(monkeypatch, call)
    if isinstance(expected, list):
        assert isinstance(actual, list), actual
        assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-9)
                   for a, b in zip(actual, expected, strict=True))
    else:
        assert actual == expected


def test_disabled_hooks_do_not_disable_the_adjoint(monkeypatch):
    a, x = waveform_pair(BLOCK + 40)
    with torch.autograd.graph.disable_saved_tensors_hooks("hooks are disabled"):
        assert not _resonator._saved_tensors_hooks_active()
        fast, recorded = _both(monkeypatch, lambda: _twice(a, x, None)[0])
        assert torch.equal(fast, recorded)
        # The check restores the caller's setting and message.
        with pytest.raises(RuntimeError, match="hooks are disabled"):
            _checkpoint(lambda e: distance(a, e), x.clone().requires_grad_())


def test_checkpointed_forward_inside_vmap_matches(monkeypatch):
    a, x = waveform_pair(BLOCK + 40)

    def gradient(score):
        e = x.clone().requires_grad_()
        rows = torch.func.vmap(lambda c: c * score(e))(torch.tensor([1.0, -2.0]))
        return torch.autograd.grad(rows.sum(), e)[0]

    def checkpointed(check):
        return gradient(lambda e: checkpoint(
            lambda e: distance(a, e), e, use_reentrant=False, determinism_check=check))

    with monkeypatch.context() as patch:
        _recorded(patch)
        expected = gradient(lambda e: distance(a, e))
        try:
            checkpointed("default")
        except RuntimeError as error:
            if "_NoopSaveInputs" not in str(error):
                raise
            pytest.skip("this PyTorch cannot run a checkpoint inside vmap")
    assert expected.any()
    for check in ("default", "none"):
        assert torch.equal(checkpointed(check), expected)


def test_cuda_adjoint_hands_the_kernel_resolved_cotangents(monkeypatch):
    # A kernel reads memory, so a lazy negation mark would flip the sign. This
    # checks the arguments on CPU. tests/test_cuda_gradient.py runs the kernels.
    seen = []

    def bank_adjoint(*, args, **launch):
        seen.append(args[1])
        args[2].zero_()

    def resonate_adjoint(*, args, **launch):
        args[1].zero_()

    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(
        _cuda_fused, "_kernels", lambda device, **kind: (resonate_adjoint, bank_adjoint)
    )
    cotangent = torch.arange(1.0, 257.0).reshape(2, 1, 128)
    negated = torch._neg_view(cotangent)
    assert negated.is_neg() and negated.is_contiguous()
    _cuda_fused._frontend_adjoint(torch.zeros(2, 4), torch.zeros(2, 4), negated)
    (energy,) = seen
    assert not energy.is_neg() and torch.equal(energy, -cotangent)
