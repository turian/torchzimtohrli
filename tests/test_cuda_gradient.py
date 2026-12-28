"""Compare the CUDA gradient kernels with the graph that PyTorch records.

backend="torch" still records every operation on the same GPU, so it is the
reference. Scores must agree bitwise. Gradients sum in a different order, so
they must meet the repository's device budget and a relative error of 1e-5.
Each mistake planted in the kernel source must break that bound.
"""

import math

import pytest
import torch
from torch.utils.checkpoint import CheckpointError, checkpoint

from torchzimtohrli import _api, _cuda_fused, _nsim
from torchzimtohrli._api import _diagnose
from torchzimtohrli.functional import zimtohrli

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
RELATIVE = 1e-5
SHORT = 604


def _signals(samples):
    t = torch.arange(samples) / 48_000
    noise = torch.rand(samples, generator=torch.Generator().manual_seed(samples)) * 2 - 1
    impulse = torch.zeros(samples)
    impulse[samples // 2] = 1
    square = torch.where(torch.arange(samples) % 48 < 24, 1.0, -1.0)
    tone = 0.5 * torch.sin(math.tau * 440 * t)
    return torch.stack((noise, noise * 1e-4, tone, impulse, square)).cuda()


def _pair(samples):
    signals = _signals(samples)
    return signals, signals.flip(0) / 2 + signals / 4


@pytest.fixture
def adjoints(monkeypatch):
    """Count the backward passes that the kernels run."""
    calls, adjoint = [], _cuda_fused._frontend_adjoint
    monkeypatch.setattr(
        _cuda_fused, "_frontend_adjoint", lambda *args: calls.append(1) or adjoint(*args)
    )
    return calls


def _score(preds, target, backend="auto"):
    p, t = preds.clone().requires_grad_(), target.clone().requires_grad_()
    scores = zimtohrli(p, t, backend=backend)
    return scores.detach(), *torch.autograd.grad(scores.sum(), (p, t))


def _error(actual, expected):
    """Largest relative error of any waveform's gradient."""
    scale = expected.flatten(1).norm(dim=1)
    gap = (actual - expected).flatten(1).norm(dim=1)
    assert torch.equal(actual[scale == 0], expected[scale == 0])
    return float((gap / scale.clamp_min(1e-30)).max())


@pytest.mark.parametrize("samples", [256, 563, 564, 565, 1128, 1700, 4512, 4513])
def test_scores_and_gradients_match_the_recorded_graph(adjoints, record_property, samples):
    # The recorded graph accepts at most 16,384 samples in one call.
    pair = [x[: 16_384 // samples] for x in _pair(samples)]
    actual = _score(*pair)
    assert len(adjoints) == 1
    expected = _score(*pair, backend="torch")
    assert len(adjoints) == 1
    assert torch.equal(actual[0], expected[0])
    for a, e in zip(actual[1:], expected[1:], strict=True):
        assert e.any() and torch.isfinite(a).all()
        print(f"CUDA_GRADIENT samples={samples} relative={_error(a, e):.2e}")
        assert _error(a, e) < RELATIVE
        torch.testing.assert_close(a, e, atol=1e-6, rtol=1e-5)


def test_silence_has_a_zero_gradient(adjoints):
    silence = torch.zeros(2, SHORT, device="cuda")
    _, p, t = _score(silence, silence)
    assert len(adjoints) == 1 and not p.any() and not t.any()


def test_cotangents_of_both_outputs_reach_the_waveform(adjoints):
    # The score uses only the energy, so no public call checks the drive's cotangent.
    pcm = _signals(SHORT)[:4].requires_grad_()  # The kernels take waveforms in pairs.
    drive = _cuda_fused._resonator.drive(pcm)
    recorded = drive, _cuda_fused._filterbank.frame_energy(drive)
    generator = torch.Generator().manual_seed(456)
    cotangents = [torch.randn(x.shape, generator=generator).cuda() for x in recorded]
    parts = [torch.autograd.grad(x, pcm, c, retain_graph=True)[0]
             for x, c in zip(recorded, cotangents, strict=True)]
    # The energy's part is over 1e8 times larger and would hide the drive's, so give both the same size.
    scale = parts[0].norm(dim=1) / parts[1].norm(dim=1)
    cotangents[1] *= scale[:, None, None]
    (expected,) = torch.autograd.grad(recorded, pcm, cotangents)

    def error(*cotangents):
        outputs = _cuda_fused.differentiable_frontend(pcm)
        return _error(torch.autograd.grad(outputs, pcm, cotangents)[0], expected)

    assert error(*cotangents) < RELATIVE and len(adjoints) == 1
    for dropped in range(2):
        assert error(*(c * (i != dropped) for i, c in enumerate(cotangents))) > 0.1


def test_a_negated_energy_cotangent_keeps_its_sign(adjoints):
    pcm = _signals(SHORT)[:4].requires_grad_()
    energy = _cuda_fused._filterbank.frame_energy(_cuda_fused._resonator.drive(pcm))
    cotangent = torch.rand(energy.shape, generator=torch.Generator().manual_seed(459)).cuda()
    negated = torch._neg_view(cotangent)
    assert negated.is_neg()
    (expected,) = torch.autograd.grad(energy, pcm, negated)
    outputs = _cuda_fused.differentiable_frontend(pcm)
    # The drive takes no cotangent here, so only the energy's part is compared.
    (actual,) = torch.autograd.grad(outputs[1], pcm, negated)
    assert len(adjoints) == 1
    assert _error(actual, expected) < RELATIVE


def test_a_lane_does_not_depend_on_its_batch(adjoints):
    preds, target = _pair(SHORT)
    _, together, _ = _score(preds, target)
    alone = torch.cat([_score(p[None], t[None])[1] for p, t in zip(preds, target, strict=True)])
    assert len(adjoints) == 6 and torch.equal(together, alone)


@pytest.mark.parametrize("options", [{"create_graph": True}, {"is_grads_batched": True}], ids=str)
def test_long_recorded_backward_is_refused(adjoints, options):
    # Only the backward knows about these, and recording a long clip takes minutes.
    preds = torch.zeros(16_385, device="cuda", requires_grad=True)
    score = zimtohrli(preds, torch.zeros(16_385, device="cuda"))
    seeds = torch.ones(2, device="cuda") if "is_grads_batched" in options else None
    with pytest.raises(ValueError, match=r"autograd requires B\*C\*T <= 16384 when PyTorch"):
        torch.autograd.grad(score, preds, seeds, retain_graph=True, **options)
    assert not adjoints
    (gradient,) = torch.autograd.grad(score, preds)
    assert len(adjoints) == 1 and torch.isfinite(gradient).all()


def _decaying_noise():
    # Different decays make both paths revisit frames. Two visits add the same way
    # in either order, so only a frame with three or more can vary.
    t = torch.arange(16_384) / 48_000
    noise = torch.rand((2, 16_384), generator=torch.Generator().manual_seed(1)) * 2 - 1
    return (noise * torch.exp(-t * torch.tensor([[20.0], [60.0]])))[:, None].cuda()


def test_repeated_gradients_have_the_same_bits(monkeypatch):
    target, preds = _decaying_noise()
    trace = _diagnose(target[None], preds[None])
    path = trace.paths[0, : trace.lengths[0]]
    visits = [int(side.bincount().max()) for side in path.T]
    print(f"CUDA_GRADIENT visits={visits}")
    assert max(visits) >= 3

    def distinct():
        results = [torch.cat([x.flatten() for x in _score(preds, target)]) for _ in range(16)]
        return len({tuple(x.view(torch.int32).tolist()) for x in results})

    assert not torch.are_deterministic_algorithms_enabled()
    assert distinct() == 1
    # PyTorch's gather is the control. Whether it varies depends on the GPU, so we only report it.
    with monkeypatch.context() as patch:
        patch.setattr(_nsim, "_take_frames", lambda values, index, *, fused: values.gather(
            1, index.expand(-1, -1, values.size(2))))
        print(f"CUDA_GRADIENT distinct results with gather={distinct()}")


def test_repeated_frames_add_in_path_order():
    lanes, frames, steps, bins = 2, 9, 40, 128
    generator = torch.Generator().manual_seed(2)
    index = torch.randint(0, frames - 1, (lanes, steps, 1), generator=generator)  # Unsorted; one frame unused.
    scale = torch.randint(-6, 17, (lanes, steps, bins), generator=generator)
    grad = torch.ldexp(torch.rand((lanes, steps, bins), generator=generator) - 0.5, scale)
    expected = torch.zeros(lanes, frames, bins)
    for lane in range(lanes):
        for step in range(steps):
            expected[lane, index[lane, step, 0]] += grad[lane, step]
    values = torch.rand((lanes, frames, bins), generator=generator).cuda().requires_grad_()
    for cotangent in (grad.cuda(), torch._neg_view(-grad.cuda())):
        taken = _nsim._take_frames(values, index.cuda(), fused=True)
        assert type(taken.grad_fn).__name__ == "_TakeFramesBackward"
        assert torch.equal(torch.autograd.grad(taken, values, cotangent)[0].cpu(), expected)


MISTAKES = {
    "resonator carry dropped": ("_RESONATE_ADJOINT", "x = m0 * adjoint;", "x = 0;"),
    "overlap into the next frame dropped": ("_BANK_ADJOINT", " + complement[t] * next", ""),
    "partial frame loses its complement": ("_BANK_ADJOINT", "count < 564 ? current : 0.0f", "0.0f"),
    "decay missing from one accumulator": ("_BANK_ADJOINT", "r2 *= a;", ""),
    "phase components reversed": ("_BANK_ADJOINT", "r1 * v.x + i1 * v.y", "r1 * v.y + i1 * v.x"),
    "frame start not normalized": ("_BANK_ADJOINT", "s.re *= scale;", ""),
    "half the bands left out": ("_BANK_ADJOINT", "int half = 64", "int half = 32"),
}


@pytest.mark.parametrize("mistake", MISTAKES)
def test_each_planted_mistake_breaks_the_bound(monkeypatch, mistake):
    pair = _pair(564 + 400)
    expected = _score(*pair, backend="torch")
    assert _error(_score(*pair)[1], expected[1]) < RELATIVE
    name, correct, wrong = MISTAKES[mistake]
    source = getattr(_cuda_fused, name)
    assert source.count(correct) == 1
    with monkeypatch.context() as patch:
        patch.setattr(_cuda_fused, name, source.replace(correct, wrong))
        patch.setattr(_cuda_fused, "_kernel_cache", {})
        broken = _score(*pair)
    assert torch.equal(broken[0], expected[0])
    assert _error(broken[1], expected[1]) > RELATIVE


def test_forward_looking_taps_break_the_bound(monkeypatch):
    pair = _pair(SHORT)
    expected = _score(*pair, backend="torch")
    dot = _cuda_fused._resonator._dot32
    monkeypatch.setattr(
        _cuda_fused._resonator, "_dot32", lambda windows, taps: dot(windows, taps.flip(0))
    )
    assert _error(_score(*pair)[1], expected[1]) > 10 * RELATIVE


def _inputs():
    preds, target = (x[:1] for x in _pair(SHORT))
    v = torch.where(torch.arange(SHORT, device="cuda") % 3 == 0, 1.0, -1.0)[None]
    return preds, target, v


def _twice(score, x, v):
    x = x.clone().requires_grad_()
    d = score(x)
    return [torch.autograd.grad(d.sum(), x, retain_graph=True)[0] for _ in range(2)]


def _hessian_product(score, x, v):
    x = x.clone().requires_grad_()
    (g,) = torch.autograd.grad(score(x).sum(), x, create_graph=True)
    return g.detach(), torch.autograd.grad((g * v).sum(), x)[0]


def _batched_cotangents(score, x, v):
    x = x.clone().requires_grad_()
    seeds = torch.tensor([[1.0], [-2.0]], device="cuda")
    return [g.squeeze(1) for g in torch.autograd.grad(score(x), x, seeds, is_grads_batched=True)]


def _vmap_over_backward(score, x, v):
    x = x.clone().requires_grad_()
    d = score(x)
    seeds = torch.tensor([[1.0], [-2.0]], device="cuda")
    return [torch.func.vmap(lambda c: torch.autograd.grad(d, x, c)[0])(seeds)]


def _dual_cotangent(score, x, v):
    x = x.clone().requires_grad_()
    d = score(x)
    with torch.autograd.forward_ad.dual_level():
        seed = torch.autograd.forward_ad.make_dual(torch.ones_like(d), 3 * torch.ones_like(d))
        return tuple(torch.autograd.forward_ad.unpack_dual(torch.autograd.grad(d, x, seed)[0]))


def _forward_mode(score, x, v):
    return [t[None] for t in torch.func.jvp(score, (x,), (v,))]


def _forward_over_reverse(score, x, v):
    return torch.func.jvp(torch.func.grad(lambda x: score(x).sum()), (x,), (v,))


def _checkpointed(score, x, v):
    x = x.clone().requires_grad_()
    return torch.autograd.grad(checkpoint(score, x, use_reentrant=False).sum(), x)


def _checkpointed_inside_vmap(score, x, v):
    x = x.clone().requires_grad_()
    w = torch.tensor(0.5, device="cuda", requires_grad=True)
    region = lambda x, w: score(x).sum() + w.sin()
    out = checkpoint(region, x, w, use_reentrant=False, determinism_check="none")
    seeds = torch.tensor([1.0, -2.0], device="cuda")
    return [torch.func.vmap(lambda c: torch.autograd.grad(out, w, c)[0])(seeds)[None]]


def _reentrant(score, x, v):
    x = x.clone().requires_grad_()
    checkpoint(score, x, use_reentrant=True).sum().backward()
    return (x.grad,)


def _offloaded(score, x, v):
    x = x.clone().requires_grad_()
    with torch.autograd.graph.save_on_cpu():
        d = score(x)
    return torch.autograd.grad(d.sum(), x)


def _autocast(dtype):
    def run(score, x, v):
        x = x.clone().requires_grad_()
        with torch.autocast("cuda", dtype=dtype):
            d = score(x)
            assert d.dtype == torch.float32
        return torch.autograd.grad(d.sum(), x)
    return run


def _scaled_loss(score, x, v):
    x = x.clone().requires_grad_()
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    with torch.autocast("cuda", dtype=torch.float16):
        d = score(x).sum()
    scaler.scale(d).backward()
    return (x.grad / 1024,)


def _compiled(score, x, v):
    x = x.clone().requires_grad_()
    compiled = torch.compile(lambda x: score(x * 0.5).sum() * 2, backend="aot_eager")
    return torch.autograd.grad(compiled(x), x)


@pytest.mark.parametrize("transform,kernels", [
    (_twice, 2), (_reentrant, 1), (_autocast(torch.float16), 1), (_autocast(torch.bfloat16), 1),
    (_scaled_loss, 1), (_compiled, 1),
    # The inner pass records its operations. The outer one crosses the node once.
    (_hessian_product, 1),
    # The kernels cannot track these, so they keep the recorded operations.
    (_batched_cotangents, 0), (_vmap_over_backward, 0), (_dual_cotangent, 0), (_forward_mode, 0),
    (_forward_over_reverse, 0), (_checkpointed, 0), (_checkpointed_inside_vmap, 0), (_offloaded, 0),
], ids=lambda x: getattr(x, "__qualname__", str(x)).split(".")[0])
def test_other_uses_match_and_take_the_expected_path(adjoints, transform, kernels):
    preds, target, v = _inputs()
    actual = transform(lambda x: zimtohrli(x, target), preds, v)
    assert len(adjoints) == kernels
    expected = transform(lambda x: zimtohrli(x, target, backend="torch"), preds, v)
    assert len(adjoints) == kernels
    for a, e in zip(actual, expected, strict=True):
        assert e.any()
        print(f"CUDA_GRADIENT {transform.__qualname__} relative={_error(a, e):.2e}")
        assert _error(a, e) < RELATIVE


@pytest.mark.skipif(torch.__version__ < "2.12", reason="we compare the two passes from PyTorch 2.12")
def test_an_extra_score_in_a_recomputation_is_refused(monkeypatch):
    # An extra score first saves the two filters. The later terms have the same shapes.
    preds, target, _ = _inputs()
    x = preds.clone().requires_grad_()
    tails = [torch.linspace(0, 3, 32, device="cuda").requires_grad_() for _ in range(2)]

    def gradients():
        passes = []

        def region(x, *tails):
            passes.append(None)
            out = zimtohrli(x, target).sum()
            if len(passes) > 1:
                zimtohrli(x, target)
            return out + sum(tail.sin().sum() for tail in tails)

        return torch.autograd.grad(checkpoint(region, x, *tails, use_reentrant=False), tails)

    with pytest.raises(CheckpointError, match="in another way than its forward pass"):
        gradients()
    monkeypatch.setattr(_api, "_refuse_extra_score", lambda waveforms: None)
    assert all(_error(wrong[None], tail.detach().cos()[None]) > 0.1 for wrong, tail in zip(gradients(), tails))


def _constant_pair():
    # The shortest clip whose score without gradients uses the kernels.
    return [x[:1, :4096] for x in _pair(4096)]


_ONE = torch.ones(())
_TRANSFORMS = {
    "grad": lambda f, x: torch.func.grad(f)(x),
    "vjp": lambda f, x: torch.func.vjp(f, x)[1](_ONE.to(x))[0],
    "jvp": lambda f, x: torch.func.jvp(f, (x,), (_ONE.to(x),))[1],
    "jacrev": lambda f, x: torch.func.jacrev(f)(x),
    "jacfwd": lambda f, x: torch.func.jacfwd(f)(x),
    "hessian": lambda f, x: torch.func.hessian(lambda y: f(y) * y / 2)(x),
    "vmap": lambda f, x: torch.func.vmap(f)(x[None])[0],
}


@pytest.mark.parametrize("transform", _TRANSFORMS)
def test_scores_of_plain_tensors_work_inside_transforms(transform):
    # These transforms wrap our intermediate tensors, which then have no memory for a kernel.
    preds, target = _constant_pair()
    expected = zimtohrli(preds, target)[0]
    assert expected > 0
    actual = _TRANSFORMS[transform](lambda y: y * zimtohrli(preds, target)[0], _ONE.cuda())
    assert torch.equal(actual, expected)


def test_an_inner_transform_keeps_the_outer_gradient():
    # The inner transform hides that the score depends on x, so a kernel would drop its gradient.
    preds, target = _constant_pair()
    expected = _score(preds, target, backend="torch")[1]
    assert expected.any()

    def inner(x):
        return torch.func.grad(lambda y: y * zimtohrli(x, target)[0])(_ONE.cuda())

    leaf = preds.clone().requires_grad_()
    for actual in (torch.func.grad(inner)(preds), torch.autograd.grad(inner(leaf), leaf)[0]):
        assert _error(actual, expected) < RELATIVE


def test_explicit_kernels_are_refused_inside_a_transform():
    preds, target = _constant_pair()
    with pytest.raises(RuntimeError, match="torch.func transforms; use backend='auto'"):
        torch.func.grad(lambda y: y * zimtohrli(preds, target, backend="cuda_fused")[0])(_ONE.cuda())


def test_similarity_of_no_lanes_has_an_empty_gradient():
    features = torch.zeros(0, 9, 128, device="cuda", requires_grad=True)
    paths = torch.zeros(0, 9, 2, dtype=torch.long, device="cuda")
    score = _nsim.nsim(features, features, paths, paths[:, 0, 0], fused=True)
    (gradient,) = torch.autograd.grad(score.sum(), features)
    assert gradient.shape == features.shape


def test_gradients_run_on_the_callers_stream():
    # Delayed copies feed the inputs. Work on another stream would read zeros.
    source, target = _pair(SHORT)
    expected = _score(source, target)
    late_preds, late_target = torch.zeros_like(source), torch.zeros_like(target)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(200_000_000)
        late_preds.copy_(source)
        late_target.copy_(target)
        actual = _score(late_preds, late_target)
        # Reuse freed memory at once, as a training loop would.
        for a in actual:
            torch.full_like(a, float("nan"))
    stream.synchronize()
    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))


def test_explicit_backends_keep_their_contracts(adjoints):
    preds, target, _ = _inputs()
    with pytest.raises(RuntimeError, match="cannot track gradients"):
        zimtohrli(preds.clone().requires_grad_(), target, backend="cuda_fused")
    _score(preds, target, backend="torch")
    assert not adjoints


def test_a_kernel_that_cannot_load_falls_back(monkeypatch, adjoints):
    preds, target, _ = _inputs()
    expected = _score(preds, target, backend="torch")
    compile_kernels = _cuda_fused._compile_kernels

    def refuse(device, *, walk=False, gradient=False):
        if gradient:
            raise _cuda_fused._KernelLoadError("planted load failure")
        return compile_kernels(device, walk=walk)

    monkeypatch.delenv(_cuda_fused._STRICT_ENV, raising=False)
    _cuda_fused._kernels.cache_clear()
    monkeypatch.setattr(_cuda_fused, "_compile_kernels", refuse)
    try:
        with pytest.warns(UserWarning, match="planted load failure"):
            actual = _score(preds, target)
    finally:
        monkeypatch.undo()
        _cuda_fused.available.cache_clear()
        _cuda_fused._kernels.cache_clear()
    assert not adjoints and all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))
