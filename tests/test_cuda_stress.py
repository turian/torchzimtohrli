"""CUDA stress battery for https://github.com/turian/torchzimtohrli/issues/229.

Each check prints one ``CUDA_STRESS`` JSON line with ``-s``. CPU CI skips the
file. ``TORCHZIMTOHRLI_STRESS_DEVICE=cpu`` runs the device-neutral checks on
CPU as a dry run of the battery. See docs/cuda-alignment.md for the launcher.
"""

import gc
import importlib.util
import json
import os
import subprocess
import sys
import warnings
from contextlib import contextmanager, nullcontext
from functools import cache

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from test_ambient_state import _deterministic
from test_cuda import _decisions
from test_gradient_identities import _hvp_residual, _signs
from test_gradient_direction import _advanced_noise, _clipped_tone, _sign_step, chirp, noise, tones
from tools.probe_gradients import waveform_pair
from torchzimtohrli import _alignment, _api, _cuda_fused
from torchzimtohrli._api import distance, distance_batch
from torchzimtohrli._api import _diagnose, _score
from torchzimtohrli._inputs import prepare_pair
from torchzimtohrli.functional import zimtohrli, zimtohrli_details

DEVICE = os.environ.get("TORCHZIMTOHRLI_STRESS_DEVICE", "cuda")
FUSED = DEVICE == "cuda"
HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
pytestmark = pytest.mark.skipif(
    FUSED and not torch.cuda.is_available(), reason="CUDA unavailable, the battery is unmeasured"
)
fused_only = pytest.mark.skipif(not FUSED, reason="the fused kernels need CUDA")
requires_metrics = pytest.mark.skipif(not HAS_TORCHMETRICS, reason="requires torchzimtohrli[metrics]")
ATOL = 1e-4  # test_cuda._DISTANCE_ATOL, the existing development threshold.
N = 4096
ROUTE = "https://github.com/turian/torchzimtohrli/issues/216"


def _emit(check, **fields):
    print("CUDA_STRESS " + json.dumps({"check": check, "device": DEVICE, **fields}, default=str, allow_nan=False))


def _bits(x):
    return x.detach().float().contiguous().view(torch.int32).flatten().cpu()


@contextmanager
def _watch():
    """Count fused front-end and walk launches that actually execute."""
    seen = {"frontend": 0, "walk": 0}
    frontend, walk = _cuda_fused.frontend, _alignment._cuda_walk

    def count(name, function):
        def wrapped(*args, **kwargs):
            seen[name] += 1
            return function(*args, **kwargs)
        return wrapped

    _cuda_fused.frontend = count("frontend", frontend)
    _alignment._cuda_walk = count("walk", walk)
    try:
        yield seen
    finally:
        _cuda_fused.frontend, _alignment._cuda_walk = frontend, walk


@contextmanager
def _watch_adjoints():
    """Count the backward passes that the gradient kernels run."""
    calls, adjoint = [], _cuda_fused._frontend_adjoint
    _cuda_fused._frontend_adjoint = lambda *args: calls.append(1) or adjoint(*args)
    try:
        yield calls
    finally:
        _cuda_fused._frontend_adjoint = adjoint


@contextmanager
def _capture_nsim_routes():
    """Capture the exact alignment routes consumed by NSIM during a live public call."""
    routes = []
    real_nsim = _api.nsim

    def observe_nsim(a, b, paths, lengths, *args, **kwargs):
        n = int(lengths[0])
        routes.append(paths[0, :n].detach().cpu().tolist())
        return real_nsim(a, b, paths, lengths, *args, **kwargs)

    _api.nsim = observe_nsim
    try:
        yield routes
    finally:
        _api.nsim = real_nsim


@cache
@torch.enable_grad()  # The first caller may hold no_grad; the step needs a gradient.
def _fixtures():
    """Mono stress pairs of 4,096 samples, built on CPU from seeds."""
    t = torch.arange(N)
    silence = torch.zeros(N)
    impulse = torch.zeros(N)
    impulse[0] = 1  # The transient behind issue 208; the tail decays through subnormals.
    late = torch.zeros(N)
    late[700] = 1
    square = (1 - 2 * (t % 2)).float()
    reference, clipped, _, g = _clipped_tone()
    stepped, _ = _sign_step(clipped, g, 1e-5)
    r = noise()
    repeated = torch.cat((r[:1128], r[564:1128], r[1128 : N - 564]))
    short = torch.cat((chirp()[:3000], torch.zeros(N - 3000)))
    return {
        "silence": (silence, silence),
        "silent-estimate": (tones(), silence),
        "dc-full-scale": (torch.ones(N), 0.5 * torch.ones(N)),
        "nyquist-square": (square, 0.5 * square),
        "impulse-moved": (impulse, late),
        "subnormal-tail": (impulse, 0.5 * impulse),
        "route-216": (reference, clipped),
        "route-216-step": (reference, stepped),
        "dead-tail-217": _advanced_noise(1.0),
        "repeated-frames": (r, repeated),
        "unequal-content": (chirp(), short),
        "full-scale-noise": ((3 * r).clamp(-1, 1), r),
    }


def _stack():
    names = list(_fixtures())
    pairs = [_fixtures()[k] for k in names]
    reference = torch.stack([a for a, _ in pairs])[:, None]
    estimate = torch.stack([b for _, b in pairs])[:, None]
    return names, reference, estimate


def _subnormals(x):
    return int(((x != 0) & (x.abs() < torch.finfo(torch.float32).smallest_normal)).sum())


def _parity(check, names, reference, estimate):
    """Return the fixtures whose decisions differ or whose distance gap exceeds ATOL."""
    cpu = _diagnose(reference, estimate)
    with _watch() as seen:
        dev = _diagnose(reference.to(DEVICE), estimate.to(DEVICE))
    failures = []
    pairs = zip(names, _decisions(cpu), _decisions(dev), strict=True)
    for lane, (name, left, right) in enumerate(pairs):
        n, m = left[3], right[3]
        same = left[:2] == right[:2] and n == m and left[2][:n] == right[2][:m]
        gap = abs(cpu.distances[lane, 0].item() - dev.distances[lane, 0].item())
        _emit(check, fixture=name, cpu=cpu.distances[lane, 0].item(),
              other=dev.distances[lane, 0].item(), gap=gap, decisions_equal=same,
              scale=[left[:2], right[:2]], route_length=[n, m],
              subnormal_drive=[_subnormals(cpu.drive[lane]), _subnormals(dev.drive[lane])])
        if not same or gap > ATOL:
            failures.append(name)
    _emit(check + "-backend", **seen)
    if FUSED:
        assert seen == {"frontend": 1, "walk": 1}
    return failures


@torch.no_grad()
def test_cpu_and_device_agree_on_stress_fixtures():
    # Decisions exactly, distances within the development threshold.
    assert not _parity("parity", *_stack())


@torch.no_grad()
def test_delay_sweep_decisions_agree_across_devices():
    # Delay sweep at 96,000 samples (171 frames): delays around hops and the delay-5077
    # case of issue 189, on a gated noise burst and on tones plus a chirp.
    g = torch.Generator().manual_seed(189)
    t = torch.arange(96_000, dtype=torch.float64) / 48_000
    gate = (torch.sin(2 * torch.pi * 1.5 * t) > 0).float()
    burst = (0.3 * torch.randn(96_000, generator=g) * gate).clamp(-1, 1)
    tonal = (0.2 * torch.sin(2 * torch.pi * 440 * t) + 0.2 * torch.sin(
        2 * torch.pi * (200 + 2000 * t) * t)).float() * gate
    delays = [1, 7, 31, 282, 563, 564, 565, 1128, 2047, 4096, 5077, 9000]
    names, reference, estimate = [], [], []
    for family, x in (("burst", burst), ("tonal", tonal)):
        for d in delays:
            names.append(f"{family}-delay-{d}")
            reference.append(x)
            estimate.append(torch.cat((torch.zeros(d), x[:-d])))
    assert not _parity("delay", names, torch.stack(reference)[:, None],
                       torch.stack(estimate)[:, None])


@torch.no_grad()
def test_subnormal_tail_after_a_transient_matches_cpu():
    # Issue 208's input: a unit impulse, then a second of silence in [B, C, T].
    reference = torch.zeros(1, 1, 48_000)
    reference[..., 0] = 1
    cpu = _diagnose(reference, 0.5 * reference)
    dev = _diagnose(reference.to(DEVICE), 0.5 * reference.to(DEVICE))
    gap = (cpu.distances - dev.distances.cpu()).abs().item()
    _emit("subnormal", gap=gap, energy_equal=torch.equal(cpu.energy, dev.energy.cpu()),
          subnormal_drive=[_subnormals(cpu.drive), _subnormals(dev.drive)],
          subnormal_energy=[_subnormals(cpu.energy), _subnormals(dev.energy)])
    assert _subnormals(cpu.drive) > 0, "the control must reach the subnormal range"
    assert list(_decisions(cpu)) == list(_decisions(dev))
    assert gap <= ATOL


@torch.no_grad()
def test_stereo_folds_and_reductions_agree_across_devices():
    _, reference, estimate = _stack()
    # Fold pairs of mono fixtures into stereo, then swap channels on both sides.
    a, b = reference[:, 0].reshape(6, 2, N), estimate[:, 0].reshape(6, 2, N)
    for name, (x, y) in {"stereo": (a, b), "swapped": (a.flip(1), b.flip(1))}.items():
        for reduction in ("none", "mean", "rms"):
            cpu = distance_batch(x, y, reduction=reduction)
            dev = distance_batch(x.to(DEVICE), y.to(DEVICE), reduction=reduction)
            gap = (cpu - dev.cpu()).abs().max().item()
            _emit("stereo", fold=name, reduction=reduction, gap=gap)
            assert gap <= ATOL


@fused_only
@torch.no_grad()
def test_fused_and_eager_agree_on_the_same_device():
    # Same GPU, same inputs, both backends, every intermediate stage.
    from test_cuda_fused import _compare_traces

    names, reference, estimate = _stack()
    reference, estimate = reference.cuda(), estimate.cuda()
    expected, eager = _score(reference, estimate, backend="torch", diagnostics=True)
    actual, fused = _score(reference, estimate, backend="cuda_fused", diagnostics=True)
    half = len(names)
    for lane, name in enumerate(names):
        energy = torch.stack((fused.energy[lane], fused.energy[half + lane]))
        other = torch.stack((eager.energy[lane], eager.energy[half + lane]))
        _emit("fused-eager", fixture=name, gap=(actual - expected)[lane].abs().item(),
              energy_rel=((energy - other).abs() / other.abs().clamp_min(1e-30)).max().item())
    _compare_traces(fused, eager)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


DISPATCH = [
    (4095, "plain", "torch"), (4096, "plain", "cuda_fused"), (4097, "plain", "cuda_fused"),
    (255, "grad", "torch"), (256, "grad", "cuda_fused"), (4096, "grad", "cuda_fused"),
    (4096, "no_grad", "cuda_fused"), (4096, "inference", "cuda_fused"),
    (4096, "detached_leaf", "cuda_fused"), (16384, "grad", "cuda_fused"),
    (16384, "plain", "cuda_fused"), (16385, "no_grad", "cuda_fused"),
]


@fused_only
@pytest.mark.parametrize("samples,mode,expected", DISPATCH)
def test_automatic_dispatch_records_the_backend_that_ran(samples, mode, expected):
    # Observe the executed kernels, then compare with the eager value.
    g = torch.Generator().manual_seed(samples)
    target, preds = (torch.rand(2, samples, generator=g) - 0.5).cuda()
    with torch.no_grad():
        baseline = zimtohrli(preds, target, backend="torch")
    if mode == "grad":
        preds.requires_grad_()
    if mode == "detached_leaf":
        preds = preds.requires_grad_().detach()
    context = {"no_grad": torch.no_grad, "inference": torch.inference_mode}.get(
        mode, torch.enable_grad)
    with _watch() as seen, context():
        value = zimtohrli(preds, target)
    ran = "cuda_fused" if seen["frontend"] else "torch"
    _emit("dispatch", samples=samples, mode=mode, ran=ran, walks=seen["walk"],
          gap=(value.detach() - baseline).abs().item(), requires_grad=value.requires_grad)
    assert ran == expected
    assert value.requires_grad == (mode == "grad")
    torch.testing.assert_close(value.detach(), baseline, atol=1e-6, rtol=1e-5)
    if mode == "grad":
        (gradient,) = torch.autograd.grad(value, preds)
        assert torch.isfinite(gradient).all() and gradient.ne(0).any()


@fused_only
def test_gradient_limit_and_tangents_never_reach_the_fused_kernels():
    # Ordinary reverse mode may use the kernels up to 960,000 samples, the recorded graph up to 16,384.
    for shape, options in (((2, 480_001), {}), ((16_385,), {"backend": "torch"})):
        preds = torch.zeros(shape, device="cuda", requires_grad=True)
        with pytest.raises(ValueError, match="autograd requires"):
            zimtohrli(preds, torch.zeros(shape, device="cuda"), **options)
    from torchzimtohrli._api import _forward_backend

    pcm = torch.zeros(2, N, device="cuda")
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(pcm, torch.ones_like(pcm))
        # Decision only: running forward mode through the eager loops takes minutes.
        assert _forward_backend(dual, None) == "torch"
    assert _forward_backend(pcm, None) == "cuda_fused"


@fused_only
def test_mixed_devices_fail_without_moving_either_input():
    x = torch.zeros(N)
    for preds, target in ((x, x.cuda()), (x.cuda(), x)):
        with pytest.raises(ValueError, match="same device"):
            zimtohrli(preds, target)
        with pytest.raises(ValueError, match="same device"):
            distance(target, preds)


@fused_only
@requires_metrics
def test_cuda_metric_refuses_cpu_inputs():
    from torchzimtohrli import Zimtohrli

    x = torch.zeros(N)
    metric = Zimtohrli().cuda()
    with pytest.raises(RuntimeError, match="Use metric.to"):
        metric.update(x, x)
    assert metric.total.item() == 0


def _gradient(reference, estimate, device):
    x = estimate.to(device).clone().requires_grad_()
    with _watch() as seen, _capture_nsim_routes() as routes:
        value = distance(reference.to(device), x)
    launches = int(device == "cuda")
    assert seen == {"frontend": launches, "walk": launches}, (
        f"expected {launches} fused front-end and walk launches, counted {seen}"
    )
    assert len(routes) == 1, f"expected one NSIM call during gradient pass, got {len(routes)}"
    (g,) = torch.autograd.grad(value, x)
    return value.item(), g.cpu(), routes[0]


def _route(reference, estimate, device, *, backend="torch"):
    """Replay diagnostic alignment on an explicit backend (default eager 'torch')."""
    with torch.no_grad():
        a, b = prepare_pair(
            reference.to(device)[None, None],
            estimate.to(device)[None, None],
            batched=True,
            sample_rate=48_000,
            reduction="none",
        )
        _, trace = _score(a, b, diagnostics=True, backend=backend)
    assert trace is not None
    return trace.paths[0, : int(trace.lengths[0])].tolist()


def _equal_peaks():
    # test_batch "sparse": both maxima equal 45.93, so the scaling is the identity.
    a, b = torch.zeros(2, 5640)
    a[564] = b[1128] = 2**-21
    a[2287] = a[3270] = b[2851] = 1
    return a, b


@pytest.mark.parametrize("case", ["route-216", "dead-tail-217", "equal-peaks", "silence",
                                  "silent-estimate"])
def test_gradients_match_cpu_on_the_known_gradient_findings(case):
    # Same route consumed by NSIM during the gradient-bearing call, same exact zeros, finite values.
    pairs = {**_fixtures(), "equal-peaks": _equal_peaks()}
    reference, estimate = pairs[case]
    d_cpu, g_cpu, route_cpu = _gradient(reference, estimate, "cpu")
    d_dev, g_dev, route_dev = _gradient(reference, estimate, DEVICE)
    scale = g_cpu.abs().max().item()
    gap = (g_cpu - g_dev).abs().max().item()
    cosine = torch.nn.functional.cosine_similarity(g_cpu.double(), g_dev.double(), dim=0).item()
    same_zeros = torch.equal(g_cpu == 0, g_dev == 0)
    _emit("gradient", case=case, backend="cuda_fused" if FUSED else "torch", distance=[d_cpu, d_dev], max_abs=scale, gap=gap,
          cosine=cosine, route_length=[len(route_cpu), len(route_dev)],
          zeros=[int((g_cpu == 0).sum()), int((g_dev == 0).sum())])
    assert torch.isfinite(g_dev).all()
    assert route_cpu == route_dev
    assert route_dev == _route(reference, estimate, DEVICE, backend="torch")
    assert same_zeros
    # The repo's development closeness for device comparisons (test_cuda_fused._close,
    # docs/streaming.md); it sets no release budget. A halved gradient fails it.
    torch.testing.assert_close(g_dev, g_cpu, atol=1e-6, rtol=1e-5)
    assert abs(d_cpu - d_dev) <= ATOL


def test_route_change_witness_on_the_device():
    # Issue 216 on this device: does the h = 1e-5 sign step change the route and raise the distance?
    reference, estimate = _fixtures()["route-216"]
    d0, g, start_grad = _gradient(reference, estimate, DEVICE)
    assert start_grad == _route(reference, estimate, DEVICE, backend="torch")
    with torch.no_grad(), _watch() as base_seen, _capture_nsim_routes() as base_routes:
        d0_no_grad = distance(reference.to(DEVICE), estimate.to(DEVICE)).item()
    assert len(base_routes) == 1
    start_no_grad = base_routes[0]
    no_grad_backend = "cuda_fused" if base_seen["frontend"] else "torch"
    assert start_grad == start_no_grad
    for h in (3e-6, 1e-5, 1e-4):
        x, projected = _sign_step(estimate, g, h)
        with torch.no_grad(), _watch() as step_seen, _capture_nsim_routes() as step_routes:
            d = distance(reference.to(DEVICE), x.to(DEVICE)).item()
        assert len(step_routes) == 1
        step_no_grad_route = step_routes[0]
        step_no_grad_backend = "cuda_fused" if step_seen["frontend"] else "torch"
        step_eager_route = _route(reference, x, DEVICE, backend="torch")
        eager_changed = step_eager_route != start_grad
        no_grad_changed = step_no_grad_route != start_no_grad
        _emit(
            "route-216",
            h=h,
            grad_backend="cuda_fused" if FUSED else "torch",
            no_grad_backend=step_no_grad_backend,
            route_changed=eager_changed,
            no_grad_route_changed=no_grad_changed,
            eager_vs_no_grad_route_equal=(step_eager_route == step_no_grad_route),
            change=d - d0,
            no_grad_change=d - d0_no_grad,
            projected=projected,
        )
        assert step_no_grad_backend == no_grad_backend
        assert step_eager_route == step_no_grad_route
        assert eager_changed == (h > 5e-6), ROUTE
        assert no_grad_changed == (h > 5e-6), ROUTE


def test_vmap_fails_with_the_cpu_error_on_the_device():
    # Issue 218 on this device: vmap is rejected with the same package ValueError as on CPU.
    reference, estimate = (torch.stack(p) for p in zip(*list(_fixtures().values())[:2]))
    per_example = torch.func.vmap(torch.func.grad(lambda e, r: distance(r, e)))
    with pytest.raises(ValueError, match=r"vmap.*zimtohrli_details") as error:
        per_example(estimate.to(DEVICE), reference.to(DEVICE))
    _emit("vmap", error=str(error.value)[:120])


def _derivative_inputs():
    """[B, C, T] pairs by name. The first holds a full-scale row, and only the last crosses a frame boundary.

    Gradients use the kernels from 256 samples.
    """
    a, x = waveform_pair(96)
    silence = torch.zeros(96)
    long_a, long_x = waveform_pair(600)
    r = noise()[:600]
    clipped = (3 * r + 0.1 * torch.randn(600, generator=torch.Generator().manual_seed(442))).clamp(-1, 1)
    return {
        "stereo batch": (torch.stack([_signs(96, 3), a, a, a.flip(0)]).reshape(2, 2, -1),
                         torch.stack([_signs(96, 4), -_signs(96, 3), x, x.flip(0) / 2]).reshape(2, 2, -1)),
        "silence": (torch.stack([silence, a, a])[:, None], torch.stack([x, silence, x])[:, None]),
        "31 samples": tuple(v[None, None] for v in waveform_pair(31)),
        "one sample": (torch.full((1, 1, 1), 0.5), torch.full((1, 1, 1), 0.25)),
        "256 samples": (torch.stack([long_a, r])[:, None, :256], torch.stack([long_x, clipped])[:, None, :256]),
        "600 samples": (torch.stack([long_a, r, r, long_a]).reshape(2, 2, -1),
                        torch.stack([long_x, clipped, r / 2, long_x.flip(0)]).reshape(2, 2, -1)),
    }


def _derivatives(reference, estimate, extra=lambda e: 0):
    """Derivatives of every order and mode that we support, on the inputs' device.

    extra(e) is added to the distance of each row, to plant a mistake.
    """
    rows = len(reference)
    u, v = (_signs(estimate.numel(), seed).reshape(estimate.shape).to(estimate) for seed in (1, 2))
    weight = torch.linspace(1, 2, rows).to(estimate)

    def distances(e):
        return distance_batch(reference, e) + extra(e)

    def score(e):
        return distances(e) @ weight

    def push(f, direction):
        return lambda e: torch.func.jvp(f, (e,), (direction,))[1]

    def leaf():
        return estimate.clone().requires_grad_()

    e = leaf()
    value = distances(e)
    (first,) = torch.autograd.grad(value @ weight, e, create_graph=True)
    (second,) = torch.autograd.grad((first * v).sum(), e, create_graph=True)
    (third,) = torch.autograd.grad((second * u).sum(), e)
    out = {"distance": value, "first": first, "second": second, "third": third}
    e = leaf()
    (each,) = torch.autograd.grad(
        distances(e), e, torch.eye(rows).to(e), is_grads_batched=True, create_graph=True
    )
    (out["second after batched first"],) = torch.autograd.grad((each * v).sum(), e)
    out["batched first"] = each
    for reentrant in (False, True):
        e = leaf()
        checkpoint(score, e, use_reentrant=reentrant).backward()
        out[f"checkpoint, reentrant={reentrant}"] = e.grad
    out["forward"] = push(score, v)(estimate)
    out["forward over forward"] = push(push(score, v), u)(estimate)
    out["forward over reverse"] = push(torch.func.grad(score), v)(estimate)
    return {name: value.detach().cpu().double() for name, value in out.items()}


def _derivative_gaps(actual, expected):
    """Return {name: (gap relative to the largest entry, limit)}, with zero results compared exactly."""
    limits = {"second": 1e-4, "third": 1e-3, "second after batched first": 1e-4,
              "forward over forward": 1e-4, "forward over reverse": 1e-4}
    gaps = {}
    for name, want in expected.items():
        got, scale = actual[name], want.abs().max()
        if not (got.isfinite().all() and want.isfinite().all()):
            gap = float("inf")
        elif name == "distance":
            gap = float((got - want).abs().max())
        elif scale == 0:
            gap = float("inf") if got.any() else 0.0
        else:
            gap = float((got - want).abs().max() / scale)
        gaps[name] = gap, ATOL if name == "distance" else limits.get(name, 2e-5)
    return gaps


@pytest.mark.parametrize("case", list(_derivative_inputs()))
def test_every_derivative_order_and_mode_matches_cpu(case):
    if case == "600 samples" and os.environ.get("TORCHZIMTOHRLI_FULL_CUDA") != "1":
        pytest.skip("set TORCHZIMTOHRLI_FULL_CUDA=1 for the one-minute case that crosses a frame boundary")
    # On CPU, first derivatives come from the hand-derived adjoints. On CUDA, long enough inputs use the
    # kernels, which run the backward pass of a reentrant checkpoint and the last one of a higher order.
    pair = _derivative_inputs()[case]
    on_device = [v.to(DEVICE) for v in pair]
    expected = _derivatives(*pair)

    def compare(**planted):
        gaps = _derivative_gaps(_derivatives(*on_device, **planted), expected)
        return gaps, {name for name, (gap, limit) in gaps.items() if not gap <= limit}

    with _watch_adjoints() as adjoints:
        gaps, failures = compare()
    _emit("derivatives", case=case, kernel_passes=len(adjoints), gaps={k: str(g) for k, (g, _) in gaps.items()},
          scale={k: str(float(v.abs().max())) for k, v in expected.items()})
    assert not failures, gaps
    assert len(adjoints) == (3 if FUSED and pair[0].shape[-1] >= 256 else 0)
    if case == "stereo batch":
        assert all(v.any() for v in expected.values())
        # Control: this term is zero here, and so are its first and third derivatives.
        assert compare(extra=lambda e: (e - on_device[1]).square().sum((1, 2)))[1] == {
            "second", "second after batched first", "forward over forward", "forward over reverse"}


@pytest.mark.parametrize("samples", [96, 256])  # Without and with the gradient kernels.
def test_second_derivative_matches_a_difference_of_gradients_on_the_device(samples):
    # The limit of test_gradient_identities, which runs this on CPU and shows that it catches a mistake.
    a, x = (v.to(DEVICE) for v in waveform_pair(samples))
    residual = _hvp_residual(a, x, _signs(samples, 1).to(DEVICE))
    _emit("hvp-difference", samples=samples, residual=residual)
    assert residual < 0.02


def test_vmap_refuses_under_other_transforms_on_the_device():
    reference, estimate = (torch.stack(p).to(DEVICE) for p in zip(*list(_fixtures().values())[:2]))
    vmap, grad, jvp = torch.func.vmap, torch.func.grad, torch.func.jvp
    for call in (
        lambda: vmap(zimtohrli)(estimate, reference),
        lambda: vmap(lambda e, r: zimtohrli_details(reference=r, degraded=e).distance)(estimate, reference),
        lambda: grad(lambda e: vmap(zimtohrli)(e, reference).sum())(estimate),
        lambda: vmap(lambda e, r: jvp(lambda x: zimtohrli(x, r), (e,), (e,))[1])(estimate, reference),
        lambda: vmap(zimtohrli, in_dims=(None, 0))(estimate[0], reference),
    ):
        with pytest.raises(ValueError, match="vmap"):
            call()


@fused_only
@pytest.mark.parametrize("fault", ["none", "driver", "compiler version", "frontend source", "walk source",
                                   "gradient source", "binary"])
def test_a_real_kernel_failure_falls_back_to_the_cpu_result(monkeypatch, fault):
    # The compiler and driver themselves reject the three bad sources and the bad binary.
    from cuda.bindings import driver, nvrtc
    from torch.cuda import _utils

    names, reference, estimate = _stack()
    expected = distance_batch(reference, estimate, reduction="none")

    def gradient():
        row = names.index("full-scale-noise")
        x = estimate[row:row + 1, :, :600].clone().requires_grad_()
        return torch.autograd.grad(distance_batch(reference[row:row + 1, :, :600], x).sum(), x)[0].cpu()

    expected_gradient = gradient()
    reference, estimate = reference.cuda(), estimate.cuda()
    load = _utils._cuda_load_module

    def broken(*args):
        raise RuntimeError("binding fault")

    def corrupt(binary, names):
        # Driver 620.70.10, the only one we measured, returns an error for a file without the ELF
        # signature. With a good header and an empty body, it ends the process on B200 and RTX PRO 6000.
        return load(bytes(4) + binary[4:], names)

    monkeypatch.delenv(_cuda_fused._STRICT_ENV, raising=False)
    try:
        _cuda_fused._available_cache_clear()
        _cuda_fused._kernels_cache_clear()
        with monkeypatch.context() as patch:
            if fault == "driver":
                patch.setattr(driver, "cuDriverGetVersion", broken)
            elif fault == "compiler version":
                patch.setattr(nvrtc, "nvrtcVersion", broken)
            elif fault == "frontend source":
                patch.setattr(_cuda_fused, "_FIR", "not C")
            elif fault == "walk source":
                patch.setattr(_alignment, "_WALK_SOURCE", "not C")
            elif fault == "gradient source":
                patch.setattr(_cuda_fused, "_BANK_ADJOINT", "not C")
            elif fault == "binary":
                patch.setattr(_utils, "_cuda_load_module", corrupt)
            with warnings.catch_warnings(record=True) as caught, _watch_adjoints() as adjoints:
                warnings.simplefilter("always")
                scores = [distance_batch(reference, estimate, reduction="none").cpu() for _ in range(2)]
                actual_gradient = gradient()
            # A planted mistake in the eager energy gradient leaves every score alone.
            energy = _api.frame_energy
            patch.setattr(_api, "frame_energy", lambda *args, **kwargs: (
                y := energy(*args, **kwargs)) + 1e-3 * (y - y.detach()))
            planted_gradient = gradient()
        gradient_gap = float((actual_gradient - expected_gradient).abs().max() / expected_gradient.abs().max())
        messages = [str(w.message) for w in caught if "falling back" in str(w.message)]
        _emit("fallback", fault=fault, gap=float((scores[0] - expected).abs().max()),
              gradient_gap=gradient_gap, warnings=messages)
        assert torch.equal(*scores)
        assert (scores[0] - expected).abs().max() <= ATOL
        assert gradient_gap <= 2e-5
        assert len(adjoints) == (fault in ("none", "driver"))
        # The ctypes route still finds the driver version when only the binding fails.
        assert len(messages) == (fault not in ("none", "driver"))
        # Control: scores from the wrong rows exceed the tolerance.
        assert (scores[0].roll(1, 0) - expected).abs().max() > ATOL
        # Control: the planted gradient exceeds the tolerance exactly when the call fell back.
        planted_gap = float((planted_gradient - expected_gradient).abs().max() / expected_gradient.abs().max())
        assert (planted_gap > 2e-5) == (fault not in ("none", "driver")), planted_gap
    finally:
        _cuda_fused._available_cache_clear()
        _cuda_fused._kernels_cache_clear()


def _call(backend, grad=False):
    names, reference, estimate = _stack()
    if grad or backend == "torch":  # The recorded graph accepts at most 16,384 samples.
        reference, estimate = reference[6:9], estimate[6:9]
    if backend == "torch":  # Eager calls are slow on CUDA: use 1,137 samples.
        reference, estimate = reference[..., :1137], estimate[..., :1137]
    reference, estimate = reference.to(DEVICE), estimate.to(DEVICE).clone().requires_grad_(grad)
    with torch.set_grad_enabled(grad):
        value = zimtohrli(estimate, reference, backend=backend)
    if not grad:
        return value
    # PyTorch's gather adds the visits to a repeated frame in any order, unless we ask for one.
    # The gradient kernels add them in path order.
    with _deterministic() if backend == "torch" else nullcontext():
        (gradient,) = torch.autograd.grad(value.sum(), estimate)
    return torch.cat((value.detach().flatten(), gradient.flatten()))


@pytest.mark.parametrize("backend,grad", [("cuda_fused", False), ("auto", True), ("torch", False), ("torch", True)])
def test_repeated_calls_are_bitwise_identical(backend, grad):
    # Twenty calls. Gradients reach repeated frames through gather's backward.
    if backend != "torch" and not FUSED:
        pytest.skip("the fused kernels need CUDA")
    with _watch_adjoints() as adjoints:
        first = _bits(_call(backend, grad))
        distinct = {tuple(first.tolist())}
        for _ in range(19):
            distinct.add(tuple(_bits(_call(backend, grad)).tolist()))
        previous = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            deterministic = _bits(_call(backend, grad))
            outcome = "same" if torch.equal(deterministic, first) else "changed"
        except RuntimeError as error:
            outcome = f"raised: {str(error)[:120]}"
        finally:
            torch.use_deterministic_algorithms(previous)
    _emit("repeat", backend=backend, grad=grad, distinct=len(distinct),
          deterministic_mode=outcome)
    assert len(distinct) == 1
    assert outcome == "same"
    # Recorded operations would repeat too, so require the gradient kernels for "auto".
    assert len(adjoints) == (21 if (backend, grad) == ("auto", True) else 0)


@contextmanager
def _setting(owner, name, value):
    previous = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, previous)


@contextmanager
def _call_setting(getter, setter, value):
    previous = getter()
    setter(value)
    try:
        yield
    finally:
        setter(previous)


AMBIENT = {
    "autocast-cuda-float16": lambda: torch.autocast("cuda", dtype=torch.float16),
    "autocast-cuda-bfloat16": lambda: torch.autocast("cuda", dtype=torch.bfloat16),
    "matmul-allow-tf32": lambda: _setting(torch.backends.cuda.matmul, "allow_tf32", True),
    "cudnn-allow-tf32": lambda: _setting(torch.backends.cudnn, "allow_tf32", True),
    "float32-matmul-medium": lambda: _call_setting(
        torch.get_float32_matmul_precision, torch.set_float32_matmul_precision, "medium"),
    "cudnn-benchmark": lambda: _setting(torch.backends.cudnn, "benchmark", True),
    "default-float64": lambda: _call_setting(
        torch.get_default_dtype, torch.set_default_dtype, torch.float64),
    "default-device-cuda": lambda: torch.device("cuda"),
}


@fused_only
@pytest.mark.parametrize("name", AMBIENT)
def test_training_loop_settings_leave_the_cuda_score_unchanged(name):
    # Acceptable outcomes: the same bits or a loud refusal.
    def calls():
        return [_bits(_call("cuda_fused")), _bits(_call("torch", grad=True)), _bits(_call("auto", grad=True))]

    with _watch_adjoints() as adjoints:
        plain = calls()
    cpu_plain = _bits(zimtohrli(*(x.cpu() for x in _stack()[2:0:-1])))
    with AMBIENT[name]():
        with _watch_adjoints() as changed_adjoints:
            changed = calls()
        cpu = _bits(zimtohrli(*(x.cpu() for x in _stack()[2:0:-1])))
    _emit("ambient", setting=name, fused_same=torch.equal(plain[0], changed[0]),
          eager_and_gradient_same=torch.equal(plain[1], changed[1]),
          kernel_gradient_same=torch.equal(plain[2], changed[2]),
          cpu_inputs_same=torch.equal(cpu, cpu_plain))
    assert all(torch.equal(p, c) for p, c in zip(plain, changed, strict=True))
    assert torch.equal(cpu, cpu_plain)
    # Only the "auto" gradient uses the kernels, once before the setting and once under it.
    assert (len(adjoints), len(changed_adjoints)) == (1, 1)


@fused_only
@requires_metrics
@pytest.mark.parametrize("name", AMBIENT)
def test_training_loop_settings_place_new_metric_state_on_the_default_device(name):
    from torchzimtohrli import Zimtohrli

    with AMBIENT[name]():
        expected, state = torch.zeros(()).device, Zimtohrli().sum_distance.device
    _emit("ambient-metric", setting=name, metric_state=str(state))
    assert state == expected


def _small(seed):
    g = torch.Generator().manual_seed(seed)
    return tuple((torch.rand(2, 2, N, generator=g) - 0.5).to(DEVICE).unbind(0))


@fused_only
@requires_metrics
def test_metric_state_follows_the_module_and_merges_across_devices():
    from torchzimtohrli import Zimtohrli

    # Device of each state after .to, a rejected CPU update, merge and reset.
    metric = Zimtohrli().to("cuda")
    assert metric.sum_distance.is_cuda and metric.total.is_cuda
    preds, target = _small(1)
    metric.update(preds, target)
    with pytest.raises(RuntimeError, match="Use metric.to"):
        metric.update(preds.cpu(), target.cpu())
    cpu = Zimtohrli()
    cpu.update(preds.cpu(), target.cpu())
    expected = torch.cat((zimtohrli(preds, target).cpu(), zimtohrli(preds.cpu(), target.cpu())))
    metric.merge_state(cpu)
    merged_into_cpu = Zimtohrli()
    merged_into_cpu.merge_state(metric)
    devices = [str(metric.sum_distance.device), str(merged_into_cpu.sum_distance.device),
               str(merged_into_cpu.total.device)]
    _emit("merge", devices=devices, value=metric.compute().item(),
          expected=expected.mean().item())
    torch.testing.assert_close(metric.compute().cpu(), expected.mean(), atol=ATOL, rtol=0)
    assert metric.total.item() == merged_into_cpu.total.item() == 4
    assert merged_into_cpu.sum_distance.device == merged_into_cpu.total.device == merged_into_cpu.device
    metric.reset()
    assert metric.sum_distance.is_cuda and metric.total.item() == 0


@fused_only
@requires_metrics
def test_merging_a_cuda_metric_leaves_the_receiver_on_its_device():
    from torchzimtohrli import Zimtohrli

    # Cross-device merge_state copies incoming scalar totals onto the
    # receiver's device without mutating the source, in both directions and
    # from raw state dictionaries.
    preds, target = _small(3)
    preds_cpu, target_cpu = preds.cpu(), target.cpu()
    cuda_scores = zimtohrli(preds, target).cpu()
    cpu_scores = zimtohrli(preds_cpu, target_cpu)
    expected_cpu_cuda_cpu = (
        (cpu_scores.sum(dtype=torch.float64) * 2 + cuda_scores.sum(dtype=torch.float64)) / 6
    ).to(torch.float32)
    expected_cuda_cpu_cuda = (
        (cuda_scores.sum(dtype=torch.float64) * 2 + cpu_scores.sum(dtype=torch.float64)) / 6
    ).to(torch.float32)

    # 1) cpu <- cuda (Metric)
    source, receiver = Zimtohrli().cuda(), Zimtohrli()
    source.update(preds, target)
    source_sum_before, source_total_before = source.sum_distance.clone(), source.total.clone()
    receiver.update(preds_cpu, target_cpu)
    receiver.merge_state(source)
    assert receiver.sum_distance.device == receiver.total.device == receiver.device == torch.device("cpu")
    assert receiver.sum_distance.dtype == torch.float64 and receiver.total.dtype == torch.int64
    assert source.sum_distance.device == source.total.device == source.device
    assert source.sum_distance.is_cuda
    assert torch.equal(source.sum_distance, source_sum_before)
    assert torch.equal(source.total, source_total_before)
    receiver.update(preds_cpu, target_cpu)
    assert receiver.total.item() == 6
    torch.testing.assert_close(receiver.compute(), expected_cpu_cuda_cpu, atol=1e-6, rtol=1e-6)

    # 2) cuda <- cpu (Metric)
    cuda_receiver, cpu_source = Zimtohrli().cuda(), Zimtohrli()
    cuda_receiver.update(preds, target)
    cpu_source.update(preds_cpu, target_cpu)
    cpu_sum_before, cpu_total_before = cpu_source.sum_distance.clone(), cpu_source.total.clone()
    cuda_receiver.merge_state(cpu_source)
    assert cuda_receiver.sum_distance.device == cuda_receiver.total.device == cuda_receiver.device
    assert cuda_receiver.sum_distance.is_cuda
    assert cuda_receiver.sum_distance.dtype == torch.float64 and cuda_receiver.total.dtype == torch.int64
    assert cpu_source.sum_distance.device == cpu_source.total.device == torch.device("cpu")
    assert torch.equal(cpu_source.sum_distance, cpu_sum_before)
    assert torch.equal(cpu_source.total, cpu_total_before)
    cuda_receiver.update(preds, target)
    assert cuda_receiver.total.item() == 6
    torch.testing.assert_close(cuda_receiver.compute().cpu(), expected_cuda_cpu_cuda, atol=1e-6, rtol=1e-6)

    # 3) cpu <- cuda_state_dict (dict)
    dict_receiver = Zimtohrli()
    dict_receiver.update(preds_cpu, target_cpu)
    cuda_dict = {"sum_distance": source.sum_distance, "total": source.total}
    dict_receiver.merge_state(cuda_dict)
    assert dict_receiver.sum_distance.device == dict_receiver.total.device == dict_receiver.device == torch.device("cpu")
    assert dict_receiver.sum_distance.dtype == torch.float64 and dict_receiver.total.dtype == torch.int64
    assert cuda_dict["sum_distance"].is_cuda and cuda_dict["total"].is_cuda
    assert torch.equal(cuda_dict["sum_distance"], source_sum_before)
    assert torch.equal(cuda_dict["total"], source_total_before)
    dict_receiver.update(preds_cpu, target_cpu)
    assert dict_receiver.total.item() == 6
    torch.testing.assert_close(dict_receiver.compute(), expected_cpu_cuda_cpu, atol=1e-6, rtol=1e-6)

    _emit("merge-device",
          cpu_from_cuda=[str(receiver.sum_distance.device), str(receiver.total.device)],
          cuda_from_cpu=[str(cuda_receiver.sum_distance.device), str(cuda_receiver.total.device)],
          cpu_from_dict=[str(dict_receiver.sum_distance.device), str(dict_receiver.total.device)])


@contextmanager
def _memory_cap(headroom):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction((torch.cuda.memory_reserved() + headroom) / total)
    try:
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
        torch.cuda.empty_cache()


def _oom_pair():
    g = torch.Generator().manual_seed(8)
    return tuple((torch.rand(2, 8, 2, 384_000, generator=g) - 0.5).cuda().unbind(0))


@fused_only
@torch.no_grad()
def test_out_of_memory_releases_memory_and_scoring_recovers():
    # An allocation failure inside the fused call, then recovery.
    preds, target = _oom_pair()
    expected = zimtohrli(preds, target)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    with _memory_cap(64 << 20):
        with pytest.raises(torch.OutOfMemoryError) as caught:
            zimtohrli(preds, target)
        where = [f"{entry.path.name}:{entry.lineno + 1}" for entry in caught.traceback[-3:]]
        del caught  # Release the frames that hold the partial allocations.
    gc.collect()
    after = torch.cuda.memory_allocated()
    _emit("oom", where=where, baseline=baseline, after=after)
    # A100 run: 2 KiB below the baseline, never above it. Nothing leaks.
    assert after <= baseline
    assert torch.equal(_bits(zimtohrli(preds, target)), _bits(expected))


@fused_only
@requires_metrics
@torch.no_grad()
def test_out_of_memory_leaves_the_metric_intact():
    from torchzimtohrli import Zimtohrli

    preds, target = _oom_pair()
    expected = zimtohrli(preds, target)
    metric = Zimtohrli().cuda()
    metric.update(*_small(2))
    before = (metric.sum_distance.clone(), metric.total.clone(), metric._update_count)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    with _memory_cap(64 << 20):
        with pytest.raises(torch.OutOfMemoryError):
            metric.update(preds, target)
        with pytest.raises(torch.OutOfMemoryError):
            metric(preds, target)
    gc.collect()
    after = torch.cuda.memory_allocated()
    _emit("oom-metric", baseline=baseline, after=after, update_count=[before[2], metric._update_count])
    assert after <= baseline
    assert torch.equal(metric.sum_distance, before[0]) and torch.equal(metric.total, before[1])
    assert metric._update_count == before[2]
    metric.update(preds, target)
    assert metric.total.item() == before[1].item() + expected.numel()


@fused_only
@torch.no_grad()
@pytest.mark.parametrize("lanes,frames", [(8, 681), (28, 682)])
def test_walk_peak_memory_matches_the_documented_grid(lanes, frames):
    # docs/api.md: the fused walk stores the 8*L*F*F-byte grid. One kernel
    # fills it from the float32 frames, so only the paths and lengths join it.
    # We allow 2 MiB for them and the allocator; a diagonal of differences fails.
    g = torch.Generator(device="cuda").manual_seed(lanes)
    a, b = torch.rand(2, lanes, frames, 128, device="cuda", generator=g)
    _alignment.align(a[:1, :2], b[:1, :2], fused=True)  # Load the kernel first.
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with _watch() as seen:
        _alignment.align(a, b, fused=True)
    peak = torch.cuda.max_memory_allocated() - base
    grid = 8 * lanes * frames * frames
    bound = grid + (1 << 21)
    _emit("walk-memory", lanes=lanes, frames=frames, peak=peak, grid=grid, bound=bound,
          walks=seen["walk"])
    assert seen["walk"] == 1
    assert grid <= peak <= bound


_THREADS = r"""
import json, threading, torch
from torchzimtohrli import _cuda_fused
from torchzimtohrli.functional import zimtohrli
g = torch.Generator().manual_seed(9)
pairs = [tuple((torch.rand(2, 4096, generator=g) - 0.5).cuda() for _ in range(2)) for _ in range(2)]
barrier, out, errors = threading.Barrier(2), [[], []], []
def run(i, repeats):
    barrier.wait()
    try:
        for _ in range(repeats):
            out[i].append(zimtohrli(*pairs[i]).cpu())
    except BaseException as error:
        errors.append(repr(error))
def both(repeats):
    threads = [threading.Thread(target=run, args=(i, repeats)) for i in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
both(1)
first = [o[0] for o in out]
info = getattr(_cuda_fused._kernels, "cache_info", None)
compiles = info().misses if callable(info) else None
serial = [zimtohrli(*p).cpu() for p in pairs]
out[:] = [[], []]
both(20)
print(json.dumps({"errors": errors, "compiles": compiles,
    "first_same": [torch.equal(a, b) for a, b in zip(first, serial)],
    "repeat_same": all(torch.equal(x, serial[i]) for i in range(2) for x in out[i])}, allow_nan=False))
"""


@fused_only
def test_two_threads_compile_and_score_concurrently():
    # A fresh interpreter, so both threads make the first fused call.
    result = subprocess.run([sys.executable, "-c", _THREADS], capture_output=True, text=True,
                            timeout=120, check=True)
    record = json.loads(result.stdout.strip().splitlines()[-1])
    _emit("threads", **record)
    assert record["errors"] == [] and all(record["first_same"]) and record["repeat_same"]


def _invalid():
    x = torch.linspace(-0.5, 0.5, N)
    nan, inf, loud = x.clone(), x.clone(), x.clone()
    nan[7], inf[7], loud[7] = torch.nan, torch.inf, 1.5
    return {"nan": nan, "inf": inf, "out-of-range": loud, "float64": x.double(),
            "int16": (x * 100).short(), "empty": x[:0], "scalar": x[0]}


@pytest.mark.parametrize("kind", list(_invalid()))
def test_device_rejects_invalid_input_like_cpu(kind):
    # Same exception type and message for both argument roles.
    bad, good = _invalid()[kind], torch.linspace(-0.5, 0.5, N)
    good = good[: bad.shape[-1]] if bad.ndim and bad.numel() else good
    assert good.numel()  # Trimmed to empty, both argument roles would be the same call.
    for args in ((bad, good), (good, bad)):
        errors = []
        for device in ("cpu", DEVICE):
            with pytest.raises((TypeError, ValueError, RuntimeError)) as error:
                zimtohrli(*(x.to(device) for x in args))
            errors.append((type(error.value).__name__, str(error.value)))
        _emit("invalid", kind=kind, errors=errors)
        assert errors[0] == errors[1]


def test_device_scores_views_like_contiguous_cpu_copies():
    # Strided, expanded, flipped and negative-bit views on the device.
    base = torch.stack(_fixtures()["route-216"])
    views = {
        "strided": lambda x: torch.stack((x, x), -1)[..., 0],
        "expanded": lambda x: x[:1].expand(2, -1),
        "flipped": lambda x: x.flip(-1),
        "negative-bit": lambda x: torch._neg_view(x),
    }
    for name, view in views.items():
        expected = zimtohrli(*view(base).resolve_neg().contiguous().unbind(0))
        actual = zimtohrli(*view(base.to(DEVICE)).unbind(0))
        gap = (actual.cpu() - expected).abs().item()
        _emit("view", view=name, gap=gap)
        assert gap <= ATOL
