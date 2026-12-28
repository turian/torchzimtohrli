"""Gradient isolation, path equivalence, finiteness and the autograd contract."""

import gc
import importlib.util
import json
import weakref
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
import torch

from tools.probe_gradients import waveform_pair
from torchzimtohrli import _nsim, _perceptual, zimtohrli_details
from torchzimtohrli._api import distance, distance_batch
from torchzimtohrli._api import _diagnose
from torchzimtohrli._inputs import prepare_pair
from torchzimtohrli.functional import zimtohrli

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None

def _routes(samples=2900):
    # Four lanes, one silent, with ordered routes of 8, 6, 6 and 7 pairs.
    t = torch.arange(samples) / 48_000
    tone = 0.5 * torch.sin(2 * torch.pi * 440 * t) * (t * 40 % 1 < 0.5)
    silence = torch.zeros(samples)
    reference = torch.stack([tone, tone, silence, tone.roll(samples // 2)]).reshape(2, 2, -1)
    estimate = torch.stack([tone.roll(samples // 3), tone.flip(-1) / 2, silence, tone / 4])
    return reference, estimate.reshape(2, 2, -1)


def _lane_gradients(reference, estimate):
    r, e = reference.clone().requires_grad_(), estimate.clone().requires_grad_()
    scores = distance_batch(r, e, reduction="none")
    rows = []
    for lane in range(4):
        rows.append(torch.autograd.grad(scores.flatten()[lane], (r, e), retain_graph=True))
    return scores.detach(), rows


def _cross_terms(rows):
    count = 0
    for lane, grads in enumerate(rows):
        for g in grads:
            others = torch.ones(4, dtype=torch.bool)
            others[lane] = False
            count += int(g.flatten(0, 1)[others].count_nonzero())
    return count


def test_lane_jacobian_is_block_diagonal_across_unequal_routes():
    # Padded steps and other lanes contribute exact zeros.
    reference, estimate = _routes()
    assert _diagnose(reference, estimate).lengths.tolist() == [8, 6, 6, 7]
    scores, rows = _lane_gradients(reference, estimate)
    assert _cross_terms(rows) == 0
    # Hence one backward pass of the sum returns every per-example gradient.
    e = estimate.clone().requires_grad_()
    (summed,) = torch.autograd.grad(distance_batch(reference, e, reduction="none").sum(), e)
    assert torch.equal(summed, sum(ge for _, ge in rows))
    for lane, (gr, ge) in enumerate(rows):
        b, c = divmod(lane, 2)
        alone_r = reference[b, c].clone().requires_grad_()
        alone_e = estimate[b, c].clone().requires_grad_()
        single = distance(alone_r, alone_e)
        assert torch.equal(single.detach(), scores[b, c])
        expected = torch.autograd.grad(single, (alone_r, alone_e))
        assert torch.equal(gr[b, c], expected[0]) and torch.equal(ge[b, c], expected[1])
        assert (ge[b, c].count_nonzero() > 0) == (lane != 2)


def test_a_peak_shared_across_lanes_would_leak(monkeypatch):
    # Negative control: one shared scaling maximum couples the lanes.
    maxima = _perceptual._maxima

    def shared(reference, estimate):
        values, indices = maxima(reference, estimate)
        return values.amax(dim=0, keepdim=True).expand_as(values), indices

    monkeypatch.setattr(_perceptual, "_maxima", shared)
    _, rows = _lane_gradients(*_routes())
    assert _cross_terms(rows) > 0


def _estimate_gradient(call, reference, estimate):
    e = estimate.clone().requires_grad_()
    return torch.autograd.grad(call(reference, e), e)[0]


def test_gradient_is_bitwise_equal_across_entry_points_and_positions():
    # Every public route to one channel returns the same bits.
    a, x = waveform_pair(1137)
    noise = torch.linspace(-0.5, 0.5, 1137).roll(400)
    expected = _estimate_gradient(distance, a, x)
    assert expected.count_nonzero() > 1000
    routes = {
        "functional": lambda r, e: zimtohrli(preds=e, target=r),
        "stereo-mean": lambda r, e: 2 * distance(torch.stack([r, noise]), torch.stack([e, noise / 2])),
        "second-row": lambda r, e: distance_batch(
            torch.stack([noise, r])[:, None], torch.stack([noise / 3, e])[:, None]
        )[1],
    }
    if HAS_TORCHMETRICS:
        from torchzimtohrli import Zimtohrli

        routes["metric"] = lambda r, e: Zimtohrli()(e, r)
    for name, call in routes.items():
        assert torch.equal(_estimate_gradient(call, a, x), expected), name


@contextmanager
def _threads(count: int) -> Iterator[None]:
    # As in tests/test_ambient_state.py. CI sets OMP_NUM_THREADS=1, so each
    # side sets its own count explicitly.
    previous = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        assert torch.get_num_threads() == count
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("fault", [False, True])
def test_gradient_is_bitwise_equal_at_one_and_four_threads(fault):
    # The same call returns the same gradient bits at 1 and 4 threads.
    a, x = waveform_pair(1137)
    with _threads(1):
        single = _estimate_gradient(distance, a, x)
    with _threads(4):
        e = x.clone().requires_grad_()
        if fault:
            # Perturb only the four-thread side by one part in 2^20.
            e.register_hook(lambda g: g * (1 + 2**-20))
        (parallel,) = torch.autograd.grad(distance(a, e), e)
    assert single.count_nonzero() > 1000
    assert torch.equal(single, parallel) != fault


def test_chunked_replay_keeps_scores_and_bounds_gradient_drift(capsys):
    # Characterization: private chunked replay keeps scores bitwise equal;
    # gradients may differ by float32 rounding and may become bitwise equal
    # without breaking this check. On Linux x86-64 CPU (torch 2.14.1+cpu,
    # 1 and 8 threads), waveform_pair(1137) has peak gradient amax ~= 1.489e-3
    # and chunk_size=17 max abs drift ~= 3.49e-10 (~3.9 float32 unit roundoffs
    # 2^-24 at amax; peak ~= 4.66e-10 across chunk_size in {1, 5, 17, 64, 333, 1000}).
    # The 1e-6 * amax bound (~1.489e-9, ~17 float32 unit roundoffs at amax)
    # gives ~4.3x margin over the observed chunk_size=17 drift while remaining
    # tight at float32 scale.
    a, x = waveform_pair(1137)
    expected = _estimate_gradient(distance, a, x)
    assert expected.count_nonzero() > 1000
    e = x[None, None].clone().requires_grad_()
    trace = _diagnose(a[None, None], e, chunk_size=17)
    assert torch.equal(trace.distances[0, 0], distance(a, x))
    (chunked,) = torch.autograd.grad(trace.distances.sum(), e)
    actual = chunked[0, 0]
    assert torch.isfinite(actual).all()
    max_diff = (actual - expected).abs().amax().item()
    report = {"bitwise_equal": torch.equal(actual, expected), "max_abs_diff": max_diff}
    # Uncaptured, so the CI job log keeps the observation when the test passes.
    with capsys.disabled():
        print("\nCHUNKED_GRADIENT", json.dumps(report))
    bound = 1e-6 * expected.abs().amax().item()
    torch.testing.assert_close(actual, expected, rtol=0, atol=bound)


@pytest.mark.parametrize("fault", [False, True])
def test_reference_gradient_is_the_swapped_estimate_gradient(monkeypatch, fault):
    # Away from alignment ties the scorer is symmetric, so each
    # partial derivative is the other partial of the swapped call.
    gen = torch.Generator().manual_seed(11)
    a = torch.rand(4, 1, 1200, generator=gen) * 1.6 - 0.8
    x = torch.stack([a[0] / 2, a[1].roll(200, -1), a[2].flip(-1), a[3] ** 3])
    if fault:
        # Detach only the estimate's scaling factor. Every score is unchanged,
        # but each call now differentiates its two inputs differently.
        factors = _perceptual._factors

        def estimate_detached(maxima):
            f = factors(maxima)
            return torch.stack((f[:, 0], f[:, 1].detach()), dim=1)

        monkeypatch.setattr(_perceptual, "_factors", estimate_detached)

    def partials(reference, estimate):
        r, e = reference.clone().requires_grad_(), estimate.clone().requires_grad_()
        scores = distance_batch(r, e, reduction="none")
        return scores.detach(), *torch.autograd.grad(scores.sum(), (r, e))

    forward, g_ref, g_est = partials(a, x)
    swapped, s_ref, s_est = partials(x, a)
    assert torch.equal(forward, swapped)
    symmetric = torch.equal(g_ref, s_est) and torch.equal(g_est, s_ref)
    assert symmetric != fault
    if not fault:
        # Both inputs differentiable gives the same bits as one at a time.
        total = lambda r, e: distance_batch(r, e, reduction="none").sum()  # noqa: E731
        assert torch.equal(g_est, _estimate_gradient(total, a, x))
        assert torch.equal(g_ref, _estimate_gradient(lambda r, e: total(e, r), x, a))
        one = a[0, 0].clone().requires_grad_()
        same = distance(one, one)
        (g,) = torch.autograd.grad(same, one)
        assert same == 0 and torch.isfinite(g).all()
        assert g.abs().max() < 1e-6


def _families(lengths):
    # One batch per length: lanes are independent, and anomaly mode costs
    # per graph node rather than per lane.
    gen = torch.Generator().manual_seed(3)
    for n in lengths:
        noise = (torch.rand(n, generator=gen) * 2 - 1) / 2
        zero = torch.zeros(n)
        impulse = torch.zeros(n)
        impulse[n // 2] = 1
        square = torch.where(torch.arange(n) % 48 < 24, 1.0, -1.0)
        pairs = (
            (zero, zero), (noise, zero), (zero, noise), (noise, noise),
            (noise, torch.full((n,), 0.25)), (noise, impulse), (square, -square),
            (noise, torch.full((n,), 1e-40)),
        )
        # Duplicate each pair as a second channel so RMS also meets an exact zero.
        yield n, *(torch.stack(side)[:, None].expand(-1, 2, -1) for side in zip(*pairs))


def _anomalies(reduction, lengths=(1, 33, 565)):
    failures = []
    for n, a, x in _families(lengths):
        r, e = a.clone().requires_grad_(), x.clone().requires_grad_()
        try:
            with torch.autograd.set_detect_anomaly(True, check_nan=True):
                distance_batch(r, e, reduction=reduction).sum().backward()
        except RuntimeError as error:
            failures.append((n, str(error).split("\n")[0]))
            continue
        if not (torch.isfinite(r.grad).all() and torch.isfinite(e.grad).all()):
            failures.append((n, "nonfinite gradient"))
    return failures


def test_backward_creates_no_nan_on_edge_families():
    # Anomaly mode raises when any backward node returns a NaN, even
    # when a later mask would hide it from the final gradient. RMS reaches
    # every _sqrt site; the mean reduction repeats the per-channel graph.
    assert _anomalies("rms") == []


def test_unmasked_square_root_is_caught_by_anomaly_mode(monkeypatch):
    # Negative control: sqrt at an exact zero RMS gives inf * 0 in backward.
    monkeypatch.setattr(_nsim, "_sqrt", torch.sqrt)
    failures = _anomalies("rms", lengths=(33,))
    assert [n for n, _ in failures] == [33]
    assert all("nan" in reason.lower() for _, reason in failures)


def test_autograd_ceiling_at_the_boundary_and_under_transforms():
    # The documented limit counts B*C*T and applies to torch.func.
    x = torch.tensor(0.0)

    def prepare(reference, estimate):
        return prepare_pair(reference, estimate, batched=True, sample_rate=48_000, reduction="none")

    for name, samples, accepted in (
        *((name, samples, samples == 4096) for name in ("func.grad", "func.vjp") for samples in (4096, 4097)),
        ("reverse", 240_000, True), ("reverse", 240_001, False),
    ):
        a = x.expand(4, 1, samples)
        transforms = {
            "reverse": lambda e: prepare(a, e)[1].sum().backward(),
            "func.grad": lambda e: torch.func.grad(lambda v: prepare(a, v)[1].sum())(e),
            "func.vjp": lambda e: torch.func.vjp(lambda v: prepare(a, v)[1].sum(), e),
        }
        transform = transforms[name]
        estimate = a.clone().requires_grad_(name == "reverse")
        if accepted:
            transform(estimate)
        else:
            with pytest.raises(ValueError, match="autograd requires"):
                transform(estimate)
    # Forward-mode tangents obey the same B*C*T <= 16384 ceiling even without
    # requires_grad or enabled reverse-mode grad.
    for samples, accepted in ((4096, True), (4097, False)):
        a = x.expand(4, 1, samples)
        with torch.no_grad(), torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(a.clone(), torch.ones_like(a))
            assert not dual.requires_grad
            if accepted:
                assert prepare(a, dual)[1] is dual
            else:
                with pytest.raises(ValueError, match="16384"):
                    prepare(a, dual)


def test_autograd_ceiling_on_public_entry_points():
    # Every public functional entry point limits torch.func and forward AD to
    # B*C*T <= 16,384 and ordinary reverse mode to 960,000.
    pattern = r"autograd requires B\*C\*T <= 16384"

    def pair(shape):
        t = torch.linspace(-0.5, 0.5, shape[-1])
        return t.expand(shape).clone(), (t.roll(13) * 0.5).expand(shape).clone()

    entry_points = (
        ("zimtohrli", lambda r, e: zimtohrli(e, r), (64, 256), ((16_385,), (64, 257))),
        ("distance_batch", distance_batch, (32, 2, 256), ((1, 1, 16_385), (32, 2, 257))),
        ("distance", distance, (2, 8192), ((16_385,), (2, 8193))),
    )

    def assert_grads(grads, shape, name):
        for side, grad in zip(("reference", "estimate"), grads, strict=True):
            assert grad.shape == shape and torch.isfinite(grad).all(), (name, side)
            assert grad.count_nonzero() > 0, (name, side)

    for name, call, accepted_shape, rejected_shapes in entry_points:
        ref, est = pair(accepted_shape)
        assert ref.numel() == 16_384

        # Reverse mode at the ceiling, on both input positions.
        r, e = ref.clone().requires_grad_(), est.clone().requires_grad_()
        grad_rev = torch.autograd.grad(call(r, e).sum(), (r, e))
        assert_grads(grad_rev, est.shape, name)

        # The long route of distance costs seconds per transform, and every
        # entry point shares one ceiling check, so the short routes of the other
        # two carry the remaining transforms. Those never complete a frame:
        # test_fast_backward.py checks the transforms on longer inputs.
        if name != "distance":
            total = lambda r, e: call(r, e).sum()  # noqa: E731
            grad_fn = torch.func.grad(total, argnums=(0, 1))(ref, est)
            assert all(map(torch.equal, grad_fn, grad_rev)), name

            value, vjp_fn = torch.func.vjp(call, ref, est)
            assert torch.isfinite(value).all(), name
            assert all(map(torch.equal, vjp_fn(torch.ones_like(value)), grad_rev)), name

            # Forward-mode AD at the ceiling even under torch.no_grad().
            for side in ("reference", "estimate"):
                with torch.no_grad(), torch.autograd.forward_ad.dual_level():
                    inputs = {"reference": ref, "estimate": est}
                    dual = torch.autograd.forward_ad.make_dual(inputs[side].clone(), ref + est)
                    assert not dual.requires_grad
                    inputs[side] = dual
                    primal, tangent = torch.autograd.forward_ad.unpack_dual(call(*inputs.values()))
                    assert torch.isfinite(primal).all(), (name, side)
                    assert tangent is not None and torch.isfinite(tangent).all(), (name, side)

        # Ordinary reverse mode has the higher ceiling.
        r = torch.zeros(()).expand(*accepted_shape[:-1], 960_000 // ref[..., 0].numel() + 1)
        with pytest.raises(ValueError, match=r"autograd requires B\*C\*T <= 960000"):
            call(r, r.clone().requires_grad_())

        # Just above the recorded ceiling on both exact (+1) and multi-lane shapes.
        zero = torch.tensor(0.0)
        for rejected_shape in rejected_shapes:
            r = zero.expand(rejected_shape)
            e_plain = r.clone()
            assert r.numel() > 16_384

            for differentiate_reference in (False, True):
                if differentiate_reference:

                    def call_var(v, other=e_plain, fn=call):
                        return fn(v, other)
                else:

                    def call_var(v, other=r, fn=call):
                        return fn(other, v)

                v_rev = e_plain.clone().requires_grad_()
                with torch.autograd.graph.save_on_cpu():
                    with pytest.raises(ValueError, match=pattern):
                        call_var(v_rev)
                with pytest.raises(ValueError, match=pattern):
                    torch.func.grad(lambda v: call_var(v).sum())(e_plain)
                with pytest.raises(ValueError, match=pattern):
                    torch.func.vjp(call_var, e_plain)
                with torch.no_grad(), torch.autograd.forward_ad.dual_level():
                    dual = torch.autograd.forward_ad.make_dual(
                        e_plain.clone(), torch.ones_like(e_plain)
                    )
                    assert not dual.requires_grad
                    with pytest.raises(ValueError, match=pattern):
                        call_var(dual)


def test_vmap_is_rejected_with_a_clear_package_error():
    # vmap is unsupported because validation and alignment are data-dependent.
    # Every public scorer rejects batched functorch tensors with a package ValueError
    # pointing to distance_batch, while single-call transforms remain supported.
    a, x = waveform_pair(48)
    reference = torch.stack([a, x])
    estimate = torch.stack([x, a / 2])
    calls = {
        "vmap(distance)": lambda: torch.func.vmap(lambda e, r: distance(r, e))(estimate, reference),
        "vmap(grad(distance))": lambda: torch.func.vmap(
            torch.func.grad(lambda e, r: distance(r, e))
        )(estimate, reference),
        "vmap(distance_batch)": lambda: torch.func.vmap(
            lambda e, r: distance_batch(r[None, None], e[None, None])
        )(estimate, reference),
        "vmap(zimtohrli)": lambda: torch.func.vmap(lambda e, r: zimtohrli(e, r))(
            estimate, reference
        ),
        "vmap(grad(zimtohrli))": lambda: torch.func.vmap(
            torch.func.grad(lambda e, r: zimtohrli(e, r))
        )(estimate, reference),
        "vmap(zimtohrli_details)": lambda: torch.func.vmap(
            lambda e, r: zimtohrli_details(reference=r, degraded=e).distance
        )(estimate, reference),
        "vmap(single-batched-arg)": lambda: torch.func.vmap(lambda e: distance(a, e))(estimate),
    }
    if HAS_TORCHMETRICS:
        from torchzimtohrli import Zimtohrli

        calls["vmap(Zimtohrli)"] = lambda: torch.func.vmap(lambda e, r: Zimtohrli()(e, r))(
            estimate, reference
        )
    for name, call in calls.items():
        with pytest.raises(ValueError, match=r"vmap.*zimtohrli_details") as raised:
            call()
        assert "zimtohrli" in str(raised.value), name

    # Supported per-example recipe: one backward pass over distance_batch(...).sum()
    # matches per-example torch.func.grad bitwise.
    e = estimate[:, None].clone().requires_grad_()
    (batched,) = torch.autograd.grad(distance_batch(reference[:, None], e).sum(), e)
    individual = torch.stack(
        [torch.func.grad(lambda v, r=reference[i]: distance(r, v))(estimate[i]) for i in range(2)]
    )
    assert torch.equal(batched[:, 0], individual)

    # Supported single-call torch.func transforms are not rejected by the vmap check.
    f = lambda v: distance(a, v)  # noqa: E731
    assert torch.isfinite(torch.func.grad(f)(x)).all()
    _, vjp_fn = torch.func.vjp(f, x)
    assert torch.isfinite(vjp_fn(torch.ones(()))[0]).all()
    assert torch.isfinite(torch.func.jvp(f, (x,), (torch.ones_like(x),))[1])
    assert torch.isfinite(torch.func.jacrev(f)(x)).all()
    assert torch.isfinite(torch.func.jacfwd(f)(x)).all()


@pytest.mark.skipif(not HAS_TORCHMETRICS, reason="requires torchzimtohrli[metrics]")
@pytest.mark.parametrize("fault", [False, True])
@pytest.mark.parametrize("dist_sync_on_step", [False, True])
def test_metric_running_state_never_joins_the_graph(monkeypatch, dist_sync_on_step, fault):
    from torchmetrics import Metric
    from torchzimtohrli import Zimtohrli

    # TorchMetrics detaches its copy of the global state, merges
    # the batch under no_grad (reduce path) or updates the global state with
    # gradients disabled (full path), and Zimtohrli detaches persistent state
    # in update() and forward(). The batch value alone stays connected.
    if fault:
        monkeypatch.setattr(Zimtohrli, "_detach_state", lambda self: None)
        if not dist_sync_on_step:
            reduce = Metric._reduce_states

            def with_grad(self, incoming):
                with torch.enable_grad():
                    reduce(self, incoming)

            monkeypatch.setattr(Metric, "_reduce_states", with_grad)
        else:
            update = Zimtohrli.update

            def with_grad(self, preds, target):
                previous = self._enable_grad
                self._enable_grad = True
                try:
                    with torch.enable_grad():
                        update(self, preds, target)
                finally:
                    self._enable_grad = previous

            # The full path also restores a detached copy of the global state.
            monkeypatch.setattr(Zimtohrli, "update", with_grad)
            monkeypatch.setattr(Metric, "_copy_state_dict", lambda self: {
                name: getattr(self, name) for name in self._defaults
            })
    metric = Zimtohrli(dist_sync_on_step=dist_sync_on_step)
    gen = torch.Generator().manual_seed(0)
    predictions, values = [], []
    for _ in range(3):
        target = torch.rand(2, 96, generator=gen) * 1.6 - 0.8
        preds = (target / 2).requires_grad_()
        value = metric(preds, target)
        value.backward(retain_graph=True)
        first = preds.grad.clone()
        value.backward()
        assert torch.equal(preds.grad, 2 * first) and first.abs().amax() > 0
        with pytest.raises(RuntimeError, match="backward through the graph a second time"):
            value.backward()
        predictions.append(weakref.ref(preds))
        values.append(value.detach())
        del preds, value
    gc.collect()
    detached = (
        metric.sum_distance.grad_fn is None
        and not metric.sum_distance.requires_grad
        and not metric.compute().requires_grad
        and predictions[0]() is None
    )
    assert detached != fault
    torch.testing.assert_close(metric.compute(), torch.stack(values).mean())
