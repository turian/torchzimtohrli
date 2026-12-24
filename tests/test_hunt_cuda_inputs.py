"""CUDA views, gradients and ambient settings, bit for bit against contiguous float32."""

from contextlib import contextmanager, nullcontext

import pytest
import torch

import torchzimtohrli.functional as F
from torchzimtohrli._api import distance_batch

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

FUSED, TORCH = "cuda_fused", "torch"
SAMPLES = {FUSED: 20_000, TORCH: 5000}
GRAD_SAMPLES = 3000


def _noise(shape, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.rand(shape, generator=g, device="cpu") - 0.5


def _pair(samples, device="cuda"):
    r = _noise((2, 2, samples), 1)
    e = (r.roll(1300, -1) * 0.8 + 0.1 * _noise((2, 2, samples), 2)).clone()
    e[..., ::977] *= 0.1
    return r.to(device), e.to(device)


def _views(x):
    """Each entry is (view, channel_dim) with x's values."""
    b, c, t = x.shape
    zero = torch.zeros_like(x)
    padded = torch.cat((x.new_full((b, c, 3), 0.7), x, x.new_full((b, c, 5), -0.7)), -1)
    return {
        "step2": (torch.stack((x, -x), -1).reshape(b, c, 2 * t)[..., ::2], 1),
        "time-major": (x.permute(2, 1, 0).contiguous().permute(2, 1, 0), 1),
        "offset": (padded[..., 3 : 3 + t], 1),
        "channel-first": (x.permute(1, 0, 2).contiguous(), 0),
        "neg": (torch.complex(zero, -x).conj().imag, 1),
        "neg-strided": (torch.complex(zero, -x).permute(2, 0, 1).conj().imag.permute(1, 2, 0), 1),
    }


VIEWS = ["step2", "time-major", "offset", "channel-first", "neg", "neg-strided"]


def _all(r, e, backend, dim=1):
    details, alignment = F.zimtohrli_details(
        reference=r, degraded=e, channel_dim=dim, backend=backend, return_alignment=True
    )
    windows = alignment.windows(16, clock="later")
    out = {
        "distance": details.distance,
        "mos": details.mos,
        "channels": details.channel_distances,
        "rms": F.zimtohrli(e, r, channel_dim=dim, channel_reduction="rms", backend=backend),
        "paths": alignment.paths,
        "lengths": alignment.lengths,
        "steps": alignment.step_similarity.nan_to_num(-1),
        "counts": windows.step_counts,
        "visited": windows.visited_frames,
        "means": windows.mean_similarity.nan_to_num(-1),
        "last": alignment.last_frames,
    }
    return out


def _differences(expected, actual):
    """Describe every tensor that is not bit for bit equal."""
    assert expected.keys() == actual.keys()
    found = []
    for name in expected:
        a = expected[name].detach().cpu().resolve_neg().contiguous()
        b = actual[name].detach().cpu().resolve_neg().contiguous()
        if a.shape != b.shape or a.dtype != b.dtype:
            found.append(f"{name}: {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}")
            continue
        if a.dtype.is_floating_point:
            raw = torch.int32 if a.dtype == torch.float32 else torch.int64
            unequal = a.view(raw) != b.view(raw)
        else:
            unequal = a != b
        if unequal.any():
            worst = (a.double() - b.double()).abs().max().item()
            largest = a.double().abs().max().item()
            found.append(f"{name}: {int(unequal.sum())}/{a.numel()} differ, max abs {worst:.3e} of {largest:.3e}")
    return found


def _check(expected, actual):
    found = _differences(expected, actual)
    assert not found, "; ".join(found)


@pytest.mark.parametrize("backend", [FUSED, TORCH])
@pytest.mark.parametrize("name", VIEWS)
def test_views(name, backend):
    r, e = _pair(SAMPLES[backend])
    (rv, dim), (ev, _) = _views(r)[name], _views(e)[name]
    assert torch.equal(rv.movedim(dim, 1), r) and torch.equal(ev.movedim(dim, 1), e)
    assert rv.is_neg() == name.startswith("neg") == ev.is_neg()
    expected = _all(r, e, backend)
    _check(expected, _all(rv, ev, backend, dim))
    _check(expected, _all(r, ev.movedim(dim, 1), backend))


@pytest.mark.parametrize("backend", [FUSED, TORCH])
def test_expanded(backend):
    r, e = _pair(SAMPLES[backend])
    one = e[:1].expand(2, -1, -1)
    _check(_all(r, one.contiguous(), backend), _all(r, one, backend))
    one = r[:, :1].expand(-1, 2, -1)
    _check(_all(one.contiguous(), e, backend), _all(one, e, backend))


def _grads(r, e, backend, weights=None, view=None):
    """Differentiate with respect to contiguous leaves, optionally through a view of each."""
    r = r.detach().clone().requires_grad_()
    e = e.detach().clone().requires_grad_()
    (rv, dim), (ev, _) = (_views(r)[view], _views(e)[view]) if view else ((r, 1), (e, 1))
    y = F.zimtohrli(ev, rv, channel_dim=dim, backend=backend)
    y.backward(torch.ones_like(y) if weights is None else weights)
    return {"score": y, "dr": r.grad, "de": e.grad}


def _near(expected, actual, baseline_again):
    """Bit for bit, unless the contiguous baseline does not repeat itself."""
    noise = _differences(expected, baseline_again)
    if not noise:
        _check(expected, actual)
        return
    print("BASELINE NOT REPEATABLE", noise)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("backend", ["auto", TORCH])
@pytest.mark.parametrize("name", VIEWS)
def test_view_gradients(name, backend):
    r, e = _pair(GRAD_SAMPLES)
    expected = _grads(r, e, backend)
    again = _grads(r, e, backend)
    # The view is itself the leaf, including a leaf that carries the negation bit.
    leaves = []
    for x in (r, e):
        view, dim = _views(x)[name]
        leaves.append((view.detach().requires_grad_(), dim))
    (rv, dim), (ev, _) = leaves
    y = F.zimtohrli(ev, rv, channel_dim=dim, backend=backend)
    y.sum().backward()
    actual = {"score": y, "dr": rv.grad.movedim(dim, 1), "de": ev.grad.movedim(dim, 1)}
    _near(expected, actual, again)
    # A view taken inside the graph, so backward passes through it to the leaf.
    _near(expected, _grads(r, e, backend, view=name), again)


@pytest.mark.parametrize("backend", ["auto", TORCH])
def test_view_cotangents(backend):
    r, e = _pair(GRAD_SAMPLES)
    weights = torch.tensor([0.3, -0.7], device="cuda")
    expected = _grads(r, e, backend, weights)
    again = _grads(r, e, backend, weights)
    strided = torch.stack((weights, -weights), 1)[:, 0]
    negated = torch._neg_view(-weights)
    for cotangent in (strided, negated):
        _near(expected, _grads(r, e, backend, cotangent), again)


@pytest.mark.parametrize("backend", ["auto", TORCH])
def test_expanded_gradient_accumulates(backend):
    r, e = _pair(GRAD_SAMPLES)
    base = e[:1].clone().requires_grad_()
    F.zimtohrli(base.expand(2, -1, -1), r, channel_dim=1, backend=backend).sum().backward()
    full = e[:1].repeat(2, 1, 1).requires_grad_()
    F.zimtohrli(full, r, channel_dim=1, backend=backend).sum().backward()
    torch.testing.assert_close(base.grad, full.grad.sum(0, keepdim=True), rtol=0, atol=1e-7)


@contextmanager
def _setting(get, set_, value):
    old = get()
    set_(value)
    try:
        yield
    finally:
        set_(old)


@contextmanager
def _ftz():
    assert torch.set_flush_denormal(True)
    try:
        yield
    finally:
        torch.set_flush_denormal(False)


@contextmanager
def _stream():
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        yield
    torch.cuda.synchronize()


def _default_dtype(d):
    return _setting(torch.get_default_dtype, torch.set_default_dtype, d)


def _global_device(d):
    return _setting(torch.get_default_device, torch.set_default_device, torch.device(d))


AMBIENT = {
    "float64": lambda: _default_dtype(torch.float64),
    "float16": lambda: _default_dtype(torch.float16),
    "device-meta": lambda: torch.device("meta"),
    "device-cpu": lambda: torch.device("cpu"),
    "global-cpu": lambda: _global_device("cpu"),
    "global-meta": lambda: _global_device("meta"),
    "autocast16": lambda: torch.autocast("cuda", dtype=torch.float16),
    "autocastbf16": lambda: torch.autocast("cuda", dtype=torch.bfloat16),
    "precision": lambda: _setting(
        torch.get_float32_matmul_precision, torch.set_float32_matmul_precision, "medium"
    ),
    "inference": torch.inference_mode,
    "no-grad": torch.no_grad,
    "ftz": _ftz,
    "stream": _stream,
    "none": nullcontext,
}


@pytest.mark.parametrize("backend", [FUSED, TORCH])
@pytest.mark.parametrize("name", AMBIENT)
def test_ambient(name, backend):
    r, e = _pair(SAMPLES[backend])
    quiet = r * 1e-38, e * 1e-38
    expected = _all(r, e, backend), _all(*quiet, backend)
    with AMBIENT[name]():
        actual = _all(r, e, backend), _all(*quiet, backend)
    _check(expected[0], actual[0])
    _check(expected[1], actual[1])


@pytest.mark.parametrize("backend", [FUSED, TORCH])
def test_public_distance_under_ambient(backend):
    r, e = _pair(SAMPLES[backend])
    expected = {"d": distance_batch(r, e, reduction="none")}
    for name in ("device-meta", "float64", "autocast16", "stream"):
        with AMBIENT[name]():
            actual = {"d": distance_batch(r, e, reduction="none")}
        _check(expected, actual)
    # The two backends document agreement to within a tolerance, not bit for bit.
    other = F.zimtohrli(e, r, channel_dim=1, backend=backend)
    torch.testing.assert_close(F.zimtohrli(e, r, channel_dim=1, backend=FUSED), other, rtol=0, atol=2e-6)


GRAD_AMBIENT = [n for n in AMBIENT if n not in ("inference", "no-grad")]


@pytest.mark.parametrize("backend", ["auto", TORCH])
@pytest.mark.parametrize("name", GRAD_AMBIENT)
def test_ambient_gradients(name, backend):
    r, e = _pair(GRAD_SAMPLES)
    expected = _grads(r, e, backend)
    again = _grads(r, e, backend)
    with AMBIENT[name]():
        inside = _grads(r, e, backend)
    _near(expected, inside, again)
    # The setting holds only during backward.
    a, b = r.clone().requires_grad_(), e.clone().requires_grad_()
    y = F.zimtohrli(b, a, channel_dim=1, backend=backend)
    with AMBIENT[name]():
        y.sum().backward()
    _near(expected, {"score": y, "dr": a.grad, "de": b.grad}, again)


@pytest.mark.parametrize("backend", ["auto", TORCH])
@pytest.mark.parametrize("name", ["global", "context"])
def test_cpu_inputs_with_cuda_default(name, backend):
    r, e = _pair(5000, "cpu")
    g = _pair(GRAD_SAMPLES, "cpu")
    expected = _all(r, e, backend), _grads(*g, backend)
    with _global_device("cuda") if name == "global" else torch.device("cuda"):
        actual = _all(r, e, backend), _grads(*g, backend)
    _check(expected[0], actual[0])
    _check(expected[1], actual[1])


@pytest.mark.parametrize("name", AMBIENT)
def test_metric_under_ambient(name):
    pytest.importorskip("torchmetrics")
    from torchzimtohrli import Zimtohrli

    for backend in (FUSED, TORCH):
        r, e = _pair(SAMPLES[backend])
        expected = F.zimtohrli(e, r, channel_dim=1, backend=backend)
        metric = Zimtohrli(channel_dim=1, backend=backend)
        with AMBIENT[name]():
            step = metric(e, r)
            metric.update(e, r)
            total = metric.compute()
        mean = expected.double().mean().item()
        assert step.item() == pytest.approx(mean, abs=1e-7)
        assert total.item() == pytest.approx(mean, abs=1e-7)


def _ignore_strides(x):
    if x.is_contiguous():
        return x
    strides = torch.empty(x.shape, device="meta").stride()
    return x.as_strided(x.shape, strides, x.storage_offset())


def _ignore_negation(x):
    """Read the raw values of a negated view, with the gradient passed straight through."""
    return (-x).detach() + (x - x.detach()) if x.is_neg() else x


def _plant(monkeypatch, misread):
    original = F._prepare_lanes

    def broken(preds, target, fs, **kwargs):
        return original(misread(preds), misread(target), fs, **kwargs)

    monkeypatch.setattr(F, "_prepare_lanes", broken)


@pytest.mark.parametrize("backend", [FUSED, TORCH])
def test_planted_stride_mistake_is_caught(backend, monkeypatch):
    """A scorer that misreads a view must fail the same comparison."""
    r, e = _pair(SAMPLES[backend])
    ev = _views(e)["step2"][0]
    expected = _all(r, e, backend)
    _plant(monkeypatch, _ignore_strides)
    found = _differences(expected, _all(r, ev, backend))
    print("CONTROL strides", backend, found[:3])
    assert found
    with pytest.raises(AssertionError):
        _check(expected, _all(r, ev, backend))


@pytest.mark.parametrize("backend", ["auto", TORCH])
@pytest.mark.parametrize("name", ["step2", "neg"])
def test_planted_gradient_mistake_is_caught(name, backend, monkeypatch):
    """The score ignores a clip's sign, so only the gradient can show a lost negation."""
    r, e = _pair(GRAD_SAMPLES)
    expected = _grads(r, e, backend)
    leaves = [_views(x)[name][0].detach().requires_grad_() for x in (r, e)]
    _plant(monkeypatch, _ignore_strides if name == "step2" else _ignore_negation)
    y = F.zimtohrli(leaves[1], leaves[0], channel_dim=1, backend=backend)
    y.sum().backward()
    found = _differences(expected, {"score": y, "dr": leaves[0].grad, "de": leaves[1].grad})
    print("CONTROL gradient", name, backend, found)
    assert any(line.startswith("de:") for line in found)
