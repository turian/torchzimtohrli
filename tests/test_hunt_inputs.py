"""Unusual inputs and ambient settings on many-frame clips, against contiguous float32."""

from contextlib import contextmanager, nullcontext

import pytest
import torch

from torchzimtohrli.functional import zimtohrli, zimtohrli_details


def _noise(shape, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(shape, generator=g) - 0.5


def _bits(x):
    x = x.detach().resolve_neg().contiguous()
    return x.view(torch.int32).flatten().tolist() if x.dtype == torch.float32 else x.tolist()


def _pair(samples):
    r = _noise((2, 2, samples), 1)
    e = (r.roll(1300, -1) * 0.8 + 0.1 * _noise((2, 2, samples), 2)).clone()
    e[..., ::977] *= 0.1
    return r, e


def _views(x):
    """Each entry returns (view shaped [B,C,T] with x's values, channel_dim)."""
    b, c, t = x.shape
    return {
        "step2": torch.stack((x, -x), -1).reshape(b, c, 2 * t)[..., ::2],
        "time-major": x.permute(2, 1, 0).contiguous().permute(2, 1, 0),
        "neg": torch.complex(torch.zeros_like(x), -x).conj().imag,
        "neg-strided": torch.complex(torch.zeros_like(x), -x).permute(2, 0, 1).conj().imag.permute(1, 2, 0),
    }


def _score(r, e, grad):
    e = e.detach().clone() if grad is None else grad(e)
    details, alignment = zimtohrli_details(
        reference=r, degraded=e, channel_dim=1, return_alignment=True
    )
    return details, alignment


def _all(r, e):
    details, alignment = zimtohrli_details(
        reference=r, degraded=e, channel_dim=1, return_alignment=True
    )
    return [
        _bits(details.distance), _bits(details.mos), _bits(details.channel_distances),
        _bits(zimtohrli(e, r, channel_dim=1, channel_reduction="rms")),
        _bits(alignment.paths), _bits(alignment.lengths),
        _bits(alignment.step_similarity.nan_to_num(-1)),
        _bits(alignment.windows(16, clock="later").step_counts),
    ]


@pytest.mark.parametrize("name", ["step2", "time-major", "neg", "neg-strided"])
def test_views_on_many_frames(name):
    r, e = _pair(20_000)
    rv, ev = _views(r)[name], _views(e)[name]
    assert torch.equal(rv, r) and torch.equal(ev, e)
    assert _all(rv, ev) == _all(r, e)


def _gradients(r, e):
    r = r.detach().requires_grad_()
    e = e.detach().requires_grad_()
    y = zimtohrli(e, r, channel_dim=1)
    y.sum().backward()
    return _bits(y), _bits(r.grad), _bits(e.grad)


@pytest.mark.parametrize("name", ["step2", "time-major", "neg", "neg-strided"])
def test_view_gradients(name):
    r, e = _pair(3000)
    rv, ev = _views(r)[name], _views(e)[name]
    assert _gradients(rv, ev) == _gradients(r, e)


def test_expanded_estimate_gradient_accumulates():
    r, e = _pair(3000)
    base = e[:1].clone().requires_grad_()
    zimtohrli(base.expand(2, -1, -1), r, channel_dim=1).sum().backward()
    full = e[:1].repeat(2, 1, 1).requires_grad_()
    zimtohrli(full, r, channel_dim=1).sum().backward()
    torch.testing.assert_close(base.grad, full.grad.sum(0, keepdim=True), rtol=0, atol=1e-7)


@contextmanager
def _dtype(d):
    old = torch.get_default_dtype()
    torch.set_default_dtype(d)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


@contextmanager
def _ftz():
    assert torch.set_flush_denormal(True)
    try:
        yield
    finally:
        torch.set_flush_denormal(False)


AMBIENT = {
    "float64": lambda: _dtype(torch.float64),
    "float16": lambda: _dtype(torch.float16),
    "meta": lambda: torch.device("meta"),
    "autocast16": lambda: torch.autocast("cpu", dtype=torch.float16),
    "autocastbf16": lambda: torch.autocast("cpu", dtype=torch.bfloat16),
    "inference": torch.inference_mode,
    "ftz": _ftz,
    "none": nullcontext,
}


@pytest.mark.parametrize("name", AMBIENT)
def test_ambient_on_many_frames(name):
    r, e = _pair(20_000)
    quiet = r * 1e-38, e * 1e-38
    expected = _all(r, e), _all(*quiet)
    with AMBIENT[name]():
        actual = _all(r, e), _all(*quiet)
    assert actual == expected


@pytest.mark.parametrize("name", [n for n in AMBIENT if n != "inference"])
def test_ambient_gradients_including_backward(name):
    r, e = _pair(3000)
    expected = _gradients(r, e)
    with AMBIENT[name]():
        actual = _gradients(r, e)
    assert actual == expected


@pytest.mark.parametrize("name", AMBIENT)
def test_metric_under_ambient(name):
    pytest.importorskip("torchmetrics")
    from torchzimtohrli import Zimtohrli

    r, e = _pair(20_000)
    expected = zimtohrli(e, r, channel_dim=1)
    metric = Zimtohrli(channel_dim=1)
    with AMBIENT[name]():
        step = metric(e, r)
        metric.update(e, r)
        total = metric.compute()
    mean = expected.double().mean()
    assert step.item() == pytest.approx(mean.item(), abs=1e-7)
    assert total.item() == pytest.approx(mean.item(), abs=1e-7)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float16, torch.bfloat16])
def test_other_dtypes_are_refused(dtype):
    r, e = _pair(3000)
    with pytest.raises(TypeError, match="float32"):
        zimtohrli(e.to(dtype), r.to(dtype), channel_dim=1)
