"""torch.func wrappers must not survive in Zimtohrli metric state."""

from __future__ import annotations

import copy
import pickle
import sys

import pytest
import torch

from torchzimtohrli import zimtohrli

pytest.importorskip("torchmetrics")

from torchmetrics.utilities.exceptions import TorchMetricsUserError  # noqa: E402

from torchzimtohrli import metric as metric_module  # noqa: E402
from torchzimtohrli.metric import Zimtohrli  # noqa: E402


def _pair() -> tuple[torch.Tensor, torch.Tensor]:
    reference = torch.linspace(-0.75, 0.75, 1024, dtype=torch.float32)
    return (reference.roll(5) * 0.65).contiguous(), reference


def _source() -> Zimtohrli:
    metric = Zimtohrli()
    metric.update(*_pair())
    return metric


_OPERATIONS = {
    "construct": lambda metric, source: Zimtohrli(),
    "update": lambda metric, source: metric.update(*_pair()),
    "forward": lambda metric, source: metric(*_pair()),
    "compute": lambda metric, source: metric.compute(),
    "reset": lambda metric, source: (metric.reset(), metric.update(*_pair())),
    "merge": lambda metric, source: metric.merge_state(source),
    "cast": lambda metric, source: metric.to(torch.float32),
}

_TRANSFORMS = {
    "grad": lambda body: torch.func.grad(body)(torch.tensor(0.0)),
    "jvp": lambda body: torch.func.jvp(body, (torch.tensor(0.0),), (torch.tensor(1.0),)),
}


def _assert_plain(metric: Zimtohrli) -> None:
    states = [
        metric.sum_distance,
        metric.total,
        *metric._defaults.values(),
        metric._computed,
        metric._forward_cache,
    ]
    for state in states:
        if isinstance(state, torch.Tensor):
            assert not torch._C._functorch.is_functorch_wrapped_tensor(state)
    copy.deepcopy(metric)
    pickle.dumps(metric)
    metric.compute().numpy()


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("transform", _TRANSFORMS)
def test_state_written_inside_a_transform_holds_no_wrappers(transform, operation):
    metric = Zimtohrli()
    metric.update(*_pair())
    source = _source()  # Built outside, so the merge itself runs in the transform.
    made = []

    def body(value):
        made.append(_OPERATIONS[operation](metric, source))
        return value * 2

    _TRANSFORMS[transform](body)
    if operation == "construct":
        metric = made[0]
        metric.update(*_pair())
    _assert_plain(metric)


def test_forward_keeps_its_derivative_inside_transforms():
    estimate, reference = _pair()
    leaf = estimate.clone().requires_grad_()
    (expected,) = torch.autograd.grad(zimtohrli(leaf, reference), leaf)
    assert expected.any()

    metric = Zimtohrli()
    actual = torch.func.grad(lambda x: metric(x, reference))(estimate)
    assert torch.equal(actual, expected)
    _assert_plain(metric)

    direction = torch.ones_like(estimate)
    _, tangent = torch.func.jvp(
        lambda x: metric(x, reference), (estimate,), (direction,)
    )
    torch.testing.assert_close(tangent, expected.sum(), rtol=1e-4, atol=1e-7)
    _assert_plain(metric)
    assert metric.total.item() == 2


@pytest.mark.parametrize("transform", _TRANSFORMS)
def test_refused_unsync_inside_a_transform_keeps_the_wrappers_out(transform):
    metric = _source()
    refused = []

    def body(value):
        try:
            metric.unsync()  # Nothing was synced.
        except TorchMetricsUserError:
            refused.append(True)
        return value * 2

    _TRANSFORMS[transform](body)
    assert refused == [True]
    _assert_plain(metric)


def test_missing_private_helper_falls_back_without_import_error(monkeypatch):
    # A None entry in sys.modules makes the from-import raise ImportError.
    monkeypatch.setitem(sys.modules, "torch._functorch.pyfunctorch", None)
    seen = []

    def body(value):
        with metric_module._outside_func_transforms():
            seen.append(True)
        return value * 2

    torch.func.grad(body)(torch.tensor(0.0))
    assert seen == [True]


def test_missing_unwrapper_keeps_the_state_tensor(monkeypatch):
    monkeypatch.setattr(metric_module, "_get_unwrapped", lambda _: None)
    seen = []

    def body(value):
        seen.append(metric_module._unwrapped(value) is value)
        return value * 2

    torch.func.grad(body)(torch.tensor(0.0))
    assert seen == [True]
