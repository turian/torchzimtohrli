"""What a differentiable metric call leaves reachable through the metric object."""

import copy
import gc
import pickle
import weakref

import pytest
import torch

pytest.importorskip("torchmetrics", reason="requires torchzimtohrli[metrics]")

from torchzimtohrli import Zimtohrli

RETENTION = "https://github.com/turian/torchzimtohrli/issues/206"


def _pair(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    target = torch.rand(2, 96, generator=gen) * 1.6 - 0.8
    return (0.5 * target).requires_grad_(), target


def _forward(metric: Zimtohrli, seed: int) -> tuple[weakref.ref, weakref.ref]:
    preds, target = _pair(seed)
    value = metric(preds, target)
    if not value.requires_grad:
        raise TypeError("expected a differentiable forward value")
    return weakref.ref(value), weakref.ref(preds)


@pytest.mark.xfail(strict=True, reason=RETENTION, raises=AssertionError)
def test_dropping_the_forward_value_releases_its_graph():
    metric = Zimtohrli()
    value, preds = _forward(metric, 0)
    gc.collect()
    assert value() is None and preds() is None


def test_forward_graph_is_released_by_the_next_forward_or_reset():
    # Retention, if any, is bounded to the most recent forward call, so
    # repeated calls do not accumulate graphs. We assert only releases, so
    # this control holds both now and after the retention issue is fixed.
    metric = Zimtohrli()
    first = _forward(metric, 0)
    preds, target = _pair(1)
    metric.update(preds.detach(), target)
    metric.compute()
    later = [_forward(metric, seed) for seed in range(2, 6)]
    gc.collect()
    assert all(ref() is None for pair in (first, *later[:-1]) for ref in pair)
    metric.reset()
    gc.collect()
    assert later[-1][0]() is None and later[-1][1]() is None


@pytest.mark.xfail(strict=True, reason=RETENTION, raises=RuntimeError)
@pytest.mark.parametrize("copier", [copy.deepcopy, Zimtohrli.clone], ids=["deepcopy", "clone"])
def test_copy_after_differentiable_forward(copier):
    metric = Zimtohrli()
    _forward(metric, 0)
    other = copier(metric)
    torch.testing.assert_close(other.compute(), metric.compute(), rtol=0, atol=0)


@pytest.mark.parametrize("prepare", ["detach", "reset", "pickle"])
def test_copy_controls_after_forward(prepare):
    metric = Zimtohrli()
    preds, target = _pair(0)
    if prepare == "detach":
        metric(preds.detach(), target)
        other = copy.deepcopy(metric)
    elif prepare == "reset":
        metric(preds, target)
        metric.reset()
        other = metric.clone()
    else:
        # Pickle stores any cached graph value as a new leaf instead of failing.
        metric(preds, target)
        other = pickle.loads(pickle.dumps(metric))
        assert other._forward_cache.is_leaf
    assert other.update_count == metric.update_count
    assert torch.equal(other.sum_distance, metric.sum_distance)
