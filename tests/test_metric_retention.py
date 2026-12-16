"""What a differentiable metric call leaves reachable through the metric object."""

import copy
import gc
import pickle
import weakref

import pytest
import torch

pytest.importorskip("torchmetrics", reason="requires torchzimtohrli[metrics]")

from torchzimtohrli import Zimtohrli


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


def test_dropping_the_forward_value_releases_its_graph():
    metric = Zimtohrli()
    preds, target = _pair(0)
    saved: list[tuple[weakref.ref, int]] = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        alias = tensor.detach()
        saved.append((weakref.ref(alias), alias.untyped_storage().nbytes()))
        return alias

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        value = metric(preds, target)
    assert value.requires_grad
    assert isinstance(metric._forward_cache, torch.Tensor)
    assert metric._forward_cache.is_leaf and not metric._forward_cache.requires_grad
    assert torch.equal(metric._forward_cache, value)
    # Positive control: the graph holds saved tensors while value is alive.
    assert sum(nbytes for ref, nbytes in saved if ref() is not None) > 0
    value_ref, preds_ref = weakref.ref(value), weakref.ref(preds)
    del value, preds
    gc.collect()
    assert value_ref() is None and preds_ref() is None
    assert sum(nbytes for ref, nbytes in saved if ref() is not None) == 0

    # Returning an attached value keeps backward working on a subsequent call.
    preds, target = _pair(1)
    value = metric(preds, target)
    value.backward()
    assert preds.grad is not None and torch.isfinite(preds.grad).all()
    assert preds.grad.abs().amax() > 0


def test_forward_graph_is_released_by_the_next_forward_or_reset():
    # Retention, if any, is bounded to the most recent forward call, so
    # repeated calls do not accumulate graphs.
    metric = Zimtohrli()
    first = _forward(metric, 0)
    preds, target = _pair(1)
    metric.update(preds.detach(), target)
    metric.compute()
    later = [_forward(metric, seed) for seed in range(2, 6)]
    gc.collect()
    assert all(ref() is None for pair in (first, *later) for ref in pair)
    metric.reset()
    gc.collect()
    assert later[-1][0]() is None and later[-1][1]() is None


@pytest.mark.parametrize("copier", [copy.deepcopy, Zimtohrli.clone], ids=["deepcopy", "clone"])
def test_copy_after_differentiable_forward(copier):
    metric = Zimtohrli()
    _forward(metric, 0)
    other = copier(metric)
    torch.testing.assert_close(other.compute(), metric.compute(), rtol=0, atol=0)
    assert isinstance(other._forward_cache, torch.Tensor)
    assert other._forward_cache.is_leaf and not other._forward_cache.requires_grad
    assert torch.equal(other._forward_cache, metric._forward_cache)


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
        # Pickle keeps the detached cached value as a non-differentiable leaf.
        metric(preds, target)
        other = pickle.loads(pickle.dumps(metric))
        assert other._forward_cache.is_leaf and not other._forward_cache.requires_grad
    assert other.update_count == metric.update_count
    assert torch.equal(other.sum_distance, metric.sum_distance)
