"""Seeded sharded evaluations of the metric under a caller's ambient settings.

Each case scores ragged waveforms in shards with update or forward, saves,
loads and casts shards, merges them in a random order and computes, each step
under a random default dtype, autocast or grad mode. The expected mean comes
from mono scores of one channel at a time, pooled and averaged in plain Python.
https://github.com/turian/torchzimtohrli/issues/420
"""

from collections import Counter
import contextlib
import io
import math
import random
import struct

import pytest
import torch

pytest.importorskip("torchmetrics", reason="requires torchzimtohrli[metrics]")

import torchzimtohrli.metric as metric_module
from torchzimtohrli import Zimtohrli
from torchzimtohrli.functional import zimtohrli


@contextlib.contextmanager
def _default_dtype(dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


AMBIENT = {
    "plain": contextlib.nullcontext,
    "default-float16": lambda: _default_dtype(torch.float16),
    "default-bfloat16": lambda: _default_dtype(torch.bfloat16),
    "default-float64": lambda: _default_dtype(torch.float64),
    "autocast-float16": lambda: torch.autocast("cpu", dtype=torch.float16),
    "autocast-bfloat16": lambda: torch.autocast("cpu", dtype=torch.bfloat16),
    "no-grad": torch.no_grad,
    "inference-mode": torch.inference_mode,
}


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _pool(channels: list[float], reduction: str) -> float:
    """Pool one or two binary32 channel distances with binary32 rounding."""
    if len(channels) == 1:
        return channels[0]
    a, b = channels
    if reduction == "mean":
        return _f32(_f32(a + b) / 2)
    return _f32(math.sqrt(_f32(_f32(_f32(a * a) + _f32(b * b)) / 2)))


def _mean(distances: list[float]) -> float:
    total = math.fsum(distances)
    # The binary64 running sum is then exact in every merge order.
    assert math.fsum([*distances, -total]) == 0
    return _f32(total / len(distances)) if distances else math.nan


def _same(actual: torch.Tensor, expected: float) -> None:
    assert actual.dtype == torch.float32
    value = actual.item()
    assert value == expected or (math.isnan(value) and math.isnan(expected)), (value, expected)


def _items(gen: torch.Generator, rng: random.Random, channels: int, reduction: str) -> list:
    """Return (preds, target, distance) triples with ragged lengths."""
    items = []
    for _ in range(9):
        samples = rng.choice((64, 600, 1200))
        target = torch.rand(channels, samples, generator=gen) * 1.6 - 0.8
        noise = torch.randn(channels, samples, generator=gen)
        preds = (target + rng.choice((0.0, 0.01, 0.3)) * noise).clamp(-1, 1)
        distance = _pool([zimtohrli(preds[c], target[c]).item() for c in range(channels)], reduction)
        if channels == 1:
            preds, target = preds[0], target[0]
        items.append((preds, target, distance))
    return items


class _Walk:
    def __init__(self, rng: random.Random, settings: dict) -> None:
        self.rng, self.settings = rng, settings
        self.seen: Counter = Counter()

    def ambient(self):
        name = self.rng.choice(tuple(AMBIENT))
        self.seen[name] += 1
        return AMBIENT[name]()

    def fresh(self) -> Zimtohrli:
        with self.ambient():
            metric = Zimtohrli(**self.settings)
        metric.persistent(True)
        return metric

    def reload(self, metric: Zimtohrli) -> Zimtohrli:
        buffer = io.BytesIO()
        with self.ambient():
            torch.save(metric.state_dict(), buffer)
        buffer.seek(0)
        other = self.fresh()
        with self.ambient():
            other.load_state_dict(torch.load(buffer, weights_only=True))
        return other

    def shard(self, items: list) -> Zimtohrli:
        metric = self.fresh()
        for samples in sorted({item[0].shape[-1] for item in items}):
            batch = [item for item in items if item[0].shape[-1] == samples]
            preds = torch.stack([item[0] for item in batch])
            target = torch.stack([item[1] for item in batch])
            action = self.rng.choice(("update", "forward"))
            self.seen[action] += 1
            with self.ambient():
                if action == "update":
                    metric.update(preds, target)
                else:
                    _same(metric(preds, target), _mean([item[2] for item in batch]))
            if self.rng.random() < 0.4:
                self.seen["reload"] += 1
                metric = self.reload(metric)
            if self.rng.random() < 0.3:
                self.seen["cast"] += 1
                with self.ambient():
                    metric = self.rng.choice((metric.half, metric.bfloat16, metric.float))()
            if self.rng.random() < 0.3:
                # A cached mean must not survive the next batch or merge.
                with self.ambient():
                    metric.compute()
        return metric

    def evaluate(self, items: list) -> None:
        order = self.rng.sample(items, len(items))
        cuts = sorted(self.rng.choices(range(len(order) + 1), k=3))
        shards = [
            (self.shard(order[start:stop]), order[start:stop])
            for start, stop in zip([0, *cuts], [*cuts, len(order)], strict=True)
        ]
        while len(shards) > 1:
            first, mine = shards.pop(self.rng.randrange(len(shards)))
            second, theirs = shards.pop(self.rng.randrange(len(shards)))
            source = self.rng.choice((second, second.metric_state))
            with self.ambient():
                first.merge_state(source)
                _same(first.compute(), _mean([item[2] for item in mine + theirs]))
            shards.append((first, mine + theirs))
        metric = self.reload(shards[0][0])
        assert metric.total.item() == len(items)
        with self.ambient():
            _same(metric.compute(), _mean([item[2] for item in items]))


LAYOUTS = {
    "mono": (1, {}),
    "stereo-mean": (2, {"channel_dim": -2}),
    "stereo-rms": (2, {"channel_dim": -2, "channel_reduction": "rms"}),
}


def _evaluations(layout: str, seed: int, rounds: int) -> Counter:
    channels, settings = LAYOUTS[layout]
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    items = _items(gen, rng, channels, settings.get("channel_reduction", "mean"))
    walk = _Walk(rng, settings)
    for _ in range(rounds):
        walk.evaluate(items)
    return walk.seen


@pytest.mark.filterwarnings("ignore:The ``compute`` method:UserWarning")
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_sharded_evaluation_matches_the_plain_mean(layout, seed):
    seen = _evaluations(layout, seed, rounds=4)
    assert set(seen) == {*AMBIENT, "update", "forward", "reload", "cast"}


def _mean_of_means(metric, incoming):
    other = incoming.metric_state if isinstance(incoming, Zimtohrli) else incoming
    total = metric.total + other["total"]
    means = [s["sum_distance"] / s["total"] for s in (metric.metric_state, other) if s["total"]]
    if means:
        metric.sum_distance = sum(means) / len(means) * total
    metric.total = total
    metric._computed = None


@pytest.mark.filterwarnings("ignore:The ``compute`` method:UserWarning")
@pytest.mark.parametrize("fault", ["mean-of-means-merge", "default-dtype-distances"])
def test_sharded_evaluation_catches_a_planted_mistake(fault, monkeypatch):
    if fault == "mean-of-means-merge":
        monkeypatch.setattr(Zimtohrli, "merge_state", _mean_of_means)
    else:
        real = metric_module.zimtohrli
        monkeypatch.setattr(
            metric_module,
            "zimtohrli",
            lambda *args, **kwargs: real(*args, **kwargs).to(torch.get_default_dtype()),
        )
    with pytest.raises(AssertionError):
        _evaluations("mono", 0, rounds=4)


def _forward_gradient(name: str, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    leaf = preds.clone().requires_grad_()
    metric = Zimtohrli()
    # Forward and backward both run inside the caller's setting.
    with AMBIENT[name]():
        metric(leaf, target).backward()
    return leaf.grad


GRADIENT_AMBIENT = [name for name in AMBIENT if name not in ("no-grad", "inference-mode")]


def _gradient_case() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(420)
    target = torch.rand(3, 600, generator=gen) * 1.6 - 0.8
    preds = (target + 0.1 * torch.randn(target.shape, generator=gen)).clamp(-1, 1)
    leaf = preds.clone().requires_grad_()
    zimtohrli(leaf, target).backward(torch.full((3,), 1 / 3))
    assert leaf.grad.ne(0).any(dim=1).all()
    return preds, target, leaf.grad


@pytest.mark.parametrize("name", GRADIENT_AMBIENT)
def test_forward_gradient_ignores_the_ambient_setting(name):
    preds, target, expected = _gradient_case()
    gradient = _forward_gradient(name, preds, target)
    assert gradient.dtype == torch.float32 and torch.equal(gradient, expected)


def test_gradient_check_catches_a_cotangent_rounded_to_the_default_dtype(monkeypatch):
    preds, target, expected = _gradient_case()
    real = metric_module.zimtohrli

    def rounded(*args, **kwargs):
        values = real(*args, **kwargs)
        if values.requires_grad:
            values.register_hook(lambda g: g.to(torch.get_default_dtype()).to(g.dtype))
        return values

    monkeypatch.setattr(metric_module, "zimtohrli", rounded)
    assert not torch.equal(_forward_gradient("default-float16", preds, target), expected)
