"""Check when a measured cost difference guarantees the alignment path."""

import pytest
import torch

from tools.decision_margins import (
    compare, cost_error, force_runner_up, guaranteed, score_routes, successor_error,
)
from torchzimtohrli._alignment import alignment_trace
from torchzimtohrli._api import _diagnose


def _frames(values):
    x = torch.zeros(1, len(values), 128)
    x[0, :, 0] = torch.tensor(values)
    return x


def test_condition_is_strict():
    gaps = torch.tensor([0.0, 2.0, 2.0 + 2**-20], dtype=torch.float64)
    assert guaranteed(gaps, torch.ones(3, dtype=torch.float64)).tolist() == [False, False, True]
    assert not guaranteed(torch.zeros(1), torch.zeros(1)).item()


def test_one_error_bound_is_not_enough():
    # The reference-only cost rises and the estimate-only cost falls, each by
    # about 1.9k. The gap is about 2.6k, so the winner changes.
    k = 2.0**-12
    a, b = _frames([0, 0, 4 - 4 * k, 0]), _frames([0, 3, 1, 1])
    other = _frames([0, 0, 4 - k, 0]), _frames([0, 3, 1 - 3 * k, 1])
    one, two = alignment_trace(a, b), alignment_trace(*other)
    assert one.paths[0, 2].tolist() == [2, 1]
    assert two.paths[0, 2].tolist() == [1, 2]
    largest = (one.costs - two.costs).abs().max()
    gap = one.margins[0, 1]
    # Planted mistake: comparing with one bound would guarantee the wrong path.
    assert gap > largest
    assert not guaranteed(gap, largest)
    (record,), _ = compare(a, b, *other)
    assert record["changed_at"] == 2
    assert 1 in record["open"]


def test_separated_path_is_guaranteed_and_a_planted_flip_is_seen(monkeypatch):
    a, b = _frames([0, 0, 4, 9]), _frames([0, 0, 4.5, 9])
    other = torch.nextafter(a, a.new_tensor(100.0)), b
    (record,), trace = compare(a, b, *other)
    assert record["open"] == [] and record["changed_at"] is None
    assert record["bound"] > 0

    def planted(x, y):
        result = alignment_trace(x, y)
        if x is other[0]:
            result.paths[0, 2, 1] -= 1
        return result

    monkeypatch.setattr("tools.decision_margins.alignment_trace", planted)
    with pytest.raises(AssertionError, match="guaranteed choice changed"):
        compare(a, b, *other)


def test_guaranteed_flip_is_seen_after_an_inconclusive_step(monkeypatch):
    # The first two steps lie in identical silence, so step 1 is a tie.
    a, b = _frames([0, 0, 0, 4, 9]), _frames([0, 0, 0, 4.5, 9])
    other = torch.nextafter(a, a.new_tensor(100.0)), b
    (record,), trace = compare(a, b, *other)
    assert 1 in record["open"] and 2 not in record["open"]
    assert trace.paths[0, 3].tolist() == [3, 3]

    def planted(x, y):
        result = alignment_trace(x, y)
        if x is other[0]:
            result.paths[0, 3, 1] -= 1
        return result

    monkeypatch.setattr("tools.decision_margins.alignment_trace", planted)
    with pytest.raises(AssertionError, match="guaranteed choice changed"):
        compare(a, b, *other)


def test_rounding_allowance_covers_a_reordered_sum():
    # Reordering the bands leaves each exact cost unchanged. Only the rounding
    # of the binary64 sum differs, so a zero allowance must fail here. Bands of
    # similar size sum exactly, so we spread them over 16 powers of two.
    g = torch.Generator().manual_seed(5)
    scale = 2.0 ** torch.linspace(0, -16, 128)
    a, b = (scale * torch.randn(4, 40, 128, generator=g) for _ in range(2))
    order = torch.randperm(128, generator=g)
    trace = alignment_trace(a, b)
    moved = (trace.costs - alignment_trace(a[..., order], b[..., order]).costs).abs()
    assert moved.max() > 0
    assert (moved <= cost_error(a, b, a, b, trace)).all()


def test_cost_bound_covers_differences_and_rejects_a_halved_one(monkeypatch):
    g = torch.Generator().manual_seed(3)
    a, b = (20 + 5 * torch.randn(4, 12, 128, generator=g) for _ in range(2))
    # Move every estimate frame directly away from one reference frame, the
    # direction in which the bound is nearly attained.
    a = a[:, :1].expand_as(a).clone()
    other = b + 2**-10 * (b - a)
    trace = alignment_trace(a, b)
    error = cost_error(a, b, a, other, trace)
    observed = (trace.costs - alignment_trace(a, other).costs).abs()
    assert (observed <= error).all()
    assert not (observed <= error / 2).all()
    monkeypatch.setattr("tools.decision_margins.cost_error", lambda *args: error / 2)
    with pytest.raises(AssertionError, match="exceeds its bound"):
        compare(a, b, a, other)


def test_path_can_change_without_the_score():
    a, b = torch.full((1, 6, 128), 30.0), torch.full((1, 6, 128), 40.0)
    trace = alignment_trace(a, b)
    path = [tuple(p) for p in trace.paths[0, : trace.lengths[0]].tolist()]
    other = force_runner_up(trace.costs[0].tolist(), path, 4)
    assert other != path and len(other) == len(path)
    first, second = score_routes(a, b, [path, other])
    assert first == second > 0


def test_rounding_step_that_changed_a_released_score():
    # https://github.com/turian/torchzimtohrli/issues/180
    a, b = torch.zeros(2, 1, 1, 5640)
    a[..., 564] = b[..., 1128] = 2**-21
    a[..., 2287] = a[..., 3270] = b[..., 2851] = 1
    wave = _diagnose(a, b)
    lowered = wave.reference.clone()
    lowered[0, 4, 92] = torch.nextafter(lowered[0, 4, 92], lowered.new_tensor(0.0))
    from torchzimtohrli._perceptual import scale_pair

    (record,), trace = compare(
        wave.scaled_reference, wave.scaled_estimate, *scale_pair(lowered, wave.estimate)
    )
    assert record["changed_at"] == 2
    assert 1 in record["open"]
    assert trace.margins[0, 1] <= 2 * successor_error(
        cost_error(wave.scaled_reference, wave.scaled_estimate,
                   *scale_pair(lowered, wave.estimate), trace), trace)[0, 1]
    assert record["score"] == pytest.approx(0.01363062858581543, abs=1e-6)
    assert record["score"] + record["score_change"] == pytest.approx(0.009583771228790283, abs=1e-5)


def test_forced_runner_up_reproduces_the_old_cuda_score():
    # https://github.com/turian/verifyzimtohrli/issues/199
    t = torch.arange(8192)[None, None]
    wave = _diagnose((t % 573 == 0).float() / 2, ((t + 286) % 573 == 0).float() / 2)
    trace = alignment_trace(wave.scaled_reference, wave.scaled_estimate)
    path = [tuple(p) for p in trace.paths[0, : trace.lengths[0]].tolist()]
    other = force_runner_up(trace.costs[0].tolist(), path, 10)
    assert path[11] == (11, 11) and other[11:13] == [(11, 10), (11, 11)]
    kept, moved = score_routes(wave.scaled_reference, wave.scaled_estimate, [path, other])
    assert kept == pytest.approx(0.0005213618278503418, abs=2e-7)
    assert moved == pytest.approx(0.0004924535751342773, abs=2e-7)
    print("pulse gap", trace.margins[0, 10].item(), "smallest", trace.margins[0, : len(path) - 1].min().item())
