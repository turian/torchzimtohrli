"""Require exact agreement before comparing the two reversal strategies."""

import pytest
import torch

from benchmarks import alignment_deltas
from benchmarks.compact_alignment import full
from torchzimtohrli._alignment import alignment_trace
from torchzimtohrli._nsim import nsim


@pytest.mark.parametrize("lanes,frames,bins", [(1, 1, 1), (32, 9, 128), (64, 11, 5)])
def test_reverse_once_preserves_prefixes_paths_and_similarity(lanes, frames, bins):
    gen = torch.Generator().manual_seed(17)
    a, b = (torch.rand(lanes, frames, 2 * bins, generator=gen)[..., ::2] for _ in range(2))
    a[0].zero_()
    b[0].zero_()
    expected = alignment_trace(a, b)
    grid = torch.empty_like(expected.deltas)
    alignment_deltas.delta_pass(a, b, once=True, grid=grid)
    torch.testing.assert_close(grid, expected.deltas, atol=0, rtol=0, equal_nan=True)
    paths, lengths, costs = full(grid)
    assert torch.equal(costs, expected.costs)
    assert torch.equal(paths, expected.paths) and torch.equal(lengths, expected.lengths)
    assert torch.equal(nsim(a, b, paths, lengths), nsim(a, b, expected.paths, expected.lengths))


def test_shifted_estimate_fails_before_timing_and_restores(monkeypatch):
    a = torch.tensor([0.0, 0, 4]).reshape(1, 3, 1).expand(2, -1, -1)
    b = torch.tensor([[0, 3, 1], [0, 3, 1 - 2**-24]])[..., None]
    assert alignment_trace(a, b).paths[:, 2].tolist() == [[2, 1], [1, 2]]
    original = alignment_deltas.delta_pass

    def shifted(x, y, *, once, grid=None):
        assert grid is not None, "started timing despite a changed delta"
        original(x, y.roll(1, 1) if once else y, once=once, grid=grid)

    with monkeypatch.context() as fault:
        fault.setattr(alignment_deltas, "delta_pass", shifted)
        with pytest.raises(RuntimeError, match="powered deltas differ.*once=True"):
            alignment_deltas.measure(a, b, 1)
    result = alignment_deltas.measure(a, b, 1)
    assert result["per_diagonal"]["calculated_flip_bytes"] == 32
    assert result["once"]["calculated_flip_bytes"] == 16
