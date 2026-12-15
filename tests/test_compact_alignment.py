"""Supplied costs isolate prefix storage and walk order from feature reduction."""

import pytest
import torch

from benchmarks import compact_alignment
from benchmarks.compact_alignment import compact, full, storage
from test_alignment import _prefix, _walk
from torchzimtohrli._alignment import alignment_trace


def _compare(local):
    before = local.clone()
    paths, lengths, grid = full(local)
    audit = torch.empty_like(grid)
    for result in (compact(local, audit=audit), compact(local)):
        assert torch.equal(result[0], paths) and torch.equal(result[1], lengths)
    assert torch.equal(grid, audit)
    torch.testing.assert_close(local, before, equal_nan=True, atol=0, rtol=0)
    for lane, costs in enumerate(local.tolist()):
        expected = _prefix(costs)
        assert grid[lane].tolist() == expected
        assert paths[lane, : lengths[lane]].tolist() == _walk(expected)
    return paths, lengths


@pytest.mark.parametrize("rows,cols", [(1, 1), (1, 7), (5, 1), (3, 6), (6, 3), (7, 7)])
def test_two_diagonals_match_all_prefixes_and_steps(rows, cols):
    local = torch.rand(3, rows, cols, dtype=torch.float64, generator=torch.Generator().manual_seed(17))
    local[0].zero_()
    local[1].fill_(1)
    paths, lengths = _compare(local)
    assert lengths[0] == min(rows, cols)
    assert paths[0, : lengths[0]].tolist() == [[i, i] for i in range(min(rows, cols))]


def test_near_tie_detects_narrowing_even_with_same_endpoint():
    a = torch.tensor([0.0, 0, 4, 0]).reshape(1, 4, 1).expand(2, -1, -1)
    b = torch.tensor([[0, 3, 1, 1], [0, 3, 1 - 2**-24, 1]])[..., None]
    trace = alignment_trace(a, b)
    paths, lengths = _compare(trace.deltas)
    assert torch.equal(paths, trace.paths) and torch.equal(lengths, trace.lengths)
    assert paths[:, 2].tolist() == [[2, 1], [1, 2]]
    narrowed = full(trace.deltas)[2][1]
    narrowed[1:, 1:] = narrowed[1:, 1:].float()
    assert _walk(narrowed.tolist()) == paths[0, : lengths[0]].tolist()


def test_removing_diagonal_discount_changes_the_walk(monkeypatch):
    a = torch.zeros(1, 4, 1)
    b = torch.tensor([0.0, 1.0, 3.0, 0.0]).reshape_as(a)
    local = alignment_trace(a, b).deltas
    paths, _ = _compare(local)
    with monkeypatch.context() as fault:
        fault.setattr(compact_alignment, "_DISCOUNT", 1.0)
        wrong, _ = compact(local)
        assert wrong[0, 3].tolist() == [3, 1] and paths[0, 3].tolist() == [2, 2]
    assert torch.equal(compact(local)[0], paths)


def test_first_edge_outside_a_width_one_band():
    local = torch.ones(1, 4, 5, dtype=torch.float64)
    local[:, 1] = 0
    paths, lengths = _compare(local)
    # Reverse traceback and forced completion both include (3,4).
    assert paths[0, : lengths[0]].tolist() == [[0, 0], [1, 1], [1, 2], [1, 3], [1, 4]]
    assert storage(1, 4, 5) == {
        "local": 160, "full_prefix": 160, "compact_prefix": 64, "path_and_length": 136,
    }
