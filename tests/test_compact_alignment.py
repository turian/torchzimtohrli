"""Supplied costs isolate prefix storage and walk order from feature reduction."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from benchmarks import compact_alignment
from benchmarks.compact_alignment import PrefixAudit, compact, full, storage
from test_alignment import _DISCOUNT, _prefix, _walk
from torchzimtohrli._alignment import align, alignment_trace


class _ScratchWatch(TorchDispatchMode):
    """Largest binary64 allocation visible to the unaudited CPU walk."""

    def __init__(self, local):
        super().__init__()
        self.input_ptr = local.untyped_storage().data_ptr()
        self.largest = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if isinstance(result, torch.Tensor) and result.dtype == torch.float64:
            backing = result.untyped_storage()
            if backing.data_ptr() != self.input_ptr:
                self.largest = max(self.largest, backing.nbytes())
        return result


def _compare(local):
    before = local.clone()
    paths, lengths, grid = full(local)
    audit = PrefixAudit(torch.empty_like(grid))
    for result in (compact(local, audit=audit), compact(local)):
        assert torch.equal(result[0], paths) and torch.equal(result[1], lengths)
    assert torch.equal(grid, audit.grid)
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


@pytest.mark.parametrize(
    "rows,cols,capacity",
    [(1, 1, 1), (1, 681, 1), (681, 1, 1), (4, 7, 10), (7, 4, 10), (31, 2, 32)],
)
def test_path_storage_matches_production(rows, cols, capacity):
    a = torch.arange(2 * rows, dtype=torch.float32).reshape(2, rows, 1) % 3
    b = torch.arange(2 * cols, dtype=torch.float32).reshape(2, cols, 1) % 2
    trace = alignment_trace(a, b)
    expected = align(a, b)
    local = trace.deltas
    with _ScratchWatch(local) as full_scratch:
        paths, lengths, grid = full(local)
    audit = PrefixAudit(torch.empty_like(grid))
    actual = compact(local, audit=audit)
    assert torch.equal(grid, trace.costs) and torch.equal(audit.grid, grid)
    with _ScratchWatch(local) as scratch:
        unaudited = compact(local)
    for coordinates, counts in (expected, (paths, lengths), actual, unaudited):
        assert coordinates.shape == (2, capacity, 2)
        assert torch.equal(coordinates, expected[0]) and torch.equal(counts, expected[1])
        assert coordinates.untyped_storage().nbytes() == 2 * capacity * 2 * 8
        assert counts.untyped_storage().nbytes() == 2 * 8
    sizes = storage(*local.shape)
    assert sizes["path_and_length"] == 2 * (2 * capacity + 1) * 8
    expected_prefix = 0 if capacity == 1 else 2 * 2 * min(rows, cols) * 8
    # Calibrate dispatch against backing sizes read directly on both walks.
    assert full_scratch.largest == grid.untyped_storage().nbytes() == sizes["full_prefix"]
    assert scratch.largest == audit.prefix_bytes == sizes["compact_prefix"] == expected_prefix
    if capacity == 1:
        assert lengths.tolist() == [1, 1] and not paths.any()


def test_measure_rejects_short_view_of_oversized_path(monkeypatch):
    local = torch.zeros(2, 1, 7, dtype=torch.float64)
    report = compact_alignment.measure(local, 1)
    for name in ("compact", "full"):
        assert report[name]["path_and_length_bytes"] == 48

    def sliced(costs, *, audit=None):
        paths, lengths = compact(costs, audit=audit)
        return paths.repeat(1, 7, 1)[:, :1], lengths

    monkeypatch.setattr(compact_alignment, "compact", sliced)
    with pytest.raises(RuntimeError, match="retained unexpected path storage"):
        compact_alignment.measure(local, 1)


def test_measure_checks_off_path_prefixes_and_backing_storage(monkeypatch):
    local = torch.zeros(2, 7, 9, dtype=torch.float64)[:, :, :3]

    def corrupt(costs, *, audit=None):
        result = compact(costs, audit=audit)
        if audit is not None:
            # Both walks stop at (2,2). This cell cannot change either path.
            audit.grid[1, 6, 1] = 1
        return result

    with monkeypatch.context() as fault:
        fault.setattr(compact_alignment, "compact", corrupt)
        with pytest.raises(
            RuntimeError, match=r"prefix mismatch at \(1, 6, 1\) full=0\.0 compact=1\.0"
        ):
            compact_alignment.measure(local, 1)

    def oversized(costs):
        paths, counts, grid = full(costs)
        return paths, counts, grid.repeat(1, 1, 2)[:, :, :3]

    with monkeypatch.context() as fault, _ScratchWatch(local) as scratch:
        fault.setattr(compact_alignment, "full", oversized)
        with pytest.raises(RuntimeError, match="unexpected prefix storage full=672 compact=96"):
            compact_alignment.measure(local, 1)
    assert scratch.largest == 672

    report = compact_alignment.measure(local, 1)
    for name, prefix_bytes in (("full", 336), ("compact", 96)):
        assert report[name]["verified_prefix_cells"] == 42
        assert report[name]["prefix_storage_bytes"] == prefix_bytes
        assert report[name]["local_storage_bytes"] == 2 * 7 * 9 * 8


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


def test_discount_breaks_an_axial_tie_and_changes_only_one_stopping_edge(monkeypatch):
    a = torch.tensor([[0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 0]], dtype=torch.float32)[..., None]
    b = torch.tensor([[0, 1, 2], [0, 1, 0], [0, 0, 0]], dtype=torch.float32)[..., None]
    trace = alignment_trace(a, b)
    paths, lengths = _compare(trace.deltas)
    assert torch.equal(paths, trace.paths) and torch.equal(lengths, trace.lengths)
    assert lengths.tolist() == [4, 4, 3]
    assert paths[0, :4].tolist() == [[0, 0], [1, 1], [2, 1], [2, 2]]
    assert paths[1, :4].tolist() == [[0, 0], [1, 1], [2, 1], [3, 1]]
    assert paths[2, :3].tolist() == [[0, 0], [1, 1], [2, 2]]

    # At (2,1) only lane 0 prefers the right edge. Lane 1 already broke
    # an exact axial tie at (1,1), and lane 2 took a three-way tie.
    diag, down, right = trace.successors[0, 2].tolist()
    assert right == _DISCOUNT < down == 1 < diag
    assert trace.margins[0, 2] == 1 - _DISCOUNT
    assert trace.successors[1, 1].tolist() == [2 * _DISCOUNT, _DISCOUNT, _DISCOUNT]
    assert trace.successors[2, 1].tolist() == [0, 0, 0]

    # Simply transposing a tall grid reverses the priority of the tied axes.
    swapped, count = compact(trace.deltas[1:2].transpose(1, 2))
    assert swapped[0, : count[0]].flip(-1).tolist() == [[0, 0], [1, 1], [1, 2]]

    audit = PrefixAudit(torch.empty_like(trace.costs))
    with monkeypatch.context() as fault:
        fault.setattr(compact_alignment, "_DISCOUNT", 1.0)
        wrong, counts = compact(trace.deltas, audit=audit)
        assert audit.grid[0, 3, 1] == audit.grid[0, 2, 2] == 1 < audit.grid[0, 3, 2]
        assert torch.equal(counts, lengths)
        assert torch.equal(wrong, paths[[1, 1, 2]])

    order = [2, 0, 1, 0]
    restored, counts = compact(trace.deltas[order])
    production, valid = align(a[order], b[order])
    assert torch.equal(restored, production) and torch.equal(restored, paths[order])
    assert torch.equal(counts, valid) and torch.equal(counts, lengths[order])


def test_first_edge_outside_a_width_one_band():
    local = torch.ones(1, 4, 5, dtype=torch.float64)
    local[:, 1] = 0
    paths, lengths = _compare(local)
    # Reverse traceback and forced completion both include (3,4).
    assert paths[0, : lengths[0]].tolist() == [[0, 0], [1, 1], [1, 2], [1, 3], [1, 4]]
    assert storage(1, 4, 5) == {
        "local": 160, "full_prefix": 160, "compact_prefix": 64, "path_and_length": 136,
    }
