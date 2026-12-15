"""Small row-major CPU controls, independent of the batched traversal."""

import itertools
import math
import sys
from ctypes import c_float

import pytest
import torch

from torchzimtohrli._alignment import align, alignment_trace


def _scalar(a, b, *, discount=0.90394786214451761, power=c_float(0.32264042946823823).value):
    """Compute one complete grid first, then inspect it from the origin."""
    rows, cols = len(a), len(b)
    deltas = [[math.nan] * cols for _ in range(rows)]
    costs = [[sys.float_info.max] * cols for _ in range(rows)]
    costs[0][0] = 0.0
    for i in range(1, rows):
        for j in range(1, cols):
            squares = [c_float(x - y).value ** 2 for x, y in zip(a[i], b[j], strict=True)]
            d = deltas[i][j] = sum(squares) ** power
            costs[i][j] = min(
                costs[i - 1][j - 1] + discount * d,
                costs[i - 1][j] + d,
                costs[i][j - 1] + d,
            )

    i = j = 0
    path = [[0, 0]]
    while i + 1 < rows and j + 1 < cols:
        i, j = min(
            [(i + 1, j + 1), (i + 1, j), (i, j + 1)],
            key=lambda pair: costs[pair[0]][pair[1]],
        )
        path.append([i, j])
    return deltas, costs, path


@pytest.mark.parametrize("rows,cols", [(1, 1), (1, 6), (5, 1), (2, 2), (3, 8), (8, 3), (9, 9)])
def test_rolling_matches_full_grid(rows, cols):
    gen = torch.Generator().manual_seed(900)
    a = torch.randn(3, rows, 128, generator=gen)
    b = torch.randn(3, cols, 128, generator=gen)
    trace = alignment_trace(a, b)
    paths, lengths = align(a, b)
    assert torch.equal(paths, trace.paths) and torch.equal(lengths, trace.lengths)
    assert paths.dtype == lengths.dtype == torch.long
    for lane in range(3):
        deltas, costs, expected = _scalar(a[lane].tolist(), b[lane].tolist())
        for actual, oracle in [(trace.deltas[lane], deltas), (trace.costs[lane], costs)]:
            torch.testing.assert_close(
                actual, torch.tensor(oracle, dtype=torch.float64),
                rtol=5e-15, atol=0, equal_nan=True,
            )
        assert lengths[lane].item() == len(expected)
        assert paths[lane, : len(expected)].tolist() == expected
        assert not paths[lane, len(expected) :].any()
        assert torch.isnan(trace.margins[lane, len(expected) - 1 :]).all()


def test_every_binary_one_bin_pair_through_six_frames():
    # The top and left borders never use frame 0. Fix it at zero, then
    # exhaust the remaining 3,969 combinations in 36 small tensor batches.
    for rows, cols in itertools.product(range(1, 7), repeat=2):
        words = itertools.product((0.0, 1.0), repeat=rows + cols - 2)
        pairs = [([0.0, *w[: rows - 1]], [0.0, *w[rows - 1 :]]) for w in words]
        a, b = (torch.tensor(frames).unsqueeze(-1) for frames in zip(*pairs, strict=True))
        paths, lengths = align(a, b)
        actual = [p[:n] for p, n in zip(paths.tolist(), lengths.tolist(), strict=True)]
        expected = [_scalar(x, y)[2] for x, y in zip(a.tolist(), b.tolist(), strict=True)]
        assert actual == expected, (rows, cols)


def test_supplied_spectrograms_distinguish_walk_ties_and_first_edge():
    # Independent V09 examples. All-zero frames give an exact three-way
    # tie. In the second lane a reverse traceback would visit (2,2).
    a = torch.tensor([[0, 0, 0], [0, 0, 8], [0, 1, 0]], dtype=torch.float32)[..., None]
    b = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=torch.float32)[..., None]
    trace = alignment_trace(a, b)
    assert trace.lengths.tolist() == [3, 3, 3]
    assert trace.paths[:, :3].tolist() == [
        [[0, 0], [1, 1], [2, 2]],
        [[0, 0], [1, 1], [1, 2]],
        [[0, 0], [1, 1], [2, 1]],
    ]
    assert trace.successors[0, 1].tolist() == [0, 0, 0]
    assert trace.margins[0, 1] == trace.margins[2, 1] == 0
    diag, down, right = trace.successors[2, 1].tolist()
    assert down == right < diag

    # Reverse from the corner of lane 1, charging each step's actual cost.
    d = trace.deltas[1, 2, 2].item()
    c = trace.costs[1]
    assert c[1, 1] + 0.90394786214451761 * d < min(c[1, 2], c[2, 1]) + d
    assert trace.paths[1, 2].tolist() != [2, 2]


def test_different_lane_lengths_and_order():
    # Lane 1 moves two rows away from the diagonal. A width-one band and a
    # shared path would both miss this sequence.
    a = torch.tensor([[0] * 5, [0, 0, 0, 1, 0]], dtype=torch.float32)[..., None]
    b = torch.tensor([[0] * 5, [0, 1, 2, 0, 0]], dtype=torch.float32)[..., None]
    paths, lengths = align(a, b)
    assert lengths.tolist() == [5, 6]
    assert paths[1, :6].tolist() == [[0, 0], [1, 1], [2, 1], [3, 1], [3, 2], [4, 3]]
    order = [1, 0, 1]
    permuted, counts = align(a[order], b[order])
    assert torch.equal(permuted, paths[order]) and torch.equal(counts, lengths[order])
    for lane in range(2):
        single, count = align(a[lane : lane + 1], b[lane : lane + 1])
        assert torch.equal(single[0], paths[lane]) and count[0] == lengths[lane]


def test_discount_and_power_change_successors():
    a = torch.zeros(1, 4, 1)
    b = torch.tensor([0.0, 1.0, 3.0, 0.0]).reshape_as(a)
    paths, lengths = align(a, b)
    expected = [[0, 0], [1, 1], [2, 1], [2, 2], [3, 3]]
    assert lengths.item() == len(expected) and paths[0, :5].tolist() == expected
    for mutation in ({"discount": 1.0}, {"power": 0.5}):
        _, _, wrong = _scalar(a[0].tolist(), b[0].tolist(), **mutation)
        assert wrong != expected


def test_near_tie_and_round_before_widening():
    a = torch.tensor([[0, 0, 1], [0, 2**24, 0]], dtype=torch.float32)[..., None]
    b = torch.tensor([[0, 0, -1 + 2**-24], [0, -1, 0]], dtype=torch.float32)[..., None]
    trace = alignment_trace(a, b)
    assert trace.paths[0, 2].tolist() == [1, 2]
    assert 0 < trace.margins[0, 1] < 1e-7
    power = c_float(0.32264042946823823).value
    assert trace.deltas[1, 1, 1].item() == pytest.approx((2**48) ** power, rel=1e-14)
    assert not math.isclose(trace.deltas[1, 1, 1].item(), ((2**24 + 1) ** 2) ** power)


def test_empty_and_mismatched_grids():
    x = torch.zeros(1, 3, 2)
    for empty in (x[:, :0], x[:0], x[:, :, :0]):
        with pytest.raises(ValueError, match="nonempty"):
            align(empty, empty)
    with pytest.raises(ValueError, match="matching lanes and features"):
        align(x, x[:, :, :1])
    with pytest.raises(TypeError, match="float32"):
        align(x, x.double())
