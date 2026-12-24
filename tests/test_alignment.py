"""Small row-major CPU controls, independent of the batched traversal."""

import itertools
import math
import sys
from ctypes import c_float

import pytest
import torch

from torchzimtohrli import _alignment, zimtohrli
from torchzimtohrli._api import distance
from torchzimtohrli._api import _diagnose
from torchzimtohrli._alignment import align, alignment_trace
from torchzimtohrli._nsim import nsim


_DISCOUNT = 0.90394786214451761


def _scalar(a, b, *, discount=_DISCOUNT, power=c_float(0.32264042946823823).value):
    """Compute one complete grid first, then inspect it from the origin."""
    rows, cols = len(a), len(b)
    deltas = [[math.nan] * cols for _ in range(rows)]
    for i in range(1, rows):
        for j in range(1, cols):
            squares = [c_float(x - y).value ** 2 for x, y in zip(a[i], b[j], strict=True)]
            deltas[i][j] = sum(squares) ** power
    costs = _prefix(deltas, discount)
    return deltas, costs, _walk(costs)


def _prefix(deltas, discount=_DISCOUNT):
    rows, cols = len(deltas), len(deltas[0])
    costs = [[sys.float_info.max] * cols for _ in range(rows)]
    costs[0][0] = 0.0
    for i in range(1, rows):
        for j in range(1, cols):
            d = deltas[i][j]
            costs[i][j] = min(
                costs[i - 1][j - 1] + discount * d,
                costs[i - 1][j] + d,
                costs[i][j - 1] + d,
            )
    return costs


def _walk(costs):
    rows, cols = len(costs), len(costs[0])
    i = j = 0
    path = [[0, 0]]
    while i + 1 < rows and j + 1 < cols:
        i, j = min(
            [(i + 1, j + 1), (i + 1, j), (i, j + 1)],
            key=lambda pair: costs[pair[0]][pair[1]],
        )
        path.append([i, j])
    return path


def _check_transitions(trace, lane):
    # Replay *identical* local costs to isolate recurrence and walk errors
    # from last-bit differences in the reduction over features.
    costs = _prefix(trace.deltas[lane].tolist())
    assert trace.costs[lane].tolist() == costs
    expected = _walk(costs)
    assert trace.lengths[lane].item() == len(expected)
    path = trace.paths[lane, : len(expected)].tolist()
    assert path[0] == [0, 0]
    for step, (i, j) in enumerate(expected[:-1]):
        candidates = [costs[i + 1][j + 1], costs[i + 1][j], costs[i][j + 1]]
        best, second, _ = sorted(candidates)
        gap = second - best
        assert trace.successors[lane, step].tolist() == candidates, (lane, step)
        assert trace.margins[lane, step].item() == gap, (lane, step)
        assert path[step + 1] == expected[step + 1], (
            f"wrong successor at lane {lane}, step {step}, {i=}, {j=}, {candidates=}, {gap=}"
        )
    terminal = len(expected) - 1
    assert torch.isnan(trace.successors[lane, terminal:]).all()
    assert torch.isnan(trace.margins[lane, terminal:]).all()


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
        _check_transitions(trace, lane)
        deltas, costs, expected = _scalar(a[lane].tolist(), b[lane].tolist())
        for actual, oracle in [(trace.deltas[lane], deltas), (trace.costs[lane], costs)]:
            torch.testing.assert_close(
                actual, torch.tensor(oracle, dtype=torch.float64),
                rtol=5e-15, atol=0, equal_nan=True,
            )
        assert lengths[lane].item() == len(expected)
        assert paths[lane, : len(expected)].tolist() == expected
        assert not paths[lane, len(expected) :].any()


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
    # Independent alignment-tie examples. All-zero frames give an exact three-way
    # tie. In the second lane a reverse traceback would visit (2,2).
    a = torch.tensor([[0, 0, 0], [0, 0, 8], [0, 1, 0]], dtype=torch.float32)[..., None]
    b = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=torch.float32)[..., None]
    trace = alignment_trace(a, b)
    for lane in range(3):
        _check_transitions(trace, lane)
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
    trace = alignment_trace(a, b)
    for lane in range(2):
        _check_transitions(trace, lane)
    assert lengths.tolist() == [5, 6]
    assert paths[1, :6].tolist() == [[0, 0], [1, 1], [2, 1], [3, 1], [3, 2], [4, 3]]
    order = [1, 0, 1]
    permuted, counts = align(a[order], b[order])
    assert torch.equal(permuted, paths[order]) and torch.equal(counts, lengths[order])
    for lane in range(2):
        single, count = align(a[lane : lane + 1], b[lane : lane + 1])
        assert torch.equal(single[0], paths[lane]) and count[0] == lengths[lane]


@pytest.mark.parametrize("transpose", [False, True])
def test_repeated_frames_on_both_rectangular_orientations(transpose):
    a = torch.tensor([[0, 0, 0, 1, 1, 2], [0, 0, 1, 1, 2, 2]], dtype=torch.float32)[..., None]
    b = torch.tensor([0.0, 0.0, 1.0, 2.0]).reshape(1, 4, 1).expand(2, -1, -1)
    expected = [
        [[0, 0], [1, 1], [2, 1], [3, 2], [4, 2], [5, 3]],
        [[0, 0], [1, 1], [2, 2], [3, 2], [4, 3]],
    ]
    if transpose:
        a, b = b, a
        expected = [[[j, i] for i, j in path] for path in expected]
    trace = alignment_trace(a, b)
    paths, lengths = align(a, b)
    assert lengths.tolist() == [6, 5] and torch.equal(paths, trace.paths)
    for lane, path in enumerate(expected):
        _check_transitions(trace, lane)
        assert paths[lane, : len(path)].tolist() == path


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


def test_rounding_prefix_costs_invents_an_axial_tie():
    # The two estimates differ by one binary32 step. Rounding their prefix
    # grids to binary32 hides that difference and selects the wrong axis.
    a = torch.tensor([0.0, 0.0, 4.0]).reshape(1, 3, 1).expand(2, -1, -1)
    b = torch.tensor([[0.0, 3.0, 1.0], [0.0, 3.0, 1.0 - 2**-24]])[..., None]
    trace = alignment_trace(a, b)
    paths, lengths = align(a, b)
    assert torch.equal(paths, trace.paths) and lengths.tolist() == [3, 3]
    assert paths[:, 2].tolist() == [[2, 1], [1, 2]]
    assert trace.margins[0, 1] == 0 < trace.margins[1, 1] < 4e-8
    for lane in range(2):
        _check_transitions(trace, lane)

    narrowed = trace.costs[1].clone()
    narrowed[1:, 1:] = narrowed[1:, 1:].float()
    assert narrowed[2, 1] == narrowed[1, 2]
    mutant = paths.clone()
    mutant[1, :3] = torch.tensor(_walk(narrowed.tolist()))
    with pytest.raises(AssertionError, match="wrong successor at lane 1, step 1"):
        _check_transitions(trace._replace(paths=mutant), 1)
    _check_transitions(trace, 1)


def _contiguous_cost(diff):
    return diff.square_().sum(dim=-1).pow_(_alignment._POWER)


def _left_to_right(squares):
    total = 0.0
    for square in squares:
        total += square
    return total


def _google_order(squares):
    # Google's SSE2 build adds every fourth square, then lanes 0+2 and 1+3.
    lanes = [_left_to_right(squares[lane::4]) for lane in range(4)]
    return (lanes[0] + lanes[2]) + (lanes[1] + lanes[3])


@pytest.mark.parametrize("bins", [1, 6, 8, 128])
def test_costs_add_squares_in_googles_order(bins):
    gen = torch.Generator().manual_seed(421)
    a, b = 6 + 40 * torch.rand(2, 3, 9, bins, generator=gen)
    deltas = alignment_trace(a, b).deltas[:, 1:, 1:]
    squares = (a[:, 1:, None] - b[:, None, 1:]).double().square().tolist()

    def costs(add):
        power = _alignment._POWER
        return [[[add(cell) ** power for cell in row] for row in lane] for lane in squares]

    assert deltas.tolist() == costs(_google_order)
    if bins == 128:
        assert deltas.tolist() != costs(_left_to_right)


def test_equal_costs_stay_equal_at_every_position():
    # Row lengths leave a remainder after both four-wide and eight-wide SIMD loops.
    values = [1 + k / 997 for k in range(400)]
    frames = torch.tensor(values, dtype=torch.float64)[:, None, None, None]
    expected = [math.pow(value * value, _alignment._POWER) for value in values]

    def mismatches(cost, cells):
        rows = [cost(frame.expand(1, cells, 1).clone()).flatten().tolist() for frame in frames]
        return sum(set(row) != {value} for row, value in zip(rows, expected, strict=True))

    # A one-cell tensor counts as contiguous whatever its stride, and the first
    # and last diagonals of a single pair have one cell.
    assert mismatches(_alignment._local_cost, 1) == 0
    assert mismatches(_alignment._local_cost, 21) == 0
    if torch.backends.cpu.get_cpu_capability() in ("AVX2", "AVX512"):
        assert mismatches(_contiguous_cost, 21) > 0


def test_copies_in_a_batch_follow_the_same_tied_path(monkeypatch):
    # Quiet clicks one block apart tie both axial moves. Later loud clicks turn
    # a different choice into a score change of about 0.0012.
    quiet = float.fromhex("0x1.3e154cp-19")
    reference, estimate = torch.zeros(2, 16 * 564)
    reference[[4 * 564, 5 * 564]] = quiet
    estimate[3 * 564] = 2 * quiet
    reference[7 * 564 + 31] = estimate[7 * 564 + 31] = 1
    reference[8 * 564 + 31 :: 564] = 0.25
    trace = _diagnose(reference[None, None], estimate[None, None])
    a, b = trace.scaled_reference, trace.scaled_estimate
    _, _, expected = _scalar(a[0].tolist(), b[0].tolist())
    steps = {(1, 1): "D", (1, 0): "A", (0, 1): "B"}
    assert "".join(
        steps[i - p, j - q] for (p, q), (i, j) in itertools.pairwise(expected)
    ) == "DDAABDDBDABABABABABABABA"

    def wrong_batches():
        wrong = []
        for size in range(1, 17):
            paths, lengths = align(a.expand(size, -1, -1), b.expand(size, -1, -1))
            if any(
                path[:length].tolist() != expected
                for path, length in zip(paths, lengths.tolist(), strict=True)
            ):
                wrong.append(size)
        return wrong

    def scores(size):
        return zimtohrli(estimate.expand(size, -1), reference.expand(size, -1)).tolist()

    assert wrong_batches() == []
    assert scores(3) == pytest.approx([0.03376489877700806] * 3, abs=1e-6)

    # Plant a pow that depends on position, like Torch's SIMD pow through 2.15.
    # Whole groups of eight round up by one bit and leftover elements do not.
    # Computing it here keeps the control working on every Torch version and CPU.
    cost = _alignment._cpu_cost

    def by_position(square, totals):
        costs = cost(square, totals).contiguous()
        head = costs.flatten()[: costs.numel() // 8 * 8]
        head.copy_(torch.nextafter(head, head.new_tensor(math.inf)))
        return costs

    monkeypatch.setattr(_alignment, "_cpu_cost", by_position)
    wrong = wrong_batches()
    assert wrong
    assert max(scores(wrong[0])) - min(scores(wrong[0])) > 1e-3


def test_order_of_additions_selects_googles_path(monkeypatch):
    # Repeated frames tie two routes. Adding the same squares left to right
    # changes the last bit of a cost and the tie breaks the other way.
    words = """
        3f28a547 3ec5a511 415ac7f9 4156927d 419e917f 4052d0bd 3ff7f212 40949ae5
        3faf69c5 3fe43997 41759af1 412a2b9b 3f576be2 4182b317 41934cce 40c5cd8d
        418c0ece 416c39f0 410c2c0a 413fe5d6 40a91c69 40913d4c 404800da 40611538
    """.split()
    palette = torch.tensor([int(word, 16) for word in words]).int().view(torch.float32).view(3, 8)
    a, b = palette[[1, 0, 1, 0, 1]][None], palette[[1, 1, 2, 2, 1]][None]

    def path():
        paths, lengths = align(a, b)
        return paths[0, : lengths[0]].tolist()

    assert path() == [[0, 0], [1, 1], [2, 1], [3, 2], [4, 3]]

    def left_to_right(square, _):
        costs = [
            [_left_to_right(cell) ** _alignment._POWER for cell in lane]
            for lane in square.permute(1, 2, 0).tolist()
        ]
        return torch.tensor(costs, dtype=torch.float64)

    monkeypatch.setattr(_alignment, "_cpu_cost", left_to_right)
    assert path() == [[0, 0], [1, 1], [2, 1], [3, 2], [3, 3], [4, 4]]


def test_empty_and_mismatched_grids():
    x = torch.zeros(1, 3, 2)
    for empty in (x[:, :0], x[:0], x[:, :, :0]):
        with pytest.raises(ValueError, match="nonempty"):
            align(empty, empty)
    with pytest.raises(ValueError, match="matching lanes and features"):
        align(x, x[:, :, :1])
    with pytest.raises(TypeError, match="float32"):
        align(x, x.double())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_first_edge_can_leave_a_late_transient_unmatched(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    # A common impulse sets the peak. The 32-tap FIR first sees the
    # second impulse at the start of the final 564-sample frame.
    frames = 16
    estimate = torch.zeros(frames * 564, device=device)
    estimate[31] = 1
    reference = estimate.clone()
    reference[-564 + 31] = 0.25

    trace = _diagnose(reference[None, None], estimate[None, None])
    a, b = trace.scaled_reference, trace.scaled_estimate
    assert trace.reference.max() == trace.estimate.max()
    assert torch.equal(a[:, :-1], b[:, :-1])
    assert not torch.equal(a[:, -1], b[:, -1])
    assert torch.equal(b[:, -2], b[:, -1])

    diagonal = torch.arange(frames, device=device)[None, :, None].expand(1, -1, 2)
    assert trace.lengths.item() == frames
    assert torch.equal(trace.paths[:, :frames - 1], diagonal[:, :-1])
    assert trace.paths[0, frames - 1].tolist() == [frames - 2, frames - 1]
    assert distance(reference, estimate).item() == trace.distances.item() == 0
    assert (1 - nsim(a, b, diagonal, trace.lengths)).item() > 0


def test_single_sample_emits_the_same_features_as_silence():
    signals = torch.tensor([-1.0, 0.0, 0.5, 1.0]).view(-1, 1, 1)
    trace = _diagnose(signals, torch.zeros_like(signals))
    assert trace.reference.shape == (4, 1, 128)
    assert torch.equal(trace.reference, trace.estimate)
    assert trace.energy.count_nonzero() == 0
    # One more update lets the drive reach the energy accumulator.
    longer = torch.nn.functional.pad(signals, (0, 1))
    trace = _diagnose(longer, torch.zeros_like(longer))
    assert not torch.equal(trace.reference[0], trace.estimate[0])
