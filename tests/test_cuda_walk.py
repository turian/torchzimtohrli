"""Check the shipped CUDA walk against eager and scalar alignment."""

import contextlib
import runpy
import sys

import pytest
import torch

from benchmarks.cuda_walk import _check, _time
from test_alignment import _prefix, _walk
from test_cuda import _DeviceWatch
from torchzimtohrli import _alignment, _cuda_fused
from torchzimtohrli._alignment import _cuda_walk as cuda_walk
from torchzimtohrli._alignment import align, alignment_trace

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def _ties():
    a = torch.tensor([[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 4, 0]], dtype=torch.float32)
    b = torch.tensor([[0, 0, 0, 0], [0, 3, 1, 1], [0, 3, 1 - 2**-24, 1]])
    return alignment_trace(a[..., None], b[..., None])


def test_gate_rejects_changed_successor_with_equal_lengths_and_endpoints():
    trace = _ties()
    expected = trace.paths, trace.lengths, trace.costs
    assert trace.paths[:, 2].tolist() == [[2, 2], [2, 1], [1, 2]]
    wrong = trace.paths.clone()
    wrong[2, 2] = wrong[1, 2]
    with pytest.raises(RuntimeError, match=r"path mismatch at \(2, 2, 0\).*successors=.*margin="):
        _check(expected, (wrong, trace.lengths, trace.costs))
    _check(expected, expected)
    with pytest.raises(ValueError, match="strided CUDA"):
        cuda_walk(trace.deltas)
    with pytest.raises(ValueError, match="bounded walk"):
        cuda_walk(torch.zeros(1, 1448, 2, dtype=torch.float64))


def test_gate_gives_no_successor_hint_in_path_padding():
    trace = _ties()
    expected = trace.paths, trace.lengths, trace.costs
    lane = trace.lengths.argmin().item()
    length = trace.lengths[lane].item()
    assert length + 1 < trace.paths.size(1)
    # The first padding cell follows the last corner, which has no successors anyway.
    # Later padding cells follow a zero cell, so they would invite a misleading hint.
    for step in range(length, trace.paths.size(1)):
        wrong = trace.paths.clone()
        wrong[lane, step] = 1
        with pytest.raises(RuntimeError, match=rf"path mismatch at \({lane}, {step}, 0\)") as error:
            _check(expected, (wrong, trace.lengths, trace.costs))
        assert "successors" not in str(error.value)


def test_walk_caps_grid_before_materializing_any_broadcast_view():
    assert _alignment._fits_walk(64, 681, 681)
    assert _alignment._fits_walk(14, 1447, 1447)
    for shape in [(65, 2, 2), (64, 681, 682), (15, 1447, 1447)]:
        with pytest.raises(ValueError, match="bounded walk"):
            cuda_walk(torch.zeros(1, dtype=torch.float64).expand(shape))


def test_benchmark_is_blocked_where_the_kernel_does_not_compile(monkeypatch, capsys):
    def broken(device, walk):
        raise RuntimeError("planted compile error")

    # The benchmark reaches the kernels before it needs a real device.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor: tensor[:1, :3])
    monkeypatch.setattr(_cuda_fused, "_kernels", broken)
    monkeypatch.setattr(sys, "argv", ["cuda_walk", "--batch", "16"])
    monkeypatch.delitem(sys.modules, "benchmarks.cuda_walk")
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("benchmarks.cuda_walk", run_name="__main__")
    out, err = capsys.readouterr()
    assert (stopped.value.code, out) == (2, "")
    assert err == "BLOCKED: cannot compile the CUDA walk here: planted compile error\n"


@cuda
def test_kernel_timing_rejects_silent_fallback_after_warmup():
    frames = torch.zeros((1, 4, 128), device="cuda")
    expected = align(frames, frames)
    routes = iter((True, False))
    with pytest.raises(RuntimeError, match="expected 1 CUDA walk launches, observed 0"):
        _time(lambda: align(frames, frames, fused=next(routes)), expected, 1, walks=1)


@cuda
def test_fused_alignment_rejects_changed_axial_tie_and_recovers(monkeypatch):
    a = torch.zeros((2, 4, 128), device="cuda")
    b = torch.zeros_like(a)
    a[0, 2:, 0] = 1
    b[0, 1, 0] = 1
    expected = align(a, b)
    assert expected[0][0, :4].tolist() == [[0, 0], [1, 1], [2, 1], [3, 1]]
    _check(expected, align(a, b, fused=True))
    original = _alignment._local_grid

    def shifted(reference, estimate):
        # Give one cell the delta of the neighbouring estimate frame.
        grid = original(reference, estimate)
        grid[estimate[:, 1, 0] == 1, 2, 1] = 1
        return grid

    with monkeypatch.context() as fault:
        fault.setattr(_alignment, "_local_grid", shifted)
        wrong, lengths = align(a, b, fused=True)
        assert wrong[0, :4].tolist() == [[0, 0], [1, 1], [1, 2], [1, 3]]
        assert torch.equal(lengths, expected[1]) and torch.equal(wrong[1], expected[0][1])
        with pytest.raises(RuntimeError, match=r"path mismatch at \(0, 2, 0\)"):
            _check(expected, (wrong, lengths))
        # The fault must be unreachable in eager, gradient and other feature layouts.
        _check(expected, align(a, b))
        _check(expected, align(a.detach().requires_grad_(), b, fused=True))
        _check(expected, align(a[..., :1], b[..., :1], fused=True))
        # A one-cell batch shortfall splits across bounded walks; a single-lane
        # shortfall must switch to rolling before the faulty grid.
        fault.setattr(_alignment, "_MAX_GRID_CELLS", 2 * 4 * 4 - 1)
        chunked_wrong, chunked_lengths = align(a, b, fused=True)
        assert torch.equal(chunked_wrong, wrong) and torch.equal(chunked_lengths, lengths)
        fault.setattr(_alignment, "_MAX_GRID_CELLS", 4 * 4 - 1)
        _check(expected, align(a, b, fused=True))
    _check(expected, align(a, b, fused=True))


@cuda
def test_kernel_rejects_rounded_tie_and_restores_on_distinct_stream():
    trace = _ties()
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.stream(torch.cuda.Stream()):
        local = torch.stack((trace.deltas, trace.deltas), dim=-1).to(device)[..., 0]
        expected = tuple(x.to(device) for x in (trace.paths, trace.lengths, trace.costs))
        with _DeviceWatch(device) as watch:
            actual = cuda_walk(local, audit=True)
        assert watch.scalar_reads == 0
        _check(expected, actual)
        wrong = local.clone()
        wrong[2, 1, 2] = 1.0
        with pytest.raises(RuntimeError, match=r"path mismatch at \(2, 2, 0\)"):
            _check(expected, cuda_walk(wrong, audit=True))
        _check(expected[:2], cuda_walk(local)[:2])
        order = [2, 0, 2, 1]
        _check(tuple(x[order] for x in expected), cuda_walk(local[order], audit=True))
        torch.testing.assert_close(local.cpu(), trace.deltas, atol=0, rtol=0, equal_nan=True)


@cuda
@pytest.mark.parametrize("rows,cols", [(1, 7), (5, 1), (4, 7), (7, 4), (257, 9), (1447, 2)])
def test_all_prefixes_and_first_edge_against_scalar_walk(rows, cols):
    local = torch.rand((2, rows, cols), dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    local[0].zero_()
    paths, lengths, costs = (value.cpu() for value in cuda_walk(local.cuda(), audit=True))
    for lane, deltas in enumerate(local.tolist()):
        expected = _prefix(deltas)
        assert costs[lane].tolist() == expected
        path = _walk(expected)
        assert lengths[lane] == len(path)
        assert paths[lane, :len(path)].tolist() == path
        assert not paths[lane, len(path):].any()


def _order_tie():
    """Frames where adding the same squares in another order changes the path."""
    words = """
        3f28a547 3ec5a511 415ac7f9 4156927d 419e917f 4052d0bd 3ff7f212 40949ae5
        3faf69c5 3fe43997 41759af1 412a2b9b 3f576be2 4182b317 41934cce 40c5cd8d
        418c0ece 416c39f0 410c2c0a 413fe5d6 40a91c69 40913d4c 404800da 40611538
    """.split()
    palette = torch.tensor([int(word, 16) for word in words]).int().view(torch.float32).view(3, 8)
    palette = torch.nn.functional.pad(palette, (0, 120))
    return palette[[1, 0, 1, 0, 1]][None], palette[[1, 1, 2, 2, 1]][None]


@cuda
@pytest.mark.parametrize("fused", [False, True])
def test_addition_order_tie_follows_the_cpu_path(fused):
    a, b = _order_tie()
    paths, lengths = align(a.cuda(), b.cuda(), fused=fused)
    assert paths[0, : lengths[0]].tolist() == [[0, 0], [1, 1], [2, 1], [3, 2], [4, 3]]


@cuda
def test_both_cuda_sums_add_in_googles_order():
    generator = torch.Generator().manual_seed(491)
    a, b = torch.rand((2, 3, 24, 128), generator=generator) * 30 - 15
    squares = (a[:, 1:, None] - b[:, None, 1:]).double().square()
    totals = [squares[..., lane].clone() for lane in range(4)]
    for k in range(4, 128):
        totals[k % 4] += squares[..., k]
    expected = (totals[0] + totals[2]) + (totals[1] + totals[3])
    powered = expected.cuda().pow_(_alignment._POWER)
    assert torch.equal(_alignment._local_grid(a.cuda(), b.cuda())[:, 1:, 1:], powered)
    diff = (a[:, 1:, None] - b[:, None, 1:]).double().cuda()
    assert torch.equal(_alignment._google_sum(diff).cpu(), expected)
    # Torch's own sum differs on these cells, so the check can fail.
    assert not torch.equal(squares.cuda().sum(dim=-1).cpu(), expected)
