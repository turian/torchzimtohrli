"""Require every prefix and path decision before timing the experimental walk."""

import pytest
import torch

from benchmarks.cuda_walk import _check, cuda_walk
from test_alignment import _prefix, _walk
from test_cuda import _DeviceWatch
from torchzimtohrli._alignment import alignment_trace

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
