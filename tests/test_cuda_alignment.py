"""Device checks for two walks that diverge and then reconverge."""

from unittest.mock import patch

import pytest
import torch

from benchmarks.cuda_walk import _expect_walks
from test_alignment import _check_transitions, _walk
from test_cuda import _DeviceWatch
from torchzimtohrli import _alignment
from torchzimtohrli._alignment import AlignmentTrace, align, alignment_trace

# Extend the three-frame precision witness in test_alignment by one frame.
# Both five-point paths end at (3, 2). Length and endpoints cannot tell
# which of the two axial successors of (1, 1) was chosen.
_EXPECTED = (
    [[0, 0], [1, 1], [2, 2], [3, 3]],
    [[0, 0], [1, 1], [2, 1], [2, 2], [3, 2]],
    [[0, 0], [1, 1], [1, 2], [2, 2], [3, 2]],
)


def _exercise(device):
    # Only one of 128 bins is active. Interleaving the pair gives both
    # inputs a noncontiguous layout on the target device.
    frames = torch.zeros(3, 4, 128, 2, dtype=torch.float32)
    frames[1:, :, 0, 0] = torch.tensor([0, 0, 4, 0])
    frames[1:, :, 0, 1] = torch.tensor([[0, 3, 1, 1], [0, 3, 1 - 2**-24, 1]])
    results = []
    for order in ([0, 1, 2], [2, 0, 2, 1], [2]):
        pair = frames[order].to(device)
        reference, estimate = pair.unbind(-1)
        with _DeviceWatch(device) as watch:
            paths, lengths = align(reference, estimate)
            trace = alignment_trace(reference, estimate)
        assert watch.scalar_reads == 0
        assert all(t.device == device for t in (paths, lengths, *trace))
        assert trace.costs.dtype == trace.successors.dtype == torch.float64
        # All host inspection starts after both on-device walks finish.
        assert torch.equal(pair.cpu(), frames[order])
        replay = AlignmentTrace(*(t.cpu() for t in trace))
        actual = replay._replace(paths=paths.cpu(), lengths=lengths.cpu())
        for lane, case in enumerate(order):
            _check_transitions(actual, lane)
            n = actual.lengths[lane].item()
            assert actual.paths[lane, :n].tolist() == _EXPECTED[case], (device, order, lane)
            gap = actual.margins[lane, 1].item()
            if case == 2:
                assert 3e-8 < gap < 4e-8
            else:
                assert gap == 0
        assert torch.equal(actual.paths, replay.paths)
        assert torch.equal(actual.lengths, replay.lengths)
        results.append(actual)

    # Narrow only the interior prefix costs on the device. The resulting
    # tie changes one point, preserving the length and the last point.
    narrowed = trace.costs[0].clone()
    narrowed[1:, 1:] = narrowed[1:, 1:].float()
    wrong = _walk(narrowed.tolist())
    assert wrong == _EXPECTED[1]
    solo = results[-1]
    mutant = solo.paths.clone()
    mutant[0, : len(wrong)] = torch.tensor(wrong)
    with pytest.raises(AssertionError, match="wrong successor at lane 0, step 1"):
        _check_transitions(solo._replace(paths=mutant), 0)
    _check_transitions(solo, 0)
    return results


def test_cpu_alignment_controls():
    _exercise(torch.device("cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable, CUDA alignment checks remain unmeasured: https://github.com/turian/torchzimtohrli/issues/22")
def test_cuda_alignment_controls():
    cpu = _exercise(torch.device("cpu"))
    gpu = _exercise(torch.device("cuda", torch.cuda.current_device()))
    for host, device in zip(cpu, gpu, strict=True):
        assert torch.equal(host.paths, device.paths)
        assert torch.equal(host.lengths, device.lengths)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("lanes,frames,walks", [(29, 681, 1), (28, 682, 1), (29, 682, 0)])
def test_walk_dispatch_at_long_input_boundary(lanes, frames, walks):
    # All three grids fit. Above 28 lanes check_extent caps inputs at
    # 384,000 samples (681 frames at 564 samples/frame), down from 816,000.
    a = torch.zeros((lanes, frames, 128), device="cuda")
    with patch.object(_alignment, "_rolling", wraps=_alignment._rolling) as rolling:
        with _expect_walks(walks):
            paths, lengths = align(a, a, fused=True)
    assert rolling.call_count == 1 - walks
    assert (lengths == frames).all()
    diagonal = torch.arange(frames, device=a.device)
    assert (paths[:, :frames] == diagonal[None, :, None]).all()
