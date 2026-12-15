"""Small on-device checks. The named GPU census is a separate release gate."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from tools.probe_gradients import waveform_pair
from torchzimtohrli import distance_batch
from torchzimtohrli._api import _diagnose


class _DeviceWatch(TorchDispatchMode):
    """Detect host tensor results and count scalar reads in public scoring."""

    def __init__(self, device):
        super().__init__()
        self.device = device
        self.scalar_reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.scalar_reads += 1
        result = func(*args, **(kwargs or {}))
        # torch.tensor may lift a constant on the host before copying it
        # onto the requested device. No waveform operand has been read.
        if func is torch.ops.aten.lift_fresh.default:
            return result
        for value in tree_leaves(result):
            if isinstance(value, torch.Tensor) and value.device != self.device:
                raise AssertionError(f"{func} produced a tensor on {value.device}")
        return result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable, T14 remains unmeasured")
def test_cuda_public_batch_has_no_fallback_or_per_frame_scalar_reads():
    a, x = waveform_pair(1137)
    device = torch.device("cuda", torch.cuda.current_device())
    with pytest.raises(AssertionError, match="on cpu"):
        gpu = x.to(device)
        with _DeviceWatch(device):
            gpu.cpu()

    reference = torch.stack([a, x]).expand(2, -1, -1)
    estimate = torch.stack([x, a, a / 2, x]).reshape(2, 2, -1)
    for order in ([0, 1], [1, 0], [0]):
        cpu_a, cpu_b = reference[:len(order)], estimate[order]
        gpu_a = reference[0].to(device).expand(len(order), -1, -1)
        gpu_b = cpu_b.to(device).requires_grad_()
        before = (gpu_a.clone(), gpu_b.detach().clone())
        with _DeviceWatch(device) as watch:
            scores = distance_batch(gpu_a, gpu_b, reduction="none")
        # Two validation predicates per input, one final finiteness check.
        assert watch.scalar_reads <= 5
        assert scores.device == device
        (g,) = torch.autograd.grad(scores[order.index(0), 0], gpu_b)
        torch.cuda.synchronize(device)
        assert g.device == device and torch.isfinite(g).all()
        assert g[order.index(0), 0].abs().amax() > 0
        assert torch.equal(before[0], gpu_a) and torch.equal(before[1], gpu_b)
        with torch.no_grad():
            cpu = _diagnose(cpu_a, cpu_b)
            cuda = _diagnose(gpu_a, gpu_b)
        assert torch.equal(cpu.lengths, cuda.lengths.cpu())
        for lane, n in enumerate(cpu.lengths.tolist()):
            assert torch.equal(cpu.paths[lane, :n], cuda.paths[lane, :n].cpu()), lane
        torch.testing.assert_close(scores.cpu(), cpu.distances, rtol=0, atol=1e-4)
