"""Small on-device checks. The named GPU census is a separate release gate."""

from itertools import zip_longest

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from tools.probe_gradients import waveform_pair
from torchzimtohrli._api import distance, distance_batch
from torchzimtohrli._api import _diagnose
from torchzimtohrli._perceptual import scale_fingerprint
from torchzimtohrli.functional import zimtohrli

# Existing development smoke threshold for distances. This sets no release budget.
_DISTANCE_ATOL = 1e-4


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


def _decisions(trace):
    scale = scale_fingerprint(trace.reference, trace.estimate)
    return zip(
        scale.indices.tolist(), scale.branch.tolist(),
        trace.paths.tolist(), trace.lengths.tolist(), strict=True,
    )


def _compare_decisions(cpu, cuda, order):
    for lane, (expected, actual) in enumerate(zip(_decisions(cpu), _decisions(cuda), strict=True)):
        row, channel = divmod(lane, cpu.distances.size(1))
        where = f"order={order} pair={order[row]} channel={channel}"
        for stage, left, right in zip(("max winners", "scale branch"), expected[:2], actual[:2]):
            assert left == right, f"{where} {stage} CPU={left} CUDA={right}"
        # A premature stop differs at the first missing coordinate. Ignore padding.
        cpu_path, n = expected[2:]
        gpu_path, m = actual[2:]
        for step, (left, right) in enumerate(zip_longest(cpu_path[:n], gpu_path[:m])):
            assert left == right, f"{where} step={step} CPU={left} CUDA={right}"
        assert n == m, f"{where} path length CPU={n} CUDA={m}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable, CUDA parity checks remain unmeasured: https://github.com/turian/torchzimtohrli/issues/22")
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
        active = g[order.index(0), 0]
        assert active.abs().amax() > 0
        assert g.count_nonzero() == active.count_nonzero(), f"gradient leaked for order={order}"
        assert torch.equal(before[0], gpu_a) and torch.equal(before[1], gpu_b)
        with torch.no_grad():
            cpu = _diagnose(cpu_a, cpu_b)
            cuda = _diagnose(gpu_a, gpu_b)
        _compare_decisions(cpu, cuda, order)
        torch.testing.assert_close(
            scores.cpu(), cpu.distances, rtol=0, atol=_DISTANCE_ATOL,
            msg=lambda failure: f"order={order} per-channel distance\n{failure}",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable, CUDA parity checks remain unmeasured: https://github.com/turian/torchzimtohrli/issues/22")
@torch.no_grad()
def test_cuda_strided_stereo_matches_standalone_cpu_and_preserves_operand_roles():
    device = torch.device("cuda", torch.cuda.current_device())
    a, x = waveform_pair(96)
    reference = torch.stack((a, x))
    estimates = torch.stack((x, x, a, torch.zeros_like(x))).reshape(2, 2, -1)
    alone = torch.stack([distance(reference, y, reduction="none") for y in estimates])
    # The changed channel switches sides. Folding before checking could conceal a swap.
    assert alone[0, 0] > alone[0, 1] and alone[1, 1] > alone[1, 0]
    order = [1, 0, 1]
    expected = alone[order]

    # Slice *after* transfer. Copying a CPU view may materialize a contiguous tensor.
    # Out-of-domain neighbors also expose code that ignores the sample stride.
    rows = torch.cat((reference[None], estimates[order]))
    storage = torch.stack((rows, torch.full_like(rows, 2)), dim=-1).to(device)
    before = storage.clone()
    target = storage[0, ..., 0].expand(len(order), -1, -1)
    preds = storage[1:, ..., 0]
    assert target.stride(0) == 0 and target.stride(-1) == preds.stride(-1) == 2

    with _DeviceWatch(device) as watch:
        functional = zimtohrli(preds=preds, target=target)
        channels = distance_batch(target, preds, reduction="none")
        mean = distance_batch(target, preds, reduction="mean")
        rms = distance_batch(target, preds, reduction="rms")
    assert watch.scalar_reads <= 4 * 5
    assert torch.equal(storage, before)
    torch.testing.assert_close(functional, channels, rtol=0, atol=0)
    for name, actual, wanted in (
        ("channels", channels, expected),
        ("mean", mean, expected.mean(-1)),
        ("rms", rms, expected.square().mean(-1).sqrt()),
    ):
        assert actual.device == device, name
        torch.testing.assert_close(
            actual.cpu(), wanted, rtol=0, atol=_DISTANCE_ATOL,
            msg=lambda failure: f"order={order} {name} against CPU single pairs\n{failure}",
        )

    # Valid distances may be symmetric. Use invalid samples to distinguish roles.
    invalid = storage[1:, ..., 1]
    with pytest.raises(ValueError, match="estimate samples must lie.*preds = estimate"):
        zimtohrli(preds=invalid, target=target)
    with pytest.raises(ValueError, match="reference samples must lie.*target = reference"):
        zimtohrli(preds=preds, target=invalid)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_offset_pulse_train_follows_google_path():
    # Static SSE2 reproduction and the old extra (11, 10) step on A100:
    # https://github.com/turian/verifyzimtohrli/issues/199#issuecomment-7749713438
    t = torch.arange(8192, device="cuda")[None, None]
    reference = (t % 573 == 0).float() * 0.5
    estimate = ((t + 286) % 573 == 0).float() * 0.5
    trace = _diagnose(reference, estimate)
    expected = [[i, i] for i in range(12)] + [[12, 11], [12, 12], [13, 12], [13, 13], [14, 13]]
    assert trace.lengths.item() == len(expected)
    assert trace.paths[0, :len(expected)].tolist() == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.no_grad()
def test_cuda_coefficients_and_energy_match_cpu_bit_exact(monkeypatch):
    from torchzimtohrli import _filterbank

    cpu = torch.device("cpu")
    cuda = torch.device("cuda", torch.cuda.current_device())
    host_coeff = _filterbank._coefficients(cpu)
    gpu_coeff = _filterbank._coefficients(cuda)
    for field in host_coeff._fields:
        assert torch.equal(
            getattr(gpu_coeff, field).cpu().view(torch.int32),
            getattr(host_coeff, field).view(torch.int32),
        ), field

    # Deterministic T=4097 waveform exercising multi-frame overlap and band-127 decay.
    t = torch.arange(4097, dtype=torch.float32)
    ref = ((-1.0) ** t) * torch.exp(-t / 600.0) * 0.5
    ref[1284] = 0.9
    est = ref.clone()
    est[2000:] += 1e-4 * torch.sin(t[2000:] * 0.3)
    ref_b, est_b = ref[None, None], est[None, None]
    cpu_trace = _diagnose(ref_b, est_b)
    gpu_trace = _diagnose(ref_b.to(cuda), est_b.to(cuda))
    assert torch.equal(gpu_trace.drive.cpu().view(torch.int32), cpu_trace.drive.view(torch.int32))
    assert torch.equal(gpu_trace.energy.cpu().view(torch.int32), cpu_trace.energy.view(torch.int32))

    # Planted negative control: reverting _exp_f32 to float32 exp reintroduces
    # CUDA-vs-CPU coefficient cancellation drift and energy drift.
    with monkeypatch.context() as patch:
        patch.setattr(_filterbank, "_exp_f32", lambda value: value.exp())
        drifted_coeff = _filterbank._coefficients(cuda)
        drifted_trace = _diagnose(ref_b.to(cuda), est_b.to(cuda))
    assert not torch.equal(
        drifted_coeff.complement.cpu().view(torch.int32),
        host_coeff.complement.view(torch.int32),
    )
    assert not torch.equal(
        drifted_trace.energy.cpu().view(torch.int32),
        cpu_trace.energy.view(torch.int32),
    )

    restored_trace = _diagnose(ref_b.to(cuda), est_b.to(cuda))
    assert torch.equal(restored_trace.energy.cpu().view(torch.int32), cpu_trace.energy.view(torch.int32))
