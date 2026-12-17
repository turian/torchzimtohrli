"""Non-default CUDA stream ordering hazard tests and negative controls.

Part of https://github.com/turian/torchzimtohrli/issues/246.

We verify that the custom NVRTC kernels in ``_cuda_fused.frontend`` and
``_alignment._cuda_walk`` execute on ``torch.cuda.current_stream(device)``
rather than stream 0, using a delayed producer (``torch.cuda._sleep`` +
``copy_``) followed by kernel execution, consumer ``clone()``, and input
overwrite (``zero_()``) with no intervening host synchronization in the direct
kernel tests. Unsynchronized cross-stream negative controls confirm that the
hazard harness detects stream-ordering violations.
"""

import pytest
import torch

from torchzimtohrli import _alignment, _cuda_fused
from torchzimtohrli.functional import zimtohrli

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")

# ~100-210 ms across current datacenter GPUs; well above warmed-up launch latency.
SLEEP_CYCLES = 300_000_000


def _device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def _waveform_pair(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(246)
    target = (torch.rand(4, 4513, generator=g) - 0.5).to(device)
    preds = (torch.rand(4, 4513, generator=g) - 0.5).to(device)
    return preds, target


def _pcm_batch(device: torch.device) -> torch.Tensor:
    preds, target = _waveform_pair(device)
    return torch.cat((target, preds), dim=0).contiguous()


def _local_costs(device: torch.device) -> torch.Tensor:
    g = torch.Generator().manual_seed(246)
    local = torch.rand(4, 32, 32, generator=g, dtype=torch.float64)
    local[:, 1:, 1:] += 0.5
    # Penalize the diagonal so the golden path diverges from the all-zeros diagonal walk.
    diag = torch.arange(1, 32)
    local[:, diag, diag] = 10.0
    return local.to(device)


@cuda
@torch.no_grad()
def test_frontend_runs_on_current_non_default_stream():
    device = _device()
    pcm_src = _pcm_batch(device)
    golden_drive, golden_energy = _cuda_fused.frontend(pcm_src)
    assert torch.isfinite(golden_energy).all() and golden_energy.count_nonzero() > 0

    pcm = torch.zeros_like(pcm_src)
    torch.cuda.synchronize(device)

    stream_a = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream_a):
        torch.cuda._sleep(SLEEP_CYCLES)
        pcm.copy_(pcm_src)
        drive, energy = _cuda_fused.frontend(pcm)
        captured_drive = drive.clone()
        captured_energy = energy.clone()
        pcm.zero_()
    stream_a.synchronize()

    assert torch.equal(captured_drive, golden_drive)
    assert torch.equal(captured_energy, golden_energy)


@cuda
@torch.no_grad()
def test_frontend_unsynced_cross_stream_negative_control():
    device = _device()
    pcm_src = _pcm_batch(device)
    golden_drive, golden_energy = _cuda_fused.frontend(pcm_src)
    assert torch.isfinite(golden_energy).all() and golden_energy.count_nonzero() > 0

    pcm = torch.zeros_like(pcm_src)
    torch.cuda.synchronize(device)

    stream_a = torch.cuda.Stream(device=device)
    stream_b = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream_a):
        torch.cuda._sleep(SLEEP_CYCLES)
        pcm.copy_(pcm_src)
    with torch.cuda.stream(stream_b):
        raced_drive, raced_energy = _cuda_fused.frontend(pcm)
    torch.cuda.synchronize(device)

    assert not torch.equal(raced_drive, golden_drive)
    assert not torch.equal(raced_energy, golden_energy)


@cuda
@torch.no_grad()
def test_cuda_walk_runs_on_current_non_default_stream():
    device = _device()
    local_src = _local_costs(device)
    golden_paths, golden_lens, _ = _alignment._cuda_walk(local_src)
    assert (golden_lens > local_src.shape[1]).all()

    local = torch.zeros_like(local_src)
    torch.cuda.synchronize(device)

    stream_a = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream_a):
        torch.cuda._sleep(SLEEP_CYCLES)
        local.copy_(local_src)
        paths, lens, _ = _alignment._cuda_walk(local)
        captured_paths = paths.clone()
        captured_lens = lens.clone()
        local.zero_()
    stream_a.synchronize()

    assert torch.equal(captured_paths, golden_paths)
    assert torch.equal(captured_lens, golden_lens)


@cuda
@torch.no_grad()
def test_cuda_walk_unsynced_cross_stream_negative_control():
    device = _device()
    local_src = _local_costs(device)
    golden_paths, golden_lens, _ = _alignment._cuda_walk(local_src)
    assert (golden_lens > local_src.shape[1]).all()

    local = torch.zeros_like(local_src)
    torch.cuda.synchronize(device)

    stream_a = torch.cuda.Stream(device=device)
    stream_b = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream_a):
        torch.cuda._sleep(SLEEP_CYCLES)
        local.copy_(local_src)
    with torch.cuda.stream(stream_b):
        raced_paths, raced_lens, _ = _alignment._cuda_walk(local)
    torch.cuda.synchronize(device)

    assert not torch.equal(raced_paths, golden_paths)
    assert not torch.equal(raced_lens, golden_lens)


@cuda
@torch.no_grad()
def test_public_zimtohrli_cuda_fused_runs_on_current_non_default_stream(monkeypatch):
    device = _device()
    preds_src, target_src = _waveform_pair(device)
    golden = zimtohrli(preds_src, target_src, backend="cuda_fused")
    assert torch.isfinite(golden).all() and (golden > 0).all()

    seen = {"frontend": 0, "walk": 0}
    orig_frontend = _cuda_fused.frontend
    orig_walk = _alignment._cuda_walk

    def count_frontend(*args, **kwargs):
        seen["frontend"] += 1
        return orig_frontend(*args, **kwargs)

    def count_walk(*args, **kwargs):
        seen["walk"] += 1
        return orig_walk(*args, **kwargs)

    monkeypatch.setattr(_cuda_fused, "frontend", count_frontend)
    monkeypatch.setattr(_alignment, "_cuda_walk", count_walk)

    preds = torch.zeros_like(preds_src)
    target = torch.zeros_like(target_src)
    torch.cuda.synchronize(device)

    stream_a = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream_a):
        torch.cuda._sleep(SLEEP_CYCLES)
        preds.copy_(preds_src)
        target.copy_(target_src)
        out = zimtohrli(preds, target, backend="cuda_fused")
        captured = out.clone()
        preds.zero_()
        target.zero_()
    stream_a.synchronize()

    assert seen == {"frontend": 1, "walk": 1}
    assert torch.equal(captured, golden)
