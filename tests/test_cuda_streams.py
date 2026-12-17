"""Non-default CUDA stream ordering hazard tests and negative controls.

Part of https://github.com/turian/torchzimtohrli/issues/246.

We verify that the custom NVRTC kernels in ``_cuda_fused.frontend`` (``fir``,
``resonate``, ``bank``) and ``_alignment._cuda_walk`` (``walk``), as well as
the public ``zimtohrli(..., backend="cuda_fused")`` caller, execute on
``torch.cuda.current_stream(device)`` rather than stream 0.

Two complementary checks are included:

1. Delayed-producer hazard tests (``torch.cuda._sleep`` + ``copy_`` -> kernel
   -> ``clone()`` -> ``zero_()``) with unsynchronized cross-stream negative
   controls. Because ``_cuda_fused.frontend`` uploads ``taps`` and ``feedback``
   with pageable ``new_tensor`` calls that drain the current stream before
   ``fir`` launches, a producer ``_sleep`` alone does not kill a ``fir``-only
   ``default_stream()`` mutant.
2. Driver-level CUPTI stream-ID verification via ``torch.profiler``
   (``ProfilerActivity.CUDA``) across two distinct non-default streams, plus a
   parametrized ``default_stream()`` mutant negative control proving that a
   wrong-stream launch of any single kernel (``fir``, ``resonate``, ``bank``,
   or ``walk``) fails closed.
"""

import json
import tempfile
from pathlib import Path

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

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


def _cupti_kernel_streams(device: torch.device, fn) -> list[tuple[str, int]]:
    """Record (kernel_name, cupti_stream_id) pairs observed by CUPTI."""
    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize(device)
    with tempfile.TemporaryDirectory() as tmpdir:
        trace_path = Path(tmpdir) / "trace.json"
        prof.export_chrome_trace(str(trace_path))
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
    events: list[tuple[str, int]] = []
    for event in trace.get("traceEvents", ()):
        if event.get("cat") == "kernel":
            name = event.get("name")
            stream_id = event.get("args", {}).get("stream")
            if isinstance(name, str) and isinstance(stream_id, int):
                events.append((name, stream_id))
    return events


def _cupti_stream_id(device: torch.device, stream: torch.cuda.Stream) -> int:
    """Measure the CUPTI stream ID assigned to a PyTorch CUDA stream."""
    probe = torch.zeros(1, device=device)

    def _launch() -> None:
        with torch.cuda.stream(stream):
            probe.add_(1.0)

    events = _cupti_kernel_streams(device, _launch)
    streams = {stream_id for _, stream_id in events}
    assert len(streams) == 1, f"expected 1 CUPTI stream for probe, observed {events}"
    return next(iter(streams))


def _assert_kernels_on_stream(
    device: torch.device,
    stream: torch.cuda.Stream,
    expected_names: tuple[str, ...],
    fn,
) -> int:
    """Assert every expected kernel launched on stream's CUPTI ID, not default stream."""
    default_cupti = _cupti_stream_id(device, torch.cuda.default_stream(device))
    target_cupti = _cupti_stream_id(device, stream)
    assert target_cupti != default_cupti, (
        f"non-default stream CUPTI id {target_cupti} matched default stream {default_cupti}"
    )
    events = _cupti_kernel_streams(device, fn)
    observed: dict[str, list[int]] = {name: [] for name in expected_names}
    for name, stream_id in events:
        if name in observed:
            observed[name].append(stream_id)
    for name in expected_names:
        streams = observed[name]
        assert streams, f"kernel {name!r} was not observed in CUPTI trace"
        wrong = [sid for sid in streams if sid != target_cupti]
        assert not wrong, (
            f"kernel {name!r} launched on CUPTI stream(s) {wrong}, "
            f"expected {target_cupti} (default stream is {default_cupti})"
        )
    return target_cupti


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


@cuda
@torch.no_grad()
def test_all_fused_kernels_launch_on_current_non_default_stream_in_cupti():
    device = _device()
    preds_src, target_src = _waveform_pair(device)
    pcm_src = torch.cat((target_src, preds_src), dim=0).contiguous()
    local_src = _local_costs(device)

    # Warm up both NVRTC modules before profiling.
    _cuda_fused.frontend(pcm_src)
    _alignment._cuda_walk(local_src)

    stream_a = torch.cuda.Stream(device=device)
    stream_b = torch.cuda.Stream(device=device)

    def _run_direct(stream: torch.cuda.Stream) -> None:
        with torch.cuda.stream(stream):
            _cuda_fused.frontend(pcm_src)
            _alignment._cuda_walk(local_src)

    cupti_a = _assert_kernels_on_stream(
        device, stream_a, ("fir", "resonate", "bank", "walk"), lambda: _run_direct(stream_a)
    )
    cupti_b = _assert_kernels_on_stream(
        device, stream_b, ("fir", "resonate", "bank", "walk"), lambda: _run_direct(stream_b)
    )
    assert cupti_a != cupti_b

    def _run_public() -> None:
        with torch.cuda.stream(stream_a):
            zimtohrli(preds_src, target_src, backend="cuda_fused")

    _assert_kernels_on_stream(
        device, stream_a, ("fir", "resonate", "bank", "walk"), _run_public
    )


@cuda
@torch.no_grad()
@pytest.mark.parametrize("mutant_kernel", ["fir", "resonate", "bank", "walk"])
def test_cupti_stream_check_kills_default_stream_mutant(monkeypatch, mutant_kernel):
    device = _device()
    pcm_src = _pcm_batch(device)
    local_src = _local_costs(device)

    # Warm up before injecting the wrong-stream mutant.
    _cuda_fused.frontend(pcm_src)
    _alignment._cuda_walk(local_src)

    orig_kernels = _cuda_fused._kernels

    def force_default_stream(fn, target_device: torch.device):
        def wrapped(*args, **kwargs):
            with torch.cuda.stream(torch.cuda.default_stream(target_device)):
                return fn(*args, **kwargs)

        return wrapped

    def patched_kernels(target_device: torch.device, *, walk: bool = False):
        kernels = orig_kernels(target_device, walk=walk)
        if walk:
            if mutant_kernel == "walk":
                return (force_default_stream(kernels[0], target_device),)
            return kernels
        names = ("fir", "resonate", "bank")
        return tuple(
            force_default_stream(k, target_device) if n == mutant_kernel else k
            for n, k in zip(names, kernels, strict=True)
        )

    monkeypatch.setattr(_cuda_fused, "_kernels", patched_kernels)
    stream_a = torch.cuda.Stream(device=device)

    if mutant_kernel == "walk":
        expected = ("walk",)

        def _run() -> None:
            with torch.cuda.stream(stream_a):
                _alignment._cuda_walk(local_src)
    else:
        expected = ("fir", "resonate", "bank")

        def _run() -> None:
            with torch.cuda.stream(stream_a):
                _cuda_fused.frontend(pcm_src)

    with pytest.raises(AssertionError, match=mutant_kernel):
        _assert_kernels_on_stream(device, stream_a, expected, _run)
