"""Non-default CUDA stream ordering hazard tests and negative controls.

Part of https://github.com/turian/torchzimtohrli/issues/246.

We verify that the custom NVRTC kernels in ``_cuda_fused.frontend`` (``fir``,
``resonate``, ``bank``) and ``_alignment._cuda_walk`` (``walk``), as well as
the public ``zimtohrli(..., backend="cuda_fused")`` caller, execute on
``torch.cuda.current_stream(device)`` rather than stream 0.

Two complementary checks are included:

1. Hazard tests that do not depend on kernel duration. We keep the legacy
   default stream busy with ``torch.cuda._sleep``, run ``frontend`` or the
   public call on a non-default stream and capture the outputs there. A kernel
   launched on the default stream is still queued when we capture. ``frontend``
   and the public caller block the host (pageable host-to-device copies and
   input-validation reads), so a delayed producer on the same stream guards
   only ``_cuda_walk``.
2. Driver-level CUPTI stream-ID verification via ``torch.profiler``
   (``ProfilerActivity.CUDA``) across two distinct non-default streams.

Each has a ``default_stream()`` mutant negative control for every kernel
(``fir``, ``resonate``, ``bank`` and ``walk``).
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


def _force_default_stream(monkeypatch, mutant_kernel: str) -> None:
    """Launch one kernel on stream 0 whatever the current stream is."""
    original = _cuda_fused._kernels

    def on_default(fn, device: torch.device):
        def wrapped(*args, **kwargs):
            with torch.cuda.stream(torch.cuda.default_stream(device)):
                return fn(*args, **kwargs)

        return wrapped

    def patched(device: torch.device, *, walk: bool = False):
        kernels = original(device, walk=walk)
        names = ("walk", "local_grid") if walk else ("fir", "resonate", "bank")
        return tuple(
            on_default(k, device) if n == mutant_kernel else k
            for n, k in zip(names, kernels, strict=True)
        )

    monkeypatch.setattr(_cuda_fused, "_kernels", patched)


def _capture_behind_busy_default_stream(device: torch.device, fn) -> list[torch.Tensor]:
    """Run fn on a non-default stream while stream 0 is stalled; copy its outputs there."""
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(torch.cuda.default_stream(device)):
        torch.cuda._sleep(SLEEP_CYCLES)
    with torch.cuda.stream(stream):
        captured = [out.clone() for out in fn()]
    stream.synchronize()
    # If stream 0 had already drained, a stream-0 launch could have finished in time.
    assert not torch.cuda.default_stream(device).query(), "default stream delay too short"
    torch.cuda.synchronize(device)
    return captured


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
    assert events, "CUPTI recorded no kernel activity"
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
    pcm = _pcm_batch(device)
    golden = _cuda_fused.frontend(pcm)
    assert torch.isfinite(golden[1]).all() and golden[1].count_nonzero() > 0

    captured = _capture_behind_busy_default_stream(device, lambda: _cuda_fused.frontend(pcm))

    assert all(torch.equal(a, b) for a, b in zip(captured, golden, strict=True))


@cuda
@torch.no_grad()
@pytest.mark.parametrize("mutant_kernel", ["fir", "resonate", "bank", "walk"])
def test_busy_default_stream_check_kills_default_stream_mutant(monkeypatch, mutant_kernel):
    # Direct kernel callers only: the public caller would index with garbage paths.
    device = _device()
    pcm = _pcm_batch(device)
    local = _local_costs(device)
    if mutant_kernel == "walk":
        def run():
            return _alignment._cuda_walk(local)[:2]
    else:
        def run():
            return _cuda_fused.frontend(pcm)
    golden = run()

    _force_default_stream(monkeypatch, mutant_kernel)
    captured = _capture_behind_busy_default_stream(device, run)

    assert not all(torch.equal(a, b) for a, b in zip(captured, golden, strict=True))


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

    (captured,) = _capture_behind_busy_default_stream(
        device, lambda: (zimtohrli(preds_src, target_src, backend="cuda_fused"),)
    )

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
        device, stream_a, ("fir", "resonate", "bank", "walk", "trailing_sum"), _run_public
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

    _force_default_stream(monkeypatch, mutant_kernel)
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

    with pytest.raises(AssertionError, match=f"kernel '{mutant_kernel}' launched on CUPTI stream"):
        _assert_kernels_on_stream(device, stream_a, expected, _run)
