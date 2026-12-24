"""Mixed-precision cast hardening, MetricCollection, and two-rank gloo sync for Zimtohrli."""

import contextlib
import copy
import datetime
import itertools
import math
import os
import pickle
import sys
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("torchmetrics", reason="requires torchzimtohrli[metrics]")

from torch.utils.checkpoint import checkpoint
from torchmetrics import MetricCollection
from torchmetrics.wrappers import MetricTracker, Running
from torchmetrics.utilities.exceptions import TorchMetricsUserError

from torchzimtohrli import Zimtohrli
import torchzimtohrli.metric as metric_module
from torchzimtohrli.functional import zimtohrli


def _mono_pairs() -> tuple[torch.Tensor, torch.Tensor]:
    """Three 96-sample mono pairs with distinct, non-zero distances."""
    target = torch.linspace(-0.75, 0.75, 96)
    alt = torch.tensor([0.8, -0.8, 0.4, -0.4] * 24)
    preds = torch.stack([
        torch.zeros_like(alt),      # largest distance (~0.0125)
        torch.zeros_like(target),   # medium distance (~0.0073)
        target.roll(17),            # smaller distance (~0.0031)
    ])
    targets = torch.stack([alt, target, target])
    return preds, targets


def _stereo_pairs() -> tuple[torch.Tensor, torch.Tensor]:
    """Three active nonidentity stereo pairs [3, 2, 96] with unequal channel and pair distances."""
    base = torch.linspace(-0.75, 0.75, 96)
    alt = torch.tensor([0.8, -0.8, 0.4, -0.4] * 24)
    target = torch.stack([
        torch.stack([base, alt]),
        torch.stack([alt, base]),
        torch.stack([base, base]),
    ])
    preds = torch.stack([
        torch.stack([base.roll(17), torch.zeros_like(alt)]),
        torch.stack([alt * 0.5, torch.zeros_like(base)]),
        torch.stack([torch.zeros_like(base), base.roll(11) * 0.5]),
    ])
    return preds, target


def _dist_worker(rank: int, world_size: int, store: str) -> None:
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        if sys.platform == "darwin":
            os.environ["GLOO_SOCKET_IFNAME"] = "lo0"
        elif sys.platform.startswith("linux"):
            os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=world_size,
    )
    try:
        preds, targets = _mono_pairs()
        ref_scores = zimtohrli(preds, targets)
        expected_global = ref_scores.double().mean().to(torch.float32)

        # Verify the unequal-batch split distinguishes sample-weighted mean
        # from the naive unweighted average of per-rank means.
        rank0_mean = ref_scores[:1].mean()
        rank1_mean = ref_scores[1:].mean()
        unweighted = (rank0_mean + rank1_mean) / 2
        assert abs(expected_global.item() - unweighted.item()) > 1e-4

        local_preds = preds[:1] if rank == 0 else preds[1:]
        local_targets = targets[:1] if rank == 0 else targets[1:]

        stereo_preds, stereo_targets = _stereo_pairs()
        stereo_ref = zimtohrli(stereo_preds, stereo_targets)
        assert stereo_ref.shape == (3, 2)
        expected_stereo = stereo_ref.double().mean().to(torch.float32)
        # Rank 0 scores 1 stereo pair (2 waveforms), rank 1 scores 2 stereo pairs (4 waveforms).
        local_sp = stereo_preds[:1] if rank == 0 else stereo_preds[1:]
        local_st = stereo_targets[:1] if rank == 0 else stereo_targets[1:]

        for dist_sync_on_step in (False, True):
            metric = Zimtohrli(dist_sync_on_step=dist_sync_on_step)
            if dist_sync_on_step:
                step_val = metric(local_preds, local_targets)
                assert step_val.dtype == torch.float32
                torch.testing.assert_close(step_val, expected_global, rtol=1e-6, atol=1e-7)
            else:
                metric.update(local_preds, local_targets)

            assert metric.sum_distance.dtype == torch.float64
            assert metric.total.dtype == torch.int64
            synced = metric.compute()
            assert synced.dtype == torch.float32
            torch.testing.assert_close(synced, expected_global, rtol=1e-6, atol=1e-7)

            # Reset and exercise a different active nonidentity stereo batch with unequal rank sizes.
            metric.reset()
            assert metric.sum_distance.dtype == torch.float64
            assert metric.total.dtype == torch.int64
            assert metric.total.item() == 0

            if dist_sync_on_step:
                stereo_step = metric(local_sp, local_st)
                assert stereo_step.dtype == torch.float32
                torch.testing.assert_close(stereo_step, expected_stereo, rtol=1e-6, atol=1e-7)
            else:
                metric.update(local_sp, local_st)

            stereo_synced = metric.compute()
            assert stereo_synced.dtype == torch.float32
            torch.testing.assert_close(stereo_synced, expected_stereo, rtol=1e-6, atol=1e-7)
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_unequal_batches_and_stereo_reset(tmp_path):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed gloo backend unavailable")
    mp.spawn(
        _dist_worker,
        args=(2, str(tmp_path / "store")),
        nprocs=2,
        join=True,
    )


def test_metric_collection_lifecycle_and_casts():
    preds, targets = _mono_pairs()
    scores = zimtohrli(preds, targets)

    collection = MetricCollection({"zimtohrli": Zimtohrli()})
    assert list(collection.named_buffers()) == []  # docs/api.md relies on this for DDP.
    batch = collection(preds[:2], targets[:2])
    assert set(batch) == {"zimtohrli"}
    assert batch["zimtohrli"].dtype == torch.float32
    torch.testing.assert_close(batch["zimtohrli"], scores[:2].mean())

    collection.update(preds[2:], targets[2:])
    computed = collection.compute()
    assert computed["zimtohrli"].dtype == torch.float32
    torch.testing.assert_close(computed["zimtohrli"], scores.mean())

    # Cloned collection keeps independent state and preserves float64/int64 dtypes.
    cloned = collection.clone(prefix="val/")
    assert set(cloned) == {"val/zimtohrli"}
    assert cloned["val/zimtohrli"].sum_distance.dtype == torch.float64
    assert cloned["val/zimtohrli"].total.dtype == torch.int64
    assert cloned["val/zimtohrli"].sum_distance.data_ptr() != collection["zimtohrli"].sum_distance.data_ptr()

    # Casts through MetricCollection must preserve float64 sum and int64 total.
    collection.half()
    collection.bfloat16()
    collection.type(torch.float16)
    collection.to(device="cpu", dtype=torch.float16)
    assert collection["zimtohrli"].sum_distance.dtype == torch.float64
    assert collection["zimtohrli"].total.dtype == torch.int64
    torch.testing.assert_close(collection.compute()["zimtohrli"], scores.mean())

    collection.reset()
    assert collection["zimtohrli"].total.item() == 0
    assert cloned["val/zimtohrli"].total.item() == 3
    torch.testing.assert_close(cloned.compute()["val/zimtohrli"], scores.mean())


def test_reset_followed_by_nonidentity_stereo_batch():
    preds, targets = _mono_pairs()
    metric = Zimtohrli()
    metric.update(preds, targets)
    first_mean = metric.compute()
    assert first_mean.dtype == torch.float32
    assert metric.total.item() == 3

    metric.reset()
    assert metric.total.item() == 0
    assert metric.sum_distance.item() == 0.0
    assert metric.sum_distance.dtype == torch.float64
    assert metric.total.dtype == torch.int64

    stereo_preds, stereo_targets = _stereo_pairs()
    stereo_scores = zimtohrli(stereo_preds, stereo_targets)
    assert stereo_scores.shape == (3, 2)
    # All six channels are active, nonidentity, and have distinct per-pair and per-channel scores.
    assert (stereo_scores > 0).all()
    assert abs(stereo_scores[0].mean().item() - stereo_scores[1].mean().item()) > 1e-4
    assert abs(stereo_scores[0, 0].item() - stereo_scores[0, 1].item()) > 1e-4

    metric.update(stereo_preds, stereo_targets)
    assert metric.total.item() == 6
    result = metric.compute()
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, stereo_scores.double().mean().to(torch.float32))
    assert not torch.allclose(result, first_mean)


@pytest.mark.parametrize("via_parent", [False, True], ids=["direct", "parent"])
@pytest.mark.parametrize(
    "cast",
    [
        # TorchMetrics already ignores the next three on the metric itself. They
        # exercise our override only through a parent module.
        lambda m: m.half(),
        lambda m: m.bfloat16(),
        lambda m: m.type(torch.float16),
        lambda m: m.type(torch.float32),
        lambda m: m.to(dtype=torch.float16),
        lambda m: m.to(dtype=torch.bfloat16),
        lambda m: m.to(device="cpu", dtype=torch.float16),
        lambda m: m.to(device="cpu", dtype=torch.float32),
    ],
    ids=[
        "half",
        "bfloat16",
        "type_f16",
        "type_f32",
        "to_f16",
        "to_bf16",
        "to_cpu_f16",
        "to_cpu_f32",
    ],
)
def test_dtype_casts_preserve_float64_sum_int64_total_and_past_f16_ceiling(via_parent, cast):
    preds, targets = _mono_pairs()
    metric = Zimtohrli()
    parent = torch.nn.ModuleList([metric])

    # Score one active pair (~0.0125) and double via merge_state 25 times:
    # sum_distance (~419,332) exceeds float16's 65,504 ceiling, and
    # total (2**25 = 33,554,432) exceeds both float16's ceiling and float32's 2**24 integer limit.
    metric.update(preds[:1], targets[:1])
    base_score = zimtohrli(preds[:1], targets[:1]).double().item()
    for _ in range(25):
        metric.merge_state(metric.clone())
    assert metric.sum_distance.item() > 65_504
    assert metric.total.item() == 2**25
    expected_before_sum = base_score * (2**25)
    cached_before = metric.compute()
    assert cached_before.dtype == torch.float32

    cast(parent if via_parent else metric)

    assert metric.sum_distance.dtype == torch.float64
    assert metric.total.dtype == torch.int64
    assert metric._defaults["sum_distance"].dtype == torch.float64
    assert metric._defaults["total"].dtype == torch.int64
    assert metric.device == torch.device("cpu")
    assert metric.total.item() == 2**25
    torch.testing.assert_close(metric.compute(), cached_before, rtol=0, atol=0)

    # Add a small positive update (~0.0031) that would be swallowed to 0 in float32 at 419,332
    # (ULP = 0.03125) and whose +1 count would be swallowed in float32 past 2**24.
    small_score = zimtohrli(preds[2], targets[2]).double().item()
    assert 0 < small_score < 0.01
    before_sum = metric.sum_distance.item()
    metric.update(preds[2], targets[2])

    assert metric.sum_distance.dtype == torch.float64
    assert metric.total.dtype == torch.int64
    assert metric.total.item() == 2**25 + 1
    assert metric.sum_distance.item() > before_sum
    torch.testing.assert_close(
        metric.sum_distance,
        torch.tensor(expected_before_sum + small_score, dtype=torch.float64),
        rtol=1e-12,
        atol=1e-12,
    )
    expected_mean = torch.tensor(
        (expected_before_sum + small_score) / (2**25 + 1), dtype=torch.float64
    ).to(torch.float32)
    result = metric.compute()
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, expected_mean, rtol=0, atol=1e-6)

    # Reset after casts keeps float64 sum and int64 total defaults.
    metric.reset()
    assert metric.sum_distance.dtype == torch.float64
    assert metric.total.dtype == torch.int64


def test_combined_device_and_dtype_move_and_set_dtype():
    preds, targets = _mono_pairs()
    metric = Zimtohrli()
    metric.update(preds[:1], targets[:1])
    metric.compute()

    # set_dtype must never narrow sum_distance or cast integer total to float.
    for dst in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        returned = metric.set_dtype(dst)
        assert returned is metric
        assert metric.sum_distance.dtype == torch.float64
        assert metric.total.dtype == torch.int64
        assert metric._defaults["sum_distance"].dtype == torch.float64
        assert metric._defaults["total"].dtype == torch.int64
        assert metric.compute().dtype == torch.float32

    # Combined device + dtype move transfers state to the target device while preserving dtypes.
    parent = torch.nn.ModuleList([metric])
    parent.to(device="meta", dtype=torch.float16)
    assert metric.device == torch.device("meta")
    assert metric.sum_distance.device == torch.device("meta")
    assert metric.total.device == torch.device("meta")
    assert metric._defaults["sum_distance"].device == torch.device("meta")
    assert metric._defaults["total"].device == torch.device("meta")
    assert metric.sum_distance.dtype == torch.float64
    assert metric.total.dtype == torch.int64


def test_cpu_bfloat16_autocast_preserves_scoring_state_and_gradients():
    preds, targets = _mono_pairs()
    ref_scores = zimtohrli(preds, targets)

    metric = Zimtohrli()
    pred_grad = preds[2].clone().requires_grad_()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        metric.update(preds[:2], targets[:2])
        batch_val = metric(pred_grad, targets[2])
        mean_val = metric.compute()

    assert batch_val.dtype == torch.float32
    assert mean_val.dtype == torch.float32
    assert metric.sum_distance.dtype == torch.float64
    assert metric.total.dtype == torch.int64
    torch.testing.assert_close(batch_val, ref_scores[2], rtol=0, atol=1e-6)
    torch.testing.assert_close(mean_val, ref_scores.double().mean().to(torch.float32), rtol=0, atol=1e-6)

    batch_val.backward()
    assert pred_grad.grad is not None
    assert pred_grad.grad.isfinite().all() and pred_grad.grad.abs().amax() > 0


def _uneven_dataset(samples: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nine mono pairs and seven stereo pairs with distinct, non-uniform distances."""
    g = torch.Generator().manual_seed(332)
    t = torch.arange(samples, dtype=torch.float32)
    sine_lo = 0.75 * torch.sin(2 * torch.pi * 440.0 * t / 48_000.0)
    sine_hi = 0.75 * torch.sin(2 * torch.pi * 1760.0 * t / 48_000.0)
    noise = torch.rand(samples, generator=g) * 1.6 - 0.8
    ramp = torch.linspace(-0.8, 0.8, samples)

    # First 6 examples have larger distortions; final 3 have small/zero distortions so
    # an unweighted average of per-rank means or per-batch means diverges sharply.
    mono_targets = torch.stack([
        noise,
        sine_hi,
        ramp,
        sine_lo,
        noise.roll(19),
        sine_hi.roll(11),
        sine_lo,
        ramp,
        noise,
    ])
    mono_preds = torch.stack([
        torch.zeros_like(noise),
        torch.zeros_like(sine_hi),
        -ramp * 0.9,
        torch.zeros_like(sine_lo),
        -noise.roll(19) * 0.8,
        sine_hi * 0.25,
        sine_lo.roll(3) * 0.98,
        ramp * 0.99,
        noise.clone(),
    ])

    # Seven stereo pairs [7, 2, samples] for post-reset evaluation.
    stereo_targets = torch.stack([
        torch.stack([noise, sine_hi]),
        torch.stack([sine_lo, ramp]),
        torch.stack([ramp, noise]),
        torch.stack([sine_hi, sine_lo]),
        torch.stack([noise.roll(7), ramp.roll(5)]),
        torch.stack([sine_lo, sine_lo]),
        torch.stack([ramp, ramp]),
    ])
    stereo_preds = torch.stack([
        torch.stack([torch.zeros_like(noise), torch.zeros_like(sine_hi)]),
        torch.stack([torch.zeros_like(sine_lo), -ramp * 0.85]),
        torch.stack([-ramp * 0.75, torch.zeros_like(noise)]),
        torch.stack([sine_hi * 0.2, sine_lo * 0.3]),
        torch.stack([torch.zeros_like(noise), ramp * 0.4]),
        torch.stack([sine_lo * 0.99, sine_lo.clone()]),
        torch.stack([ramp.clone(), ramp * 0.98]),
    ])
    return mono_preds, mono_targets, stereo_preds, stereo_targets


class _Gain(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(0.85, device=device))

    def forward(self, x):
        return self.gain * x


def _check_uneven_gradient(rank, preds, target):
    """DDP averages gradients across ranks, so weight each local mean by its count."""
    device = preds.device
    model = torch.nn.parallel.DistributedDataParallel(
        _Gain(device), device_ids=[rank] if device.type == "cuda" else None
    )
    gain = model.module.gain.detach().clone().requires_grad_()
    scores = zimtohrli(gain * preds, target)
    naive = (scores[:1].mean() + scores[1:].mean()) / 2
    wrong, = torch.autograd.grad(naive, gain, retain_graph=True)
    expected, = torch.autograd.grad(scores.mean(), gain)
    assert expected.abs() > 1e-7
    assert not torch.isclose(wrong, expected, rtol=1e-4, atol=1e-7)

    shard = slice(0, 1) if rank == 0 else slice(1, 3)
    metric = Zimtohrli().to(device)
    mean = metric(model(preds[shard]), target[shard])
    count = len(preds[shard])
    assert metric.total.item() == count
    (mean * (dist.get_world_size() * count / len(preds))).backward()
    torch.testing.assert_close(model.module.gain.grad, expected, rtol=1e-4, atol=1e-7)
    torch.testing.assert_close(metric.compute(), scores.detach().mean(), rtol=1e-6, atol=1e-7)


def _check_training_paths(rank, preds, target):
    """Accumulation, a rank without clips and join() keep the single-process gradient."""
    device = preds.device
    shard = range(0, 1) if rank == 0 else range(1, 3)

    def wrapped():
        return torch.nn.parallel.DistributedDataParallel(
            _Gain(device), device_ids=[rank] if device.type == "cuda" else None
        )

    def total(model, clips):
        return zimtohrli(model(preds[clips]), target[clips]).sum()

    def direct(*weights):
        model = _Gain(device)
        scores = zimtohrli(model(preds), target)
        (scores * scores.new_tensor(weights)).sum().backward()
        assert model.gain.grad.abs() > 1e-7
        return model.gain.grad

    def check(model, *weights):
        torch.testing.assert_close(model.module.gain.grad, direct(*weights), rtol=1e-4, atol=1e-7)

    third = (1 / 3, 1 / 3, 1 / 3)
    model = wrapped()
    for i in shard:  # DDP averages over two ranks, hence the factor 2.
        with contextlib.nullcontext() if i == shard[-1] else model.no_sync():
            (total(model, slice(i, i + 1)) * 2 / 3).backward()
    check(model, *third)

    model = wrapped()
    (total(model, slice(0, 3)) * 2 / 3 if rank else model(preds[:0]).sum()).backward()
    check(model, *third)

    model = wrapped()
    with model.join():  # Rank 1 takes its second step alone, and DDP still divides by two.
        for i in shard:
            model.zero_grad()
            total(model, slice(i, i + 1)).backward()
            check(model, *((0, 0, 0.5) if i == 2 else (0.5, 0.5, 0)))

    # A step-synchronized mean carries only this rank's share of the gradient, and DDP then averages.
    # Multiplying by the world size restores the full-batch gradient.
    for own, weights in ((slice(shard[0], shard[-1] + 1), third), (slice(rank, rank + 1), (0.5, 0.5, 0))):
        model = wrapped()
        metric = Zimtohrli(dist_sync_on_step=True).to(device)
        (metric(model(preds[own]), target[own]) * dist.get_world_size()).backward()
        check(model, *weights)


def _check_rank_overflow(rank, device):
    limit = torch.iinfo(torch.int64).max
    metric = Zimtohrli().to(device)
    for count, value, field in (
        (limit if rank == 0 else 1, 1.0, "total"),
        (1, 1e308, "sum_distance"),
    ):
        metric.reset()
        metric.merge_state({
            "total": torch.tensor(count, dtype=torch.int64),
            "sum_distance": torch.tensor(value, dtype=torch.float64),
        })
        for action in (metric.sync, metric.compute):
            with pytest.raises(OverflowError, match=field):
                action()
            assert not metric._is_synced and metric._cache is None
            assert metric._computed is None
            assert metric.total.device == metric.sum_distance.device == device
            assert metric.total.item() == count and metric.sum_distance.item() == value

    # Same group and metric recover at the exact int64 limit.
    metric.reset()
    metric.total.fill_(limit - 1 if rank == 0 else 1)
    metric.sum_distance.fill_(1)
    metric.sync()
    assert metric.total.item() == limit and metric.sum_distance.item() == 2
    metric.unsync()
    assert metric.total.item() == (limit - 1 if rank == 0 else 1)


def _uneven_ddp_worker(rank: int, world_size: int, store: str, backend: str, samples: int) -> None:
    if backend == "gloo" and "GLOO_SOCKET_IFNAME" not in os.environ:
        if sys.platform == "darwin":
            os.environ["GLOO_SOCKET_IFNAME"] = "lo0"
        elif sys.platform.startswith("linux"):
            os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    if backend == "nccl":
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    init_kwargs: dict[str, object] = {
        "backend": backend,
        "init_method": f"file://{store}",
        "rank": rank,
        "world_size": world_size,
        "timeout": datetime.timedelta(seconds=60),
    }
    if backend == "nccl":
        init_kwargs["device_id"] = device
    dist.init_process_group(**init_kwargs)
    try:
        mono_p, mono_t, stereo_p, stereo_t = _uneven_dataset(samples)
        mono_p, mono_t = mono_p.to(device), mono_t.to(device)
        stereo_p, stereo_t = stereo_p.to(device), stereo_t.to(device)

        # Single-process reference over the full datasets.
        mono_ref = zimtohrli(mono_p, mono_t, backend="auto")
        expected_mono = mono_ref.double().mean().to(torch.float32)
        stereo_ref = zimtohrli(stereo_p, stereo_t, backend="auto")
        expected_stereo = stereo_ref.double().mean().to(torch.float32)

        # Uneven multi-batch sharding with partial final batches AND unequal step counts:
        # Rank 0 gets 6 examples in 3 batches [3, 2, 1]; rank 1 gets 3 examples in 2 batches [2, 1].
        mono_batches = (
            [(0, 3), (3, 5), (5, 6)] if rank == 0 else [(6, 8), (8, 9)]
        )
        # Confirm naive unweighted rank mean and batch mean both diverge from true mean.
        rank0_mean = mono_ref[:6].double().mean()
        rank1_mean = mono_ref[6:].double().mean()
        naive_rank_mean = ((rank0_mean + rank1_mean) / 2.0).to(torch.float32)
        all_batch_means = torch.stack([
            mono_ref[a:b].double().mean() for a, b in [(0, 3), (3, 5), (5, 6), (6, 8), (8, 9)]
        ])
        naive_batch_mean = all_batch_means.mean().to(torch.float32)
        assert abs(expected_mono.item() - naive_rank_mean.item()) > 1e-4
        assert abs(expected_mono.item() - naive_batch_mean.item()) > 1e-4

        # Epoch 1 (dist_sync_on_step=False): uneven steps + partial final batches.
        metric = Zimtohrli(backend="auto", dist_sync_on_step=False).to(device)
        for start, stop in mono_batches:
            metric.update(mono_p[start:stop], mono_t[start:stop])
        assert metric.total.item() == (6 if rank == 0 else 3)

        _check_uneven_gradient(rank, mono_p[5:8], mono_t[5:8])
        clips = [5, 4, 7]  # Losing any one of them moves every gradient past its tolerance.
        _check_training_paths(rank, mono_p[clips], mono_t[clips])
        _check_rank_overflow(rank, device)
        computed_mono = metric.compute()
        assert computed_mono.dtype == torch.float32
        torch.testing.assert_close(computed_mono, expected_mono, rtol=1e-6, atol=1e-6)

        # Reset and evaluate Epoch 2 on uneven stereo dataset (rank 0: [3, 2] = 10 waveforms;
        # rank 1: [2] = 4 waveforms) under active autocast on CUDA to prove combined safety.
        metric.reset()
        assert metric.total.item() == 0 and metric.sum_distance.item() == 0.0
        stereo_batches = [(0, 3), (3, 5)] if rank == 0 else [(5, 7)]
        stereo_rank0_mean = stereo_ref[:5].double().mean()
        stereo_rank1_mean = stereo_ref[5:].double().mean()
        assert abs(expected_stereo.item() - ((stereo_rank0_mean + stereo_rank1_mean) / 2.0).item()) > 1e-4

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if backend == "nccl"
            else torch.amp.autocast("cpu", dtype=torch.bfloat16)
        )
        with amp_ctx:
            for start, stop in stereo_batches:
                metric.update(stereo_p[start:stop], stereo_t[start:stop])
            computed_stereo = metric.compute()
        assert computed_stereo.dtype == torch.float32
        assert metric.sum_distance.dtype == torch.float64 and metric.total.dtype == torch.int64
        torch.testing.assert_close(computed_stereo, expected_stereo, rtol=1e-6, atol=1e-6)

        # Step-synced mode (dist_sync_on_step=True): equal step count (2 steps) with unequal
        # per-rank batch sizes and partial final batches, followed by reset() and repeat.
        step_metric = Zimtohrli(backend="auto", dist_sync_on_step=True).to(device)
        step_slices = [(0, 3), (5, 8)] if rank == 0 else [(3, 5), (8, 9)]
        step_expected = [
            mono_ref[:5].double().mean().to(torch.float32),
            mono_ref[5:9].double().mean().to(torch.float32),
        ]
        for (start, stop), exp_step in zip(step_slices, step_expected, strict=True):
            val = step_metric(mono_p[start:stop], mono_t[start:stop])
            assert val.dtype == torch.float32
            torch.testing.assert_close(val, exp_step, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(step_metric.compute(), expected_mono, rtol=1e-6, atol=1e-6)

        # Reset and repeat in reverse order to prove no stale state persists.
        step_metric.reset()
        assert step_metric.total.item() == 0
        for (start, stop), exp_step in zip(reversed(step_slices), reversed(step_expected), strict=True):
            val = step_metric(mono_p[start:stop], mono_t[start:stop])
            torch.testing.assert_close(val, exp_step, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(step_metric.compute(), expected_mono, rtol=1e-6, atol=1e-6)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_rank_total_can_overflow_to_a_positive_number():
    limit = torch.iinfo(torch.int64).max
    metric = Zimtohrli(distributed_available_fn=lambda: True)
    metric.total.fill_(limit)
    metric.sum_distance.fill_(1)

    def triple(value, group=None):
        return [value, value, value]

    # A check of the reduced sign alone would accept this wrapped total.
    assert torch.stack(triple(metric.total)).sum().item() == limit - 2
    with pytest.raises(OverflowError, match="total"):
        metric.sync(dist_sync_fn=triple)
    assert metric.total.item() == limit and metric.sum_distance.item() == 1
    assert not metric._is_synced and metric._cache is None


def test_two_rank_gloo_uneven_multi_batch_and_partial_final_batches(tmp_path):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed gloo backend unavailable")
    mp.spawn(
        _uneven_ddp_worker,
        args=(2, str(tmp_path / "store"), "gloo", 96),
        nprocs=2,
        join=True,
    )


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
        and dist.is_available()
        and dist.is_nccl_available()
    ),
    reason="requires >= 2 CUDA GPUs and NCCL",
)
def test_two_rank_nccl_uneven_multi_batch_and_partial_final_batches(tmp_path):
    mp.spawn(
        _uneven_ddp_worker,
        args=(2, str(tmp_path / "store"), "nccl", 4096),
        nprocs=2,
        join=True,
    )


def _four_distinct_mono_pairs(samples: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Four mono pairs whose cumulative means strictly drop across rounds (d0 -> 2/3 d0 -> 1/2 d0)."""
    base = torch.linspace(-0.75, 0.75, samples)
    repeats = (samples + 3) // 4
    alt = torch.tensor([0.8, -0.8, 0.4, -0.4], dtype=torch.float32).repeat(repeats)[:samples]
    targets = torch.stack([alt, alt, base, base])
    preds = torch.stack([
        torch.zeros_like(alt),
        torch.zeros_like(alt),
        base.clone(),
        base.clone(),
    ])
    return preds, targets


def _uneven_compute_cache_worker(
    rank: int,
    world_size: int,
    store: str,
    backend: str,
    samples: int,
    pg_timeout_seconds: int,
) -> None:
    if backend == "gloo" and "GLOO_SOCKET_IFNAME" not in os.environ:
        if sys.platform == "darwin":
            os.environ["GLOO_SOCKET_IFNAME"] = "lo0"
        elif sys.platform.startswith("linux"):
            os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    if backend == "nccl":
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    init_kwargs: dict[str, object] = {
        "backend": backend,
        "init_method": f"file://{store}",
        "rank": rank,
        "world_size": world_size,
        "timeout": datetime.timedelta(seconds=pg_timeout_seconds),
    }
    if backend == "nccl":
        init_kwargs["device_id"] = device
    dist.init_process_group(**init_kwargs)
    try:
        preds, targets = _four_distinct_mono_pairs(samples)
        preds, targets = preds.to(device), targets.to(device)
        ref_scores = zimtohrli(preds, targets, backend="auto")
        expected_1 = ref_scores[:2].double().mean().to(torch.float32)
        expected_2 = ref_scores[:3].double().mean().to(torch.float32)
        expected_3 = ref_scores[:4].double().mean().to(torch.float32)
        assert abs(expected_2.item() - expected_1.item()) > 1e-4
        assert abs(expected_3.item() - expected_2.item()) > 1e-4

        metric = Zimtohrli(backend="auto", dist_sync_on_step=False).to(device)

        # Round 1: both ranks update, then both compute() (populates local _computed).
        if rank == 0:
            metric.update(preds[0:1], targets[0:1])
        else:
            metric.update(preds[1:2], targets[1:2])
        val_1 = metric.compute()
        assert val_1.dtype == torch.float32
        torch.testing.assert_close(val_1, expected_1, rtol=1e-6, atol=1e-6)

        # Round 2 (no reset): only rank 1 updates; rank 0 must still sync instead of returning stale cache.
        if rank == 1:
            metric.update(preds[2:3], targets[2:3])
        val_2 = metric.compute()
        assert val_2.dtype == torch.float32
        torch.testing.assert_close(val_2, expected_2, rtol=1e-6, atol=1e-6)

        # Round 3 (no reset): only rank 0 updates; rank 1 must still sync instead of returning stale cache.
        if rank == 0:
            metric.update(preds[3:4], targets[3:4])
        val_3 = metric.compute()
        assert val_3.dtype == torch.float32
        torch.testing.assert_close(val_3, expected_3, rtol=1e-6, atol=1e-6)

        # Round 4 (no reset): neither rank updates; repeated compute() still syncs cleanly.
        val_4 = metric.compute()
        assert val_4.dtype == torch.float32
        torch.testing.assert_close(val_4, expected_3, rtol=1e-6, atol=1e-6)

        # A cached local mean must not answer for the synced totals, or the reverse.
        # Repeated calls keep the global mean until the caller unsyncs.
        manual = Zimtohrli(sync_on_compute=False).to(device)
        own = 2 * rank  # Pairs 0 and 2 have different distances.
        manual.update(preds[own:own + 1], targets[own:own + 1])
        both = ref_scores[[0, 2]].double().mean().to(torch.float32)
        assert abs(both.item() - ref_scores[own].item()) > 1e-4
        for _ in range(2):
            torch.testing.assert_close(manual.compute(), ref_scores[own], rtol=1e-6, atol=1e-6)
            manual.sync()
            for _ in range(2):
                torch.testing.assert_close(manual.compute(), both, rtol=1e-6, atol=1e-6)
            manual.unsync()
            assert manual.total.item() == 1
            with manual.sync_context():
                for _ in range(2):
                    torch.testing.assert_close(manual.compute(), both, rtol=1e-6, atol=1e-6)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _spawn_with_strict_timeout(
    fn,
    args: tuple[object, ...],
    *,
    nprocs: int,
    wall_timeout_seconds: float,
) -> None:
    ctx = mp.spawn(fn, args=args, nprocs=nprocs, join=False)
    deadline = time.monotonic() + wall_timeout_seconds
    while not ctx.join(timeout=0.5):
        if time.monotonic() > deadline:
            for proc in ctx.processes:
                if proc.is_alive():
                    proc.terminate()
            for proc in ctx.processes:
                proc.join(timeout=5.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=5.0)
            pytest.fail(
                f"Distributed worker timed out after {wall_timeout_seconds:.1f}s (collective deadlock)"
            )


def test_two_rank_gloo_uneven_update_repeated_compute_no_deadlock_or_stale_cache(tmp_path):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed gloo backend unavailable")
    _spawn_with_strict_timeout(
        _uneven_compute_cache_worker,
        args=(2, str(tmp_path / "store"), "gloo", 96, 20),
        nprocs=2,
        wall_timeout_seconds=30.0,
    )


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
        and dist.is_available()
        and dist.is_nccl_available()
    ),
    reason="requires >= 2 CUDA GPUs and NCCL",
)
def test_two_rank_nccl_uneven_update_repeated_compute_no_deadlock_or_stale_cache(tmp_path):
    _spawn_with_strict_timeout(
        _uneven_compute_cache_worker,
        args=(2, str(tmp_path / "store"), "nccl", 4096, 20),
        nprocs=2,
        wall_timeout_seconds=45.0,
    )


@pytest.mark.parametrize("on_step", [False, True])
def test_update_while_synced_raises_instead_of_losing_the_batch(on_step):
    preds, target = _mono_pairs()
    metric = Zimtohrli(
        dist_sync_on_step=on_step,
        distributed_available_fn=lambda: True,
        dist_sync_fn=lambda value, group=None: [value, value],
    )
    metric(preds, target)  # Forward updates internally and must still work.
    metric.sync(dist_sync_fn=metric.dist_sync_fn)
    for call in (metric.update, metric):
        with pytest.raises(TorchMetricsUserError, match="unsync"):
            call(preds, target)
    other = Zimtohrli()
    other.persistent(True)
    other.update(preds, target)
    # TorchMetrics already refuses merge_state() with dist_sync_on_step.
    for call in (metric.load_state_dict,) if on_step else (metric.load_state_dict, metric.merge_state):
        with pytest.raises(TorchMetricsUserError, match="unsync"):
            call(other.state_dict())
    assert (metric.total.item(), metric.update_count) == (6, 1)
    metric.unsync()
    metric.update(preds, target)
    assert (metric.total.item(), metric.update_count) == (6, 2)


@pytest.mark.parametrize("cached", [False, True])
def test_compute_leaves_a_manual_sync_in_place(cached):
    preds, target = _mono_pairs()
    metric = Zimtohrli(sync_on_compute=False)
    metric.update(preds, target)
    count = metric.total.item()
    if cached:
        metric.compute()
    metric.sync(dist_sync_fn=lambda value, group=None: [value, value], distributed_available=lambda: True)
    with pytest.raises(TypeError):
        metric.compute("unexpected")  # A failure must not end the sync either.
    for _ in range(2):
        metric.compute()
        assert metric.total.item() == 2 * count
    with pytest.raises(TorchMetricsUserError, match="unsync"):
        metric.update(preds, target)
    metric.unsync()
    assert metric.total.item() == count
    assert metric._should_unsync


def test_interrupted_unsync_can_be_repeated():
    class Interrupting(dict):
        def items(self):
            yield next(iter(super().items()))
            raise KeyboardInterrupt

    preds, target = _mono_pairs()
    metric = Zimtohrli(sync_on_compute=False)
    metric.update(preds, target)
    local, count = metric.sum_distance.item(), metric.total.item()
    metric.sync(dist_sync_fn=lambda value, group=None: [value, value], distributed_available=lambda: True)
    metric._cache = Interrupting(metric._cache)
    with pytest.raises(KeyboardInterrupt):
        metric.unsync()
    assert (metric.sum_distance.item(), metric.total.item()) == (2 * local, 2 * count)
    metric._cache = dict(dict.items(metric._cache))
    metric.unsync()
    assert (metric.sum_distance.item(), metric.total.item()) == (local, count)


def test_interrupted_reset_keeps_the_sum_and_count_together():
    class Interrupting(torch.Tensor):
        def detach(self):
            raise KeyboardInterrupt

    preds, target = _mono_pairs()
    metric = Zimtohrli()
    metric.update(preds, target)
    expected = metric.compute().item()
    # TorchMetrics clears sum_distance, then asks for the default count.
    metric._defaults["total"] = torch.tensor(0).as_subclass(Interrupting)
    with pytest.raises(KeyboardInterrupt):
        metric.reset()
    metric.update(preds, target)
    assert metric.compute().item() == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("setting", [{"backend": "torch"}, {"sync_on_compute": False}, {"dist_sync_on_step": True}],
                         ids=lambda setting: next(iter(setting)))
def test_each_setting_separates_metrics_with_equal_totals(setting):
    collection = MetricCollection({"plain": Zimtohrli(), "other": Zimtohrli(**setting)})
    collection.update(*_mono_pairs())
    assert len(collection.compute_groups) == 2


@pytest.mark.parametrize("rebuilt", [False, True])
def test_metrics_pickled_by_old_releases_stay_apart(rebuilt):
    collection = MetricCollection({"mono": Zimtohrli(), "stereo": Zimtohrli(channel_dim=-2)})
    for metric in collection.values():
        metric._defaults = dict(metric._defaults)  # Releases through 0.9.5 pickled this.
    collection = pickle.loads(pickle.dumps(collection))
    if rebuilt:
        collection = MetricCollection(dict(collection.items()))
    preds, target = _mono_pairs()
    collection.update(preds[:2, None, :], target[:2, None, :])
    assert len(collection.compute_groups) == 2


@pytest.mark.parametrize("copied", [lambda m: m, copy.deepcopy, lambda m: pickle.loads(pickle.dumps(m))],
                         ids=["original", "deepcopy", "pickle"])
@pytest.mark.parametrize("groups", [True, False])
@pytest.mark.parametrize("reverse", [False, True])
def test_collection_keeps_differently_configured_metrics_apart(reverse, groups, copied):
    # One-channel batches give all three metrics the same state. TorchMetrics must not then
    # treat them as one metric, or the stereo batch is scored with the first one's settings.
    mono_p, mono_t = _mono_pairs()
    stereo_p, stereo_t = _stereo_pairs()
    batches = [(mono_p[:2, None, :], mono_t[:2, None, :]), (stereo_p[:2], stereo_t[:2])]
    settings = [{}, {"channel_dim": -2}, {"channel_dim": -2, "channel_reduction": "rms"}]
    if reverse:
        settings.reverse()
    names = ["a", "b", "c"]
    collection = copied(MetricCollection(
        {name: Zimtohrli(**kwargs) for name, kwargs in zip(names, settings, strict=True)},
        compute_groups=groups,
    ))
    for batch in batches:
        collection.update(*batch)
    results = collection.compute()
    expected = [
        torch.cat([zimtohrli(*batch, **kwargs).double().flatten() for batch in batches]).mean().float()
        for kwargs in settings
    ]
    assert min(abs(x - y).item() for x, y in itertools.combinations(expected, 2)) > 1e-4
    for name, value in zip(names, expected, strict=True):
        torch.testing.assert_close(results[name], value, rtol=1e-6, atol=1e-7)


def test_identical_metrics_still_share_a_compute_group():
    preds, target = _mono_pairs()
    collection = MetricCollection({"a": Zimtohrli(), "b": Zimtohrli()})
    collection.update(preds[:1], target[:1])
    assert len(collection.compute_groups) == 1
    collection.update(preds[1:], target[1:])
    for value in collection.compute().values():
        torch.testing.assert_close(value, zimtohrli(preds, target).double().mean().float(), rtol=1e-6, atol=1e-7)


class _FullStateZimtohrli(Zimtohrli):
    full_state_update = True


@pytest.mark.parametrize("make", [lambda: Zimtohrli(dist_sync_on_step=True), _FullStateZimtohrli],
                         ids=["dist_sync_on_step", "full_state_update"])
def test_unmergeable_settings_are_refused_before_incoming_state_is_read(make):
    metric = make()
    # A meta state is what our own checks would reject first.
    incoming = {name: value.to("meta") for name, value in Zimtohrli().metric_state.items()}
    with pytest.raises(RuntimeError, match="merge_state.*not supported"):
        metric.merge_state(incoming)


def test_merge_counts_once_when_full_state_update_is_merely_falsy():
    class FalsyZimtohrli(Zimtohrli):
        full_state_update = 0

    preds, target = _mono_pairs()
    source = FalsyZimtohrli()
    source.update(preds, target)
    metric = FalsyZimtohrli()
    metric.merge_state(source)
    assert metric.total.item() == source.total.item()


def test_default_float64_still_returns_float32():
    preds, target = _mono_pairs()
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        metric = Zimtohrli()
        batch = metric(preds, target)
        assert batch.dtype == metric.compute().dtype == torch.float32
        assert metric.sum_distance.dtype == torch.float64
    finally:
        torch.set_default_dtype(previous)


def test_compute_keeps_the_last_bits_of_a_sum_above_one(monkeypatch):
    # Distances are multiples of 2**-24. Their float32 sum is exact only below 1.
    values = (torch.arange(101) + round(0.011 * 2**24)).to(torch.float32) / 2**24
    monkeypatch.setattr(metric_module, "zimtohrli", lambda preds, *args, **kwargs: preds[:, 0])
    metric = Zimtohrli()
    in_float32 = torch.tensor(0.0, dtype=torch.float32)
    for batch in values.split(64):
        metric.update(batch[:, None], batch[:, None])
        in_float32 += batch.sum()
    exact = torch.tensor(math.fsum(values.tolist()) / values.numel(), dtype=torch.float32)
    assert metric.sum_distance.item() > 1.0
    assert torch.equal(metric.compute(), exact)
    assert not torch.equal(in_float32 / values.numel(), exact)


@pytest.mark.parametrize(
    ("missing", "narrow_sum"),
    [(("channel_dim", "channel_reduction", "backend"), True), (("channel_dim", "channel_reduction"), False)],
    ids=["0.9.0", "0.9.1-to-0.9.3"],
)
def test_metric_pickled_by_an_old_release(missing, narrow_sum):
    preds, target = _mono_pairs()
    old = Zimtohrli()
    old.update(preds, target)
    mean = old.compute()
    for name in missing:
        delattr(old, name)
    if narrow_sum:
        old.sum_distance = old.sum_distance.float()
        old._defaults["sum_distance"] = old._defaults["sum_distance"].float()
    loaded = pickle.loads(pickle.dumps(old))
    assert loaded.channel_dim is None
    assert (loaded.channel_reduction, loaded.backend) == ("mean", "auto")
    assert loaded.sum_distance.dtype == torch.float64
    loaded.update(preds, target)
    loaded(preds, target)
    torch.testing.assert_close(loaded.compute(), mean)
    loaded.reset()
    assert loaded.sum_distance.dtype == torch.float64


def _out_of_step_worker(rank: int, store: str) -> None:
    torch.set_num_threads(1)
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        if sys.platform == "darwin":
            os.environ["GLOO_SOCKET_IFNAME"] = "lo0"
        elif sys.platform.startswith("linux"):
            os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    preds, target = _mono_pairs()
    preds, target = preds[:1], target[:1]
    bad = preds.clone()
    bad[..., 0] = float("nan")

    def assert_refused(metric, call):
        total, calls = metric.total.item(), metric.update_count
        with pytest.raises(RuntimeError, match="out of step"):
            call()
        assert (metric.total.item(), metric.update_count, metric._is_synced) == (total, calls, False)

    # A call before the process group exists is not one that the ranks must share.
    early = Zimtohrli(dist_sync_on_step=True)
    if rank == 0:
        early(preds, target)

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        # Matching calls, with reset() between, raise nothing.
        for matching in (early, Zimtohrli(dist_sync_on_step=True)):
            matching(preds, target)
            matching.compute()
            matching.reset()
            matching(preds, target)
            matching.compute()

        # forward() rejects a batch on rank 1 alone: both ranks raise at the next step.
        rejected = Zimtohrli(dist_sync_on_step=True)
        rejected(preds, target)
        if rank == 1:
            with pytest.raises(ValueError, match="finite"):
                rejected(bad, target)
        assert_refused(rejected, lambda: rejected(preds, target))
        # The counts can agree again, but the refusal stays on both ranks.
        assert_refused(rejected, (lambda: rejected(preds, target)) if rank == 0 else rejected.compute)

        # The rejected batch is the last one: rank 1 goes straight to compute() while
        # rank 0 is still in forward(), so the counts alone agree.
        last = Zimtohrli(dist_sync_on_step=True)
        last(preds, target)
        if rank == 1:
            with pytest.raises(ValueError, match="finite"):
                last(bad, target)
        assert_refused(last, (lambda: last(preds, target)) if rank == 0 else last.compute)

        # A refusal that only one rank holds reaches the others.
        one_sided = Zimtohrli(dist_sync_on_step=True)
        one_sided._out_of_step = rank == 1
        assert_refused(one_sided, one_sided.compute)

        # Calls made while the metric reports no process group are not counted.
        enabled = [False]
        quiet = Zimtohrli(dist_sync_on_step=True, distributed_available_fn=lambda: enabled[0])
        if rank == 0:
            quiet(preds, target)
        enabled[0] = True
        quiet(preds, target)

        # Known miss: rank 1 skips a batch without calling forward(), so one step
        # pairs wrongly before the counts differ.
        skipped = Zimtohrli(dist_sync_on_step=True)
        skipped(preds, target)
        skipped(preds, target)
        assert_refused(skipped, (lambda: skipped(preds, target)) if rank == 0 else skipped.compute)

        # Without step synchronization a rank may skip a batch.
        default = Zimtohrli()
        if rank == 1:
            with pytest.raises(ValueError, match="finite"):
                default(bad, target)
        default(preds, target)
        default.compute()
        assert default.total.item() == 1
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_refuses_forward_calls_out_of_step(tmp_path):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed gloo backend unavailable")
    _spawn_with_strict_timeout(
        _out_of_step_worker,
        args=(str(tmp_path / "store"),),
        nprocs=2,
        wall_timeout_seconds=60.0,
    )


def _empty_rank_worker(rank: int, store: str) -> None:
    torch.set_num_threads(1)
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        if sys.platform == "darwin":
            os.environ["GLOO_SOCKET_IFNAME"] = "lo0"
        elif sys.platform.startswith("linux"):
            os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        preds, target = _mono_pairs()
        scores = zimtohrli(preds, target).double()
        expected = scores.mean().float()
        failures = []

        def check(name, got, want, **tol):
            if not torch.allclose(got, want, **(tol or {"rtol": 1e-6, "atol": 1e-7}), equal_nan=True):
                failures.append(f"{name}: {got.tolist()} != {want.tolist()}")

        for empty in (0, 1):  # Each rank in turn has no clips.
            full = rank != empty
            clips = slice(None) if full else slice(0, 0)

            never = Zimtohrli()
            if full:
                never.update(preds, target)
            check(f"never updated {empty}", never.compute(), expected)

            blank = Zimtohrli()
            blank.update(preds[clips], target[clips])
            check(f"empty update {empty}", blank.compute(), expected)
            assert blank.total.item() == (3 if full else 0)
            blank.reset()
            blank.update(preds[clips], target[clips])
            check(f"empty after reset {empty}", blank.compute(), expected)

            for on_step in (False, True):
                metric = Zimtohrli(dist_sync_on_step=on_step)
                own = preds[clips].clone().requires_grad_()
                value = metric(own, target[clips])
                want = expected if on_step or full else expected * math.nan
                check(f"forward {empty} {on_step}", value.detach(), want)
                if on_step:
                    value.backward()
                    whole = preds.clone().requires_grad_()
                    zimtohrli(whole, target).mean().backward()
                    check(f"step grad {empty}", own.grad, whole.grad[clips], rtol=1e-4, atol=1e-9)
                check(f"after forward {empty} {on_step}", metric.compute(), expected)

            collection = MetricCollection({"a": Zimtohrli(), "b": Zimtohrli(), "c": Zimtohrli(dist_sync_on_step=True)})
            for epoch in range(2):
                batch = collection(preds[clips], target[clips])
                check(f"collection step {empty} {epoch}", batch["c"], expected)
                if full:
                    collection.update(preds[:1], target[:1])
                want = torch.cat([scores, scores[:1]]).mean().float()
                for name, value in collection.compute().items():
                    check(f"collection {name} {empty} {epoch}", value, want)
                collection.reset()

            running = Running(Zimtohrli(), window=2)
            for clip in range(3):
                running.update(preds[clip:clip + 1] if full else preds[:0], target[clip:clip + 1] if full else target[:0])
            check(f"running {empty}", running.compute(), scores[1:].mean().float())

            tracker = MetricTracker(Zimtohrli(dist_sync_on_step=True), maximize=False)
            for _ in range(2):
                tracker.increment()
                check(f"tracker step {empty}", tracker(preds[clips], target[clips]), expected)
            check(f"tracker all {empty}", tracker.compute_all(), expected.expand(2))

        # A checkpoint holds this rank's totals, even right after a global compute().
        saved = Zimtohrli()
        saved.persistent(True)
        own = slice(0, 1) if rank == 0 else slice(1, 3)
        saved.update(preds[own], target[own])
        check("before save", saved.compute(), expected)
        resumed = Zimtohrli()
        resumed.load_state_dict(saved.state_dict())
        check("resumed", resumed.compute(), expected)

        # A process group of one rank keeps to that rank.
        groups = [dist.new_group([0]), dist.new_group([1])]
        for on_step in (False, True):
            alone = Zimtohrli(process_group=groups[rank], dist_sync_on_step=on_step)
            step = alone(preds[own], target[own])
            check(f"subgroup step {on_step}", step, scores[own].mean().float())
            check(f"subgroup {on_step}", alone.compute(), scores[own].mean().float())

        # Checkpoint recomputation in backward repeats the step collectives on each rank.
        for reentrant in (False, True):
            metric = Zimtohrli(dist_sync_on_step=True)
            for _ in range(2):
                gain = torch.tensor(0.85, requires_grad=True)
                value = checkpoint(lambda g: metric(g * preds[own], target[own]), gain, use_reentrant=reentrant)
                value.backward()
                direct = torch.tensor(0.85, requires_grad=True)
                all_scores = zimtohrli(direct * preds, target)
                (all_scores[own].sum() / 3).backward()
                check(f"checkpoint value {reentrant}", value.detach(), all_scores.detach().double().mean().float())
                check(f"checkpoint grad {reentrant}", gain.grad, direct.grad, rtol=1e-4, atol=1e-7)
            check(f"checkpoint total {reentrant}", metric.compute(), zimtohrli(0.85 * preds, target).double().mean().float())
            assert metric.total.item() == 2 * (own.stop - own.start)

        assert not failures, f"rank {rank}: " + "; ".join(failures)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_rank_without_clips_subgroups_and_checkpoints(tmp_path):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed gloo backend unavailable")
    _spawn_with_strict_timeout(
        _empty_rank_worker,
        args=(str(tmp_path / "store"),),
        nprocs=2,
        wall_timeout_seconds=90.0,
    )
