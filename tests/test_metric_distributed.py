"""Mixed-precision cast hardening, MetricCollection, and two-rank gloo sync for Zimtohrli."""

import os
import socket
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("torchmetrics", reason="requires torchzimtohrli[metrics]")

from torchmetrics import MetricCollection

from torchzimtohrli import Zimtohrli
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


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _dist_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        if sys.platform == "darwin":
            os.environ["GLOO_SOCKET_IFNAME"] = "lo0"
        elif sys.platform.startswith("linux"):
            os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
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


def test_two_rank_gloo_unequal_batches_and_stereo_reset():
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed gloo backend unavailable")
    port = _free_port()
    mp.spawn(
        _dist_worker,
        args=(2, port),
        nprocs=2,
        join=True,
    )


def test_metric_collection_lifecycle_and_casts():
    preds, targets = _mono_pairs()
    scores = zimtohrli(preds, targets)

    collection = MetricCollection({"zimtohrli": Zimtohrli()})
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
