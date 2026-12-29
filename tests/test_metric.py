"""TorchMetrics Audio conventions exercised through the installed package."""

import inspect
import math
import shutil
import sys
import warnings
from functools import partial

import pytest
import torch
import torch.utils.checkpoint

pytest.importorskip("torchmetrics", reason="requires torchzimtohrli[metrics]")

from torchmetrics import Metric

from torchzimtohrli import Zimtohrli, zimtohrli, zimtohrli_details


def pairs():
    target = torch.linspace(-0.75, 0.75, 96)
    preds = torch.stack([target, torch.zeros_like(target), target.roll(17)])
    return preds, target.expand_as(preds)


def test_never_updated_metric_computes_nan_and_warns():
    with pytest.warns(UserWarning, match="was called before the ``update`` method"):
        value = Zimtohrli().compute()
    assert value.shape == () and value.isnan()


def test_waveform_and_all_leading_dimensions():
    preds, target = pairs()
    values = zimtohrli(preds=preds, target=target, fs=48_000)
    assert values.shape == (3,) and values[0] < values[1]
    for i in range(3):
        scalar = zimtohrli(preds[i], target[i])
        assert scalar.shape == ()
        torch.testing.assert_close(
            scalar, zimtohrli_details(reference=target[i], degraded=preds[i]).distance
        )
        torch.testing.assert_close(values[i], scalar)
    p = torch.stack([preds, preds.flip(0)]).transpose(0, 1)
    t = target[:, None, :].expand_as(p)
    channels = zimtohrli(p, t)
    assert channels.shape == (3, 2)
    torch.testing.assert_close(
        channels, zimtohrli_details(reference=t, degraded=p, channel_dim=-2).channel_distances
    )
    torch.testing.assert_close(zimtohrli(p[None], t[None])[0], channels)

    stereo_metric = Zimtohrli(fs=48_000, channel_dim=-2, channel_reduction="rms")
    stereo_metric.update(p, t)
    assert stereo_metric.total.item() == 3
    torch.testing.assert_close(
        stereo_metric.compute(),
        zimtohrli(p, t, channel_dim=-2, channel_reduction="rms").mean(),
    )


def test_torchmetrics_keeps_the_private_names_we_use():
    """Fail by name when a newer TorchMetrics renames something metric.py reaches into."""

    class Plain(Metric):  # none of our overrides
        def update(self):
            pass

        def compute(self):
            pass

    names = (
        "_apply", "_cache", "_computed", "_copy_state_dict", "_device", "_dtype",
        "_defaults", "_enable_grad", "_forward_cache", "_is_synced",
        "_load_from_state_dict", "_persistent", "_reduce_states", "_should_unsync",
        "_to_sync", "_update_count", "_wrap_compute", "_wrap_update", "compute_on_cpu",
    )
    plain = Plain()
    assert [name for name in names if not hasattr(plain, name)] == []
    source = inspect.getsource(sys.modules[Zimtohrli.__module__])
    assert [name for name in names if name not in source] == []


def test_streamed_mean_weights_samples_and_resets():
    preds, target = pairs()
    values = zimtohrli(preds, target)
    metric = Zimtohrli(48_000)
    assert isinstance(metric, Metric) and metric.higher_is_better is False
    metric.update(preds[:1], target[:1])
    torch.testing.assert_close(metric(preds[1:], target[1:]), values[1:].mean())
    torch.testing.assert_close(metric.compute(), values.mean())
    assert metric.total.item() == 3
    metric.reset()
    assert metric.total.item() == 0
    metric.update(preds[1], target[1])
    torch.testing.assert_close(metric.compute(), values[1])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_small_updates_survive_a_large_first_distance(dtype):
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        metric = Zimtohrli()
    finally:
        torch.set_default_dtype(previous)

    # One dropout followed by a much smaller, positive distortion.
    target = torch.tensor([0.5, -0.5] + [0.0] * 10).repeat(8)
    preds = torch.stack([torch.zeros_like(target), target * 1.125])
    scores = zimtohrli(preds, target.expand_as(preds))
    assert 0 < scores[1] < scores[0]
    metric.update(preds[0], target)
    before = metric.sum_distance.item()
    metric.update(preds[1], target)
    assert metric.sum_distance.item() > before
    torch.testing.assert_close(metric.compute(), scores.mean(), atol=0, rtol=1e-6)


def test_update_after_inference_forward():
    preds, target = pairs()
    scores = zimtohrli(preds, target)
    metric = Zimtohrli()
    with torch.inference_mode():
        metric(preds[0], target[0])
        metric.compute()
    metric.update(preds[1], target[1])
    torch.testing.assert_close(metric.compute(), scores[:2].mean())
    last = preds[2].requires_grad_()
    metric(last, target[2]).backward()
    assert last.grad is not None and torch.isfinite(last.grad).all()
    assert metric.update_count == metric.total.item() == 3
    torch.testing.assert_close(metric.compute(), scores.mean())


def test_prediction_gradients_survive_forward():
    preds, target = pairs()
    pred = preds[2].clone().requires_grad_()
    # Both scores track gradients, but only the first copy connects to pred.
    scores = zimtohrli(torch.stack((pred, pred.detach())), target[:2])
    torch.testing.assert_close(scores[0], scores[1])
    (control,) = torch.autograd.grad(scores[1], pred, retain_graph=True)
    assert control.count_nonzero() == 0
    (grad,) = torch.autograd.grad(scores[0], pred)
    assert grad.isfinite().all() and grad.abs().max() > 0

    metric = Zimtohrli()
    value = metric(pred, target[2])
    value.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().max() > 0
    assert not metric.sum_distance.requires_grad


def test_no_implicit_broadcast_or_resampling():
    preds, target = pairs()
    with pytest.raises(ValueError, match="48000"):
        Zimtohrli(fs=16_000)
    with pytest.raises(ValueError, match="48000"):
        zimtohrli(preds, target, fs=44_100)
    with pytest.raises(RuntimeError, match="same shape"):
        zimtohrli(preds, target[:1])
    for shape in ((), (0,), (0, 1), (1, 0), (2, 0, 1), (2, 2, 0)):
        x = torch.zeros(shape)
        with pytest.raises(ValueError, match="nonempty"):
            zimtohrli(x, x)


@pytest.mark.parametrize("use_forward", [False, True])
def test_metric_device_preflight_preserves_accumulated_observations(use_forward):
    preds, target = pairs()
    metric = Zimtohrli()
    metric.update(preds[1:], target[1:])
    previous = metric.sum_distance.clone()
    assert previous > 0
    # The functional scorer rejects meta tensors. A placement error here
    # must therefore occur before scoring, even on a CPU-only worker.
    elsewhere = torch.empty_like(preds, device="meta")
    call = metric if use_forward else metric.update
    with pytest.raises(RuntimeError, match=r"metric\.to\(preds\.device\)"):
        call(elsewhere, elsewhere)
    assert metric.update_count == 1 and metric.total.item() == 2
    torch.testing.assert_close(metric.sum_distance, previous)
    call(preds[:1], target[:1])
    assert metric.update_count == 2 and metric.total.item() == 3
    torch.testing.assert_close(metric.compute(), zimtohrli(preds, target).mean())


@pytest.mark.parametrize("use_forward", [False, True])
def test_valid_cpu_pair_on_another_metric_device_is_not_counted(use_forward):
    preds, target = pairs()
    metric = Zimtohrli()
    metric.update(preds[:1], target[:1])
    metric.to("meta")
    assert metric.update_count == 1
    call = metric if use_forward else metric.update
    with pytest.raises(RuntimeError, match=r"metric\.to\(preds\.device\)"):
        call(preds[1:], target[1:])
    assert metric.update_count == 1


@pytest.mark.parametrize("use_forward", [False, True])
def test_specialized_validation_exception_keeps_identity_and_context(use_forward):
    class InvalidView(ValueError):
        def __init__(self, axis, extent):
            super().__init__(axis, extent)

    failure = InvalidView("time", 96)

    class RestrictedWaveform(torch.Tensor):
        def reshape(self, *args, **kwargs):
            raise failure

    preds, target = pairs()
    metric = Zimtohrli()
    metric.update(preds[:1], target[:1])
    call = metric if use_forward else metric.update
    with pytest.raises(InvalidView) as raised:
        call(preds.as_subclass(RestrictedWaveform), target)
    assert raised.value is failure and failure.args == ("time", 96)
    assert failure.__notes__ == ["target = reference, preds = estimate"]
    assert metric.update_count == 1 and metric.total.item() == 1


@pytest.mark.parametrize("use_forward", [False, True])
def test_rejected_batches_preserve_count_mean_and_recovery(use_forward):
    preds, target = pairs()
    metric = Zimtohrli()
    call = metric if use_forward else metric.update
    with pytest.raises(TypeError, match="dtype"):
        call(preds.double(), target)
    assert not metric.update_called
    metric.update(preds[1:], target[1:])
    before = metric.compute().clone()
    previous_sum = metric.sum_distance.clone()
    assert before > 0
    empty = torch.empty(0)
    no_channels = torch.empty(2, 0, 1)
    sample = torch.ones(1)
    for error, message, bad_preds, bad_target in [
        (RuntimeError, "same shape", preds, target[:1]),
        (ValueError, "nonempty", empty, empty),
        (ValueError, "nonempty", empty.double(), empty.double()),
        (ValueError, "preds .*nonempty", empty, sample),
        (ValueError, "target .*nonempty", sample, empty),
        (ValueError, "nonempty", preds[:, :0], target[:, :0]),
        (ValueError, "nonempty", preds[:0], target[:0]),
        (ValueError, "nonempty", no_channels, no_channels),
        (TypeError, "dtype", preds, target.double()),
        (ValueError, "finite samples", preds * float("nan"), target),
        (ValueError, "samples must lie", preds, target + 2),
        (ValueError, "same device", preds, target.to("meta")),
    ]:
        with pytest.raises(error, match=message):
            call(bad_preds, bad_target)
        assert metric.update_count == 1 and metric.total.item() == 2
        torch.testing.assert_close(metric.sum_distance, previous_sum, rtol=0, atol=0)
        torch.testing.assert_close(metric.compute(), before)
    call(preds[:1], target[:1])
    assert metric.update_count == 2 and metric.total.item() == 3
    torch.testing.assert_close(metric.compute(), zimtohrli(preds, target).mean())
    # A one-sample clip counts even when its score is zero.
    call(sample, torch.zeros_like(sample))
    assert metric.update_count == 3 and metric.total.item() == 4
    whole = zimtohrli(preds, target).double().sum()
    torch.testing.assert_close(metric.compute(), (whole / 4).float(), rtol=0, atol=1e-6)


def test_rejected_gradient_budget_preserves_state_even_inside_no_grad():
    preds, target = pairs()
    metric = Zimtohrli()
    metric.update(preds, target)
    long = torch.zeros(2, 480_001, requires_grad=True)
    with torch.no_grad(), pytest.raises(ValueError, match="autograd requires"):
        metric(long, long)
    assert metric.update_count == 1 and metric.total.item() == 3
    torch.testing.assert_close(metric.compute(), zimtohrli(preds, target).mean())


def test_metric_preflight_preserves_pair_validation():
    valid = torch.zeros(4)
    for call in (zimtohrli, Zimtohrli().update):
        with pytest.raises(TypeError, match=r"preds \(estimate\) must be a dense"):
            call(None, valid)
        with pytest.raises(TypeError, match=r"target \(reference\) must be a dense"):
            call(valid, None)
        with pytest.raises(ValueError, match="same device"):
            call(valid, torch.empty_like(valid, device="meta"))
        with pytest.raises(TypeError, match=r"estimate must have dtype.*preds = estimate"):
            call(valid.double(), valid)
        with pytest.raises(ValueError, match=r"reference samples must lie.*target = reference"):
            call(valid, valid + 2)


def test_argument_roles_reach_pcm_validation():
    # Numeric distances often agree in both directions. A nonfinite sample
    # must instead identify the correct operand in every public interface.
    valid = torch.zeros(1, 1, 96)
    bad = valid.clone()
    bad[..., 10] = float("nan")
    for role, preds, target in (("reference", valid, bad), ("estimate", bad, valid)):
        message = f"{role} must contain only finite samples"
        argument = "target" if role == "reference" else "preds"
        tensor_message = f"{message}.*{argument} = {role}"
        with pytest.raises(ValueError, match=tensor_message):
            zimtohrli(preds, target)
        with pytest.raises(ValueError, match=tensor_message):
            Zimtohrli().update(preds, target)
        details_arg = "reference" if role == "reference" else "degraded"
        details_message = f"{message}.*{details_arg} = {role}"
        with pytest.raises(ValueError, match=details_message):
            zimtohrli_details(reference=target[0], degraded=preds[0])
        with pytest.raises(ValueError, match=details_message):
            zimtohrli_details(reference=target, degraded=preds, channel_dim=-2)


def test_reference_priority_can_change_the_distance_on_a_tie():
    from torchzimtohrli._alignment import align
    from torchzimtohrli._nsim import nsim

    # After (1, 1), both axial moves have zero local cost. The reference
    # advances first, pairing silence in one order and a peak in the other.
    a = torch.tensor([0.0, 10.0, 0.0]).reshape(1, 3, 1)
    b = torch.tensor([0.0, 0.0, 10.0]).reshape(1, 3, 1)
    refs, estimates = torch.cat([a, b]), torch.cat([b, a])
    paths, lengths = align(refs, estimates)
    assert lengths.tolist() == [3, 3]
    assert paths[:, :3].tolist() == [[[0, 0], [1, 1], [2, 1]]] * 2
    scores = 1 - nsim(refs, estimates, paths, lengths)
    assert abs(scores[0] - scores[1]) > 1e-4


def test_full_trial_limit_before_functional_reshape():
    # Reject oversized views before any materialization or sample processing.
    for lanes, samples, bound in ((28, 816_001, 816_000), (29, 384_001, 384_000)):
        signal = torch.tensor(0.0).expand(lanes, samples)
        with pytest.raises(ValueError, match=f"{bound} samples"):
            zimtohrli(signal, signal)
    # The old cap would reject this view before validating the samples.
    bad = torch.tensor(float("nan")).expand(14, 2, 816_000)
    with pytest.raises(ValueError, match="reference must contain only finite"):
        zimtohrli(bad, bad)


def _check_recovery(metric, batch, cached, previous, preds, target):
    previous_sum, previous_cache = previous
    assert metric.update_count == 1 and metric.total.item() == 2
    torch.testing.assert_close(metric.sum_distance, previous_sum, rtol=0, atol=0)
    assert metric._computed is cached and metric._forward_cache is batch
    assert metric._cache is previous_cache and not metric._is_synced
    assert metric._to_sync == metric.sync_on_compute and metric._should_unsync
    assert metric.compute_on_cpu and not metric._enable_grad
    torch.testing.assert_close(metric.compute(), (previous_sum / 2).float())

    prediction = preds[2].clone().requires_grad_()
    score = metric(prediction, target[2])
    score.backward()
    assert prediction.grad.isfinite().all() and prediction.grad.abs().amax() > 0
    assert not metric.sum_distance.requires_grad
    assert metric.update_count == 2 and metric.total.item() == 3
    torch.testing.assert_close(metric.compute(), zimtohrli(preds, target).mean())


@pytest.mark.parametrize("use_forward", [False, True])
def test_scoring_exception_preserves_local_history_and_next_gradient(use_forward):
    failure = ArithmeticError("unable to flatten the validated waveform")

    class Unscorable(torch.Tensor):
        def flatten(self, *args, **kwargs):
            # _score flattens the validated [B,C,T] operands before filtering.
            assert torch.is_grad_enabled() == use_forward
            raise failure

    preds, target = pairs()
    metric = Zimtohrli(compute_on_cpu=True)
    batch = metric(preds[:2], target[:2])
    forward_cache = metric._forward_cache
    assert forward_cache is not None and torch.equal(forward_cache, batch)
    assert not forward_cache.requires_grad
    cached = metric.compute()
    previous = metric.sum_distance.clone(), metric._cache
    call = metric if use_forward else metric.update
    with torch.no_grad():
        with pytest.raises(ArithmeticError) as raised:
            call(preds[2].as_subclass(Unscorable), target[2])
        assert not torch.is_grad_enabled()
    assert raised.value is failure
    _check_recovery(metric, forward_cache, cached, previous, preds, target)


@pytest.mark.parametrize("on_step", [False, True])
def test_sync_callback_failure_restores_local_history_and_next_gradient(on_step):
    # Exercise the framework's real sync path with a one-participant callback.
    # A failed second field must leave neither a partial cache nor a new batch.
    failure = RuntimeError("count gather failed")
    failing = False
    seen = []

    def gather(value, group):
        if failing:
            seen.append(value.dtype)
            if not value.is_floating_point():
                raise failure
        return [value]

    preds, target = pairs()
    metric = Zimtohrli(
        compute_on_cpu=True, dist_sync_on_step=on_step,
        distributed_available_fn=lambda: True, dist_sync_fn=gather,
    )
    batch = metric(preds[:2], target[:2])
    forward_cache = metric._forward_cache
    assert forward_cache is not None and torch.equal(forward_cache, batch)
    assert not forward_cache.requires_grad
    # For compute failure we need a cache miss to reach the callback. A synchronized compute()
    # keeps no mean, so we save one here to see that the failure leaves it alone.
    cached = metric._computed = metric.compute() if on_step else None
    previous = metric.sum_distance.clone(), metric._cache
    failing = True
    with pytest.raises(RuntimeError) as raised:
        if on_step:
            metric(preds[2], target[2])
        else:
            metric.compute()
    assert raised.value is failure
    assert seen == [metric.sum_distance.dtype, metric.total.dtype]
    failing = False
    _check_recovery(metric, forward_cache, cached, previous, preds, target)


def test_inference_gradient_budget_precedes_flattening():
    metric = Zimtohrli()
    expanded = torch.zeros(2, 15_001).expand(32, -1, -1).requires_grad_()
    dense = expanded.contiguous()
    with torch.inference_mode():
        for preds in (dense, expanded):
            with pytest.raises(ValueError, match="autograd requires"):
                metric(preds, dense.detach())
        assert metric.total.item() == 0
        short = expanded.detach()[..., :257]
        assert metric(short, dense.detach()[..., :257]).item() == 0


@pytest.mark.parametrize("operation", ["load", "merge"])
def test_state_transfer_invalidates_cached_mean(operation):
    preds, target = pairs()
    donor, receiver = Zimtohrli(), Zimtohrli()
    donor.persistent(True)
    receiver.persistent(True)
    donor.update(preds[1], target[1])
    receiver.update(target[:2], target[:2])
    assert receiver.compute().item() == 0 < donor.compute().item()
    if operation == "load":
        receiver.load_state_dict(donor.state_dict())
        expected = donor.compute()
    else:
        receiver.merge_state(donor)
        expected = donor.compute() / 3
    torch.testing.assert_close(receiver.compute(), expected)


@pytest.mark.parametrize("as_dict", [False, True], ids=["metric", "dict"])
def test_merge_state_preserves_source_and_invalidates_cached_mean(as_dict):
    preds, target = pairs()
    donor, receiver = Zimtohrli(), Zimtohrli()
    donor.update(preds[:1], target[:1])
    receiver.update(preds[1:2], target[1:2])
    cached = receiver.compute()
    donor_sum = donor.sum_distance.clone()
    donor_total = donor.total.clone()
    donor_sum_ptr = donor.sum_distance.data_ptr()
    donor_total_ptr = donor.total.data_ptr()

    incoming = donor.metric_state if as_dict else donor
    receiver.merge_state(incoming)

    assert receiver._computed is None
    assert receiver.sum_distance.device == receiver.total.device == receiver.device == torch.device("cpu")
    assert receiver.sum_distance.dtype == torch.float64 and receiver.total.dtype == torch.int64
    assert not receiver.sum_distance.requires_grad and not receiver.total.requires_grad
    assert receiver.total.item() == 2
    recomputed = receiver.compute()
    assert recomputed is not cached
    torch.testing.assert_close(recomputed, zimtohrli(preds[:2], target[:2]).mean())
    assert torch.equal(donor.sum_distance, donor_sum) and torch.equal(donor.total, donor_total)
    assert donor.sum_distance.data_ptr() == donor_sum_ptr
    assert donor.total.data_ptr() == donor_total_ptr
    receiver.update(preds[2:], target[2:])
    assert receiver.total.item() == 3
    torch.testing.assert_close(receiver.compute(), zimtohrli(preds, target).mean())


@pytest.mark.parametrize("as_dict", [False, True], ids=["metric", "dict"])
def test_merge_state_rejects_cross_device_meta_without_mutating_receiver(as_dict):
    preds, target = pairs()
    receiver = Zimtohrli()
    receiver.update(preds[:2], target[:2])
    cached = receiver.compute()
    before_sum, before_total = receiver.sum_distance.clone(), receiver.total.clone()

    meta_donor = Zimtohrli().to("meta")
    incoming_meta = meta_donor.metric_state if as_dict else meta_donor
    with pytest.raises(RuntimeError, match=r"meta.*cpu"):
        receiver.merge_state(incoming_meta)
    assert receiver.sum_distance.device == receiver.total.device == receiver.device == torch.device("cpu")
    assert torch.equal(receiver.sum_distance, before_sum) and torch.equal(receiver.total, before_total)
    assert receiver.update_count == 1 and receiver._computed is cached
    receiver.update(preds[2:], target[2:])
    assert receiver.total.item() == 3
    torch.testing.assert_close(receiver.compute(), zimtohrli(preds, target).mean())

    meta_receiver = Zimtohrli().to("meta")
    cpu_donor = Zimtohrli()
    cpu_donor.update(preds[:1], target[:1])
    donor_sum, donor_total = cpu_donor.sum_distance.clone(), cpu_donor.total.clone()
    incoming_cpu = cpu_donor.metric_state if as_dict else cpu_donor
    with pytest.raises(RuntimeError, match=r"cpu.*meta"):
        meta_receiver.merge_state(incoming_cpu)
    assert meta_receiver.sum_distance.is_meta and meta_receiver.total.is_meta
    assert cpu_donor.sum_distance.device == torch.device("cpu")
    assert torch.equal(cpu_donor.sum_distance, donor_sum) and torch.equal(cpu_donor.total, donor_total)


def test_merge_state_leaves_subclass_states_to_torchmetrics():
    class WithWorst(Zimtohrli):
        def __init__(self) -> None:
            super().__init__()
            self.add_state(
                "worst", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="max"
            )

    preds, target = pairs()
    receiver, source = WithWorst(), WithWorst()
    receiver.update(preds[:1], target[:1])
    source.update(preds[1:2], target[1:2])
    source.worst.fill_(12.5)
    receiver.merge_state(source)
    assert receiver.worst.item() == 12.5 and receiver.worst.dtype == torch.float32
    assert receiver.total.item() == 2
    torch.testing.assert_close(receiver.compute(), zimtohrli(preds[:2], target[:2]).mean())
    # The package's own states stay checked on a subclass.
    source.total = source.total.double()
    with pytest.raises(TypeError, match="incoming 'total'"):
        receiver.merge_state(source)
    assert receiver.total.item() == 2


def test_merge_state_preserves_torchmetrics_invalid_input_errors():
    class OtherMetric(Metric):
        def __init__(self) -> None:
            super().__init__()
            # Mirror Zimtohrli's exact state names and dtypes so bypassing
            # TorchMetrics' class check would merge silently instead of raising.
            self.add_state("sum_distance", default=torch.tensor(0.5, dtype=torch.float64), dist_reduce_fx="sum")
            self.add_state("total", default=torch.tensor(1, dtype=torch.int64), dist_reduce_fx="sum")

        def update(self) -> None:
            return None

        def compute(self) -> torch.Tensor:
            return self.sum_distance / self.total

    preds, target = pairs()
    receiver = Zimtohrli()
    receiver.update(preds[:1], target[:1])
    before_sum, before_total = receiver.sum_distance.clone(), receiver.total.clone()
    cached = receiver.compute()
    for bad in (OtherMetric(), [Zimtohrli()], 42):
        with pytest.raises(ValueError):
            receiver.merge_state(bad)
        assert torch.equal(receiver.sum_distance, before_sum)
        assert torch.equal(receiver.total, before_total)
        assert receiver._computed is cached


def test_metric_backend_validation_and_forwarding(monkeypatch):
    preds, target = pairs()
    assert Zimtohrli().backend == "auto"
    with pytest.raises(TypeError):
        Zimtohrli(48_000, "torch")
    with pytest.raises(TypeError, match="backend"):
        Zimtohrli(backend=True)
    with pytest.raises(ValueError, match="backend"):
        Zimtohrli(backend="invalid")

    metric = Zimtohrli(backend="torch")
    assert metric.backend == "torch"
    seen = []
    real_zimtohrli = zimtohrli

    def spy(p, t, fs=48_000, *, channel_dim=None, channel_reduction="mean", backend="auto"):
        seen.append((channel_dim, channel_reduction, backend))
        return real_zimtohrli(
            p,
            t,
            fs,
            channel_dim=channel_dim,
            channel_reduction=channel_reduction,
            backend=backend,
        )

    monkeypatch.setattr("torchzimtohrli.metric.zimtohrli", spy)
    batch = metric(preds[:2], target[:2])
    metric.update(preds[2:], target[2:])
    assert seen == [(None, "mean", "torch"), (None, "mean", "torch")]
    torch.testing.assert_close(batch, real_zimtohrli(preds[:2], target[:2], backend="torch").mean())
    torch.testing.assert_close(metric.compute(), real_zimtohrli(preds, target, backend="torch").mean())
    assert metric.clone().backend == "torch"

    monkeypatch.undo()
    fused = Zimtohrli(backend="cuda_fused")
    assert fused.backend == "cuda_fused"
    with pytest.raises(ValueError, match="CUDA waveforms"):
        fused.update(preds[:1], target[:1])
    assert fused.total.item() == 0 and fused.update_count == 0


_HAS_CHECKPOINT_EARLY_STOP = (
    "early_stop" in inspect.signature(torch.utils.checkpoint.checkpoint).parameters
)


@pytest.mark.parametrize(
    ("use_reentrant", "ckpt_kwargs", "post_square"),
    [
        (True, {}, True),
        (True, {}, False),
        (False, {}, True),
        pytest.param(
            False,
            {"debug": True},
            True,
            marks=pytest.mark.skipif(
                sys.platform == "linux" and shutil.which("addr2line") is None,
                reason="checkpoint debug=True needs addr2line from binutils to symbolize tracebacks",
            ),
        ),
        (False, {}, False),
        pytest.param(
            False,
            {"early_stop": False},
            False,
            marks=pytest.mark.skipif(
                not _HAS_CHECKPOINT_EARLY_STOP,
                reason="torch.utils.checkpoint.checkpoint early_stop requires PyTorch >= 2.9",
            ),
        ),
    ],
    ids=[
        "reentrant-square",
        "reentrant-direct",
        "nonreentrant-square",
        "nonreentrant-square-debug",
        # Nothing later saves the metric output here. The first is a control. The second runs the
        # whole recomputation, so it also fails without our guard.
        "nonreentrant-direct",
        "nonreentrant-direct-no-early-stop",
    ],
)
def test_checkpoint_recomputation_counts_waveforms_once_and_matches_gradients(
    use_reentrant, ckpt_kwargs, post_square
):
    preds, target = pairs()

    def apply(metric, x):
        value = metric(x, target)
        return value.square() if post_square else value

    ref_metric = Zimtohrli()
    y_ref = preds.clone().requires_grad_()
    ref_loss = apply(ref_metric, y_ref)
    ref_loss.backward()
    expected_total = ref_metric.total.clone()
    expected_sum = ref_metric.sum_distance.clone()
    expected_compute = ref_metric.compute().clone()
    expected_grad = y_ref.grad.clone()
    assert expected_total.item() == 3 and ref_metric.update_count == 1
    assert torch.isfinite(expected_grad).all() and expected_grad.abs().max() > 0

    metric = Zimtohrli()
    y = preds.clone().requires_grad_()
    loss = torch.utils.checkpoint.checkpoint(
        lambda x: apply(metric, x),
        y,
        use_reentrant=use_reentrant,
        **ckpt_kwargs,
    )
    assert torch.equal(loss.detach(), ref_loss.detach())
    assert torch.equal(metric.total, expected_total) and metric.update_count == 1
    assert torch.equal(metric.sum_distance, expected_sum)

    loss.backward()
    assert torch.equal(metric.total, expected_total)
    assert metric.update_count == 1
    assert torch.equal(metric.sum_distance, expected_sum)
    assert torch.equal(metric.compute(), expected_compute)
    assert torch.equal(y.grad, expected_grad)
    assert not metric.sum_distance.requires_grad and not metric.total.requires_grad
    assert metric._forward_cache is not None and not metric._forward_cache.requires_grad

    # Ordinary accumulation outside backward still counts a second batch normally.
    metric(preds.detach(), target)
    assert metric.total.item() == 6 and metric.update_count == 2
    assert torch.equal(metric.sum_distance, expected_sum + expected_sum)

    if not use_reentrant and not ckpt_kwargs:
        grad_metric = Zimtohrli()
        y_ag = preds.clone().requires_grad_()
        ag_loss = torch.utils.checkpoint.checkpoint(
            lambda x: apply(grad_metric, x), y_ag, use_reentrant=False
        )
        (ag_grad,) = torch.autograd.grad(ag_loss, y_ag)
        assert torch.equal(ag_grad, expected_grad)
        assert torch.equal(grad_metric.total, expected_total) and grad_metric.update_count == 1
        assert torch.equal(grad_metric.sum_distance, expected_sum)


@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "nonreentrant"])
def test_checkpoint_negative_control_double_counts_without_guard(use_reentrant, monkeypatch):
    preds, target = pairs()
    ref_metric = Zimtohrli()
    y_ref = preds.clone().requires_grad_()
    ref_metric(y_ref, target).square().backward()
    expected_total = ref_metric.total.clone()
    expected_sum = ref_metric.sum_distance.clone()

    # Fail-closed control: without the backward-task guard, checkpoint
    # recomputation through Zimtohrli.forward must double-count both modes.
    monkeypatch.setattr("torchzimtohrli.metric._in_autograd_backward", lambda: False)
    metric = Zimtohrli()
    y = preds.clone().requires_grad_()
    loss = torch.utils.checkpoint.checkpoint(
        lambda x: metric(x, target).square(), y, use_reentrant=use_reentrant
    )
    assert torch.equal(metric.total, expected_total) and metric.update_count == 1
    loss.backward()
    assert metric.total.item() == expected_total.item() * 2
    assert metric.update_count == 2
    assert torch.equal(metric.sum_distance, expected_sum + expected_sum)


@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "nonreentrant"])
def test_checkpoint_preserves_prior_state_reset_cache_and_retain_graph(use_reentrant):
    preds, target = pairs()

    # 1. Pre-existing update + checkpointed batch + retain_graph=True second backward.
    ref_metric = Zimtohrli()
    ref_metric.update(preds[:1], target[:1])
    y_ref = preds[1:].clone().requires_grad_()
    ref_metric(y_ref, target[1:]).square().backward()

    metric = Zimtohrli()
    metric.update(preds[:1], target[:1])
    y = preds[1:].clone().requires_grad_()
    loss = torch.utils.checkpoint.checkpoint(
        lambda x: metric(x, target[1:]).square(), y, use_reentrant=use_reentrant
    )
    cached = metric.compute()
    loss.backward(retain_graph=True)
    assert torch.equal(y.grad, y_ref.grad)
    assert metric.total.item() == 3 and metric.update_count == 2
    assert torch.equal(metric.sum_distance, ref_metric.sum_distance)
    assert metric._computed is cached

    y.grad.zero_()
    loss.backward()
    assert torch.equal(y.grad, y_ref.grad)
    assert metric.total.item() == 3 and metric.update_count == 2
    assert torch.equal(metric.sum_distance, ref_metric.sum_distance)
    assert metric._computed is cached

    # 2. reset() between checkpoint forward and backward stays reset after recomputation.
    reset_metric = Zimtohrli()
    y_reset = preds[1:].clone().requires_grad_()
    reset_loss = torch.utils.checkpoint.checkpoint(
        lambda x: reset_metric(x, target[1:]).square(), y_reset, use_reentrant=use_reentrant
    )
    assert reset_metric.total.item() == 2 and reset_metric.update_count == 1
    reset_metric.reset()
    assert reset_metric.total.item() == 0 and reset_metric.update_count == 0
    reset_loss.backward()
    assert reset_metric.total.item() == 0 and reset_metric.update_count == 0
    assert reset_metric.sum_distance.item() == 0.0
    assert torch.equal(y_reset.grad, y_ref.grad)


@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "nonreentrant"])
def test_checkpoint_direct_update_and_dist_sync_on_step_count_once(use_reentrant, monkeypatch):
    preds, target = pairs()

    # 1. Direct metric.update inside a checkpointed region counts once.
    def block(metric, x):
        metric.update(x, target)
        return (x - target).square().mean()

    ref_metric = Zimtohrli()
    y_ref = preds.clone().requires_grad_()
    block(ref_metric, y_ref).backward()

    metric = Zimtohrli()
    y = preds.clone().requires_grad_()
    loss = torch.utils.checkpoint.checkpoint(
        lambda x: block(metric, x), y, use_reentrant=use_reentrant
    )
    loss.backward()
    assert torch.equal(metric.total, ref_metric.total) and metric.update_count == 1
    assert torch.equal(metric.sum_distance, ref_metric.sum_distance)
    assert torch.equal(y.grad, y_ref.grad)

    # Negative control for direct update inside checkpoint.
    monkeypatch.setattr("torchzimtohrli.metric._in_autograd_backward", lambda: False)
    unguarded = Zimtohrli()
    y_neg = preds.clone().requires_grad_()
    torch.utils.checkpoint.checkpoint(
        lambda x: block(unguarded, x), y_neg, use_reentrant=use_reentrant
    ).backward()
    assert unguarded.total.item() == 6 and unguarded.update_count == 2
    monkeypatch.undo()

    # 2. dist_sync_on_step=True (_forward_full_state_update path) counts once.
    synced_ref = Zimtohrli(
        dist_sync_on_step=True,
        distributed_available_fn=lambda: True,
        dist_sync_fn=lambda value, group: [value],
    )
    y_sref = preds.clone().requires_grad_()
    synced_ref(y_sref, target).square().backward()

    synced = Zimtohrli(
        dist_sync_on_step=True,
        distributed_available_fn=lambda: True,
        dist_sync_fn=lambda value, group: [value],
    )
    y_s = preds.clone().requires_grad_()
    torch.utils.checkpoint.checkpoint(
        lambda x: synced(x, target).square(), y_s, use_reentrant=use_reentrant
    ).backward()
    assert torch.equal(synced.total, synced_ref.total) and synced.update_count == 1
    assert torch.equal(synced.sum_distance, synced_ref.sum_distance)
    assert torch.equal(y_s.grad, y_sref.grad)


@pytest.mark.parametrize("guarded", [True, False], ids=["guarded", "control-without-guard"])
def test_reentrant_checkpoint_inside_nonreentrant_checkpoint_counts_once(guarded, monkeypatch):
    preds, target = pairs()
    ref_metric = Zimtohrli()
    y_ref = preds.clone().requires_grad_()
    ref_metric(y_ref, target).square().backward()

    if not guarded:  # Without the backward-task guard the recomputation counts again.
        monkeypatch.setattr("torchzimtohrli.metric._in_autograd_backward", lambda: False)
    metric = Zimtohrli()
    y = preds.clone().requires_grad_()
    checkpoint = torch.utils.checkpoint.checkpoint
    loss = checkpoint(
        lambda a: checkpoint(lambda b: metric(b, target).square(), a, use_reentrant=True),
        y,
        use_reentrant=False,
    )
    loss.backward()
    assert torch.equal(y.grad, y_ref.grad)
    times = 1 if guarded else 3
    assert metric.total.item() == times * 3 and metric.update_count == times
    assert torch.equal(metric.sum_distance, times * ref_metric.sum_distance)


@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "nonreentrant"])
def test_checkpoint_in_compiled_caller_counts_once(use_reentrant):
    preds, target = pairs()
    ref_metric = Zimtohrli()
    y_ref = preds.clone().requires_grad_()
    ref_metric(y_ref, target).square().backward()

    metric = Zimtohrli()

    @torch.compile(backend="eager")
    def step(x):
        return torch.utils.checkpoint.checkpoint(
            lambda a: metric(a, target).square(), x, use_reentrant=use_reentrant
        )

    y = preds.clone().requires_grad_()
    step(y).backward()
    assert torch.equal(y.grad, y_ref.grad)
    assert metric.total.item() == 3 and metric.update_count == 1
    assert torch.equal(metric.sum_distance, ref_metric.sum_distance)


def test_backward_hook_returns_score_without_accumulating_documented_tradeoff():
    # Documented trade-off of torch._C._current_graph_task_id() != -1:
    # calls inside a backward hook still return the batch score, while skipping
    # persistent state updates.
    preds, target = pairs()
    expected = zimtohrli(preds[:1], target[:1]).mean()
    metric = Zimtohrli()
    observed = []

    probe = torch.ones(1, requires_grad=True)

    def hook(grad):
        observed.append(metric(preds[:1], target[:1]))
        metric.update(preds[1:], target[1:])
        return grad

    probe.register_hook(hook)
    probe.square().sum().backward()

    assert len(observed) == 1
    assert torch.equal(observed[0], expected)
    assert metric.total.item() == 0 and metric.update_count == 0
    assert metric.sum_distance.item() == 0.0


def _quiet_tone_pair() -> tuple[torch.Tensor, torch.Tensor]:
    # Compact deterministic 440 Hz / 880 Hz pair (8 samples): positive distance in (0, 1),
    # which rounds to 0.0 when added to float16(2048.0) (ULP = 2.0) while keeping tests <50 ms.
    t = torch.arange(8, dtype=torch.float32) / 48000.0
    ref = 0.5 * torch.sin(2.0 * torch.pi * 440.0 * t + 0.3)
    pred = ref + 0.4 * torch.sin(2.0 * torch.pi * 880.0 * t + 0.1)
    return pred, ref


_QUIET_PAIR_DISTANCE: float | None = None


def _quiet_pair_and_distance() -> tuple[torch.Tensor, torch.Tensor, float]:
    global _QUIET_PAIR_DISTANCE
    pred, ref = _quiet_tone_pair()
    if _QUIET_PAIR_DISTANCE is None:
        _QUIET_PAIR_DISTANCE = zimtohrli(pred, ref).double().item()
    return pred, ref, _QUIET_PAIR_DISTANCE


class _UncheckedStateDictMetric(Zimtohrli):
    """Planted-mistake control: pre-fix _load_from_state_dict and _reduce_states delegate directly to Metric."""

    def _load_from_state_dict(self, *args, **kwargs) -> None:
        self._computed = None
        Metric._load_from_state_dict(self, *args, **kwargs)

    def _reduce_states(self, incoming_state) -> None:
        Metric._reduce_states(self, incoming_state)


class TestMetricStateDictDtypeHardening:
    def test_load_state_dict_promotes_witnesses_and_merges(self):
        # Witness 1: float16(65500.0) / int32(65500) across assign and parent-module wrapping.
        pair_pred, pair_ref, pair_dist = _quiet_pair_and_distance()
        assert 0.0 < pair_dist < 1.0

        for assign in (False, True):
            for wrap in (False, True):
                metric = Zimtohrli()
                metric.persistent(True)
                metric.load_state_dict({
                    "sum_distance": torch.tensor(1.0, dtype=torch.float64),
                    "total": torch.tensor(1, dtype=torch.int64),
                })
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    cached = metric.compute()
                assert cached.item() == 1.0

                src_sum = torch.tensor(65500.0, dtype=torch.float16)
                expected_loaded = src_sum.double().item()  # 65504.0 in IEEE-754 float16
                src_total = torch.tensor(65500, dtype=torch.int32)
                if wrap:
                    holder = torch.nn.ModuleDict({"metric": metric})
                    state = {"metric.sum_distance": src_sum, "metric.total": src_total}
                else:
                    holder = metric
                    state = {"sum_distance": src_sum, "total": src_total}

                result = holder.load_state_dict(state, strict=True, assign=assign)
                assert result.missing_keys == []
                assert result.unexpected_keys == []
                assert metric.sum_distance.dtype == torch.float64
                assert metric.total.dtype == torch.int64
                assert metric.dtype == torch.float64
                assert metric.sum_distance.item() == expected_loaded
                assert metric.total.item() == 65500
                assert metric._computed is None
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    torch.testing.assert_close(
                        metric.compute(),
                        torch.tensor(expected_loaded / 65500, dtype=torch.float32),
                    )

                # Mutating source tensors after load must not alias metric state.
                src_sum.fill_(0.0)
                src_total.fill_(0)
                assert metric.sum_distance.item() == expected_loaded
                assert metric.total.item() == 65500

                # Subsequent update accumulates cleanly in float64 without overflow or collapse.
                expected_sum = expected_loaded
                expected_total = 65500
                if assign == wrap:
                    metric.update(pair_pred, pair_ref)
                    expected_sum += pair_dist
                    expected_total += 1
                    assert metric.sum_distance.dtype == torch.float64
                    assert metric.total.dtype == torch.int64
                    assert metric.sum_distance.item() == pytest.approx(expected_sum, rel=1e-12, abs=0.0)
                    assert metric.total.item() == expected_total

                # Merging into a fresh Zimtohrli succeeds cleanly.
                receiver = Zimtohrli()
                receiver.merge_state(metric)
                assert receiver.sum_distance.dtype == torch.float64
                assert receiver.total.dtype == torch.int64
                assert receiver.sum_distance.item() == pytest.approx(expected_sum, rel=1e-12, abs=0.0)
                assert receiver.total.item() == expected_total

        # Witness 2: float16(2048.0) / int32(2048) + update(pred, ref) must not round away.
        m_tone = Zimtohrli()
        m_tone.persistent(True)
        m_tone.load_state_dict({
            "sum_distance": torch.tensor(2048.0, dtype=torch.float16),
            "total": torch.tensor(2048, dtype=torch.int32),
        })
        assert m_tone.sum_distance.dtype == torch.float64
        assert m_tone.total.dtype == torch.int64
        m_tone.update(pair_pred, pair_ref)
        delta = m_tone.sum_distance.item() - 2048.0
        assert delta > 0.0
        assert delta == pytest.approx(pair_dist, rel=1e-9, abs=0.0)
        assert m_tone.total.dtype == torch.int64
        assert m_tone.total.item() == 2049

    def test_planted_mistake_negative_control_downgrades_collapses_and_corrupts_merge(self):
        # Negative control: pre-fix _load_from_state_dict silently downgrades sum_distance/total,
        # rounds away a valid update on float16(2048.0), accepts NaN/float32(-1.5), and lets
        # unguarded merge_state corrupt receiver.total to torch.float32.
        broken_1 = _UncheckedStateDictMetric()
        broken_1.persistent(True)
        broken_1.load_state_dict({
            "sum_distance": torch.tensor(65500.0, dtype=torch.float16),
            "total": torch.tensor(655, dtype=torch.int32),
        })
        assert broken_1.sum_distance.dtype == torch.float16
        assert broken_1.total.dtype == torch.int32

        tone_pred, tone_ref = _quiet_tone_pair()
        broken_2 = _UncheckedStateDictMetric()
        broken_2.persistent(True)
        broken_2.load_state_dict({
            "sum_distance": torch.tensor(2048.0, dtype=torch.float16),
            "total": torch.tensor(1000, dtype=torch.int32),
        })
        broken_2.update(tone_pred, tone_ref)
        assert broken_2.sum_distance.dtype == torch.float16
        assert broken_2.sum_distance.item() - 2048.0 == 0.0
        assert broken_2.total.dtype == torch.int32
        assert broken_2.total.item() == 1001

        broken_3 = _UncheckedStateDictMetric()
        broken_3.persistent(True)
        broken_3.load_state_dict({
            "sum_distance": torch.tensor(float("nan"), dtype=torch.float16),
            "total": torch.tensor(-1.5, dtype=torch.float32),
        })
        assert broken_3.sum_distance.dtype == torch.float16
        assert torch.isnan(broken_3.sum_distance).item()
        assert broken_3.total.dtype == torch.float32
        assert broken_3.total.item() == -1.5

        # Fixed Zimtohrli.merge_state rejects the corrupted metric with TypeError.
        with pytest.raises(TypeError, match="torch.float64|torch.int64"):
            Zimtohrli().merge_state(broken_3)

        # Pre-fix merge_state (Metric.merge_state with unguarded _reduce_states) silently corrupts total to float32(-1.5).
        unguarded_receiver = _UncheckedStateDictMetric()
        Metric.merge_state(unguarded_receiver, broken_3)
        assert unguarded_receiver.total.dtype == torch.float32
        assert unguarded_receiver.total.item() == -1.5

    def test_lossless_promotion_strict_ad_inference_and_meta_device_handling(self):
        pair_pred, pair_ref, pair_dist = _quiet_pair_and_distance()

        int_dtypes = [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64]
        for name in ("uint16", "uint32"):
            dtype = getattr(torch, name, None)
            if dtype is not None:
                int_dtypes.append(dtype)

        m = Zimtohrli()
        m.persistent(True)
        for float_dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for int_dtype in int_dtypes:
                m.load_state_dict({
                    "sum_distance": torch.tensor(1.5, dtype=float_dtype),
                    "total": torch.tensor(3, dtype=int_dtype),
                })
                assert m.sum_distance.dtype == torch.float64
                assert m.total.dtype == torch.int64
                assert m.dtype == torch.float64
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    torch.testing.assert_close(m.compute(), torch.tensor(0.5, dtype=torch.float32))

        # strict=True rejects unexpected keys atomically; strict=False reports them.
        m_strict = Zimtohrli()
        m_strict.persistent(True)
        with pytest.raises(RuntimeError):
            m_strict.load_state_dict({
                "sum_distance": torch.tensor(0.5, dtype=torch.float16),
                "total": torch.tensor(1, dtype=torch.int32),
                "extra_key": torch.tensor(0),
            }, strict=True)
        assert m_strict.sum_distance.item() == 0.0
        assert m_strict.total.item() == 0
        res = m_strict.load_state_dict({
            "sum_distance": torch.tensor(0.5, dtype=torch.float16),
            "total": torch.tensor(1, dtype=torch.int32),
            "extra_key": torch.tensor(0),
        }, strict=False)
        assert res.unexpected_keys == ["extra_key"]
        assert m_strict.sum_distance.dtype == torch.float64
        assert m_strict.total.dtype == torch.int64

        # Reverse-mode grad and forward-mode AD tangents are stripped on load.
        m_ad = Zimtohrli()
        m_ad.persistent(True)
        with torch.autograd.forward_ad.dual_level():
            primal = torch.tensor(0.25, dtype=torch.float32, requires_grad=True)
            dual = torch.autograd.forward_ad.make_dual(primal, torch.tensor(1.0, dtype=torch.float32))
            m_ad.load_state_dict({
                "sum_distance": dual,
                "total": torch.tensor(2, dtype=torch.int32),
            })
            assert torch.autograd.forward_ad.unpack_dual(m_ad.sum_distance).tangent is None
        assert not m_ad.sum_distance.requires_grad
        assert m_ad.sum_distance.dtype == torch.float64
        assert m_ad.total.dtype == torch.int64

        # Loading inference tensors (both narrow and already-canonical dtypes) inside
        # inference_mode produces normal writable non-inference state.
        for sum_dtype, total_dtype in ((torch.float16, torch.int32), (torch.float64, torch.int64)):
            m_inf = Zimtohrli()
            m_inf.persistent(True)
            with torch.inference_mode():
                inf_sum = torch.tensor(0.5, dtype=sum_dtype)
                inf_total = torch.tensor(1, dtype=total_dtype)
                m_inf.load_state_dict({"sum_distance": inf_sum, "total": inf_total})
            assert not torch.is_inference(m_inf.sum_distance)
            assert not torch.is_inference(m_inf.total)
            assert not m_inf.sum_distance.requires_grad
            assert m_inf.sum_distance.data_ptr() != inf_sum.data_ptr()
            assert m_inf.total.data_ptr() != inf_total.data_ptr()
            m_inf.update(pair_pred, pair_ref)
            assert m_inf.total.item() == 2
            assert m_inf.sum_distance.item() == pytest.approx(0.5 + pair_dist, rel=1e-12, abs=0.0)

        # Meta-device preservation: assign=False rejects cross-meta loads atomically.
        cpu_m = Zimtohrli()
        cpu_m.load_state_dict({
            "sum_distance": torch.tensor(0.5, dtype=torch.float64),
            "total": torch.tensor(1, dtype=torch.int64),
        })
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cpu_cached = cpu_m.compute()
        before_cpu = (cpu_m.sum_distance.clone(), cpu_m.total.clone(), cpu_cached)
        with pytest.raises(RuntimeError, match="meta"):
            cpu_m.load_state_dict({
                "sum_distance": torch.empty((), dtype=torch.float16, device="meta"),
                "total": torch.empty((), dtype=torch.int32, device="meta"),
            }, assign=False)
        assert torch.equal(cpu_m.sum_distance, before_cpu[0])
        assert torch.equal(cpu_m.total, before_cpu[1])
        assert cpu_m._computed is before_cpu[2]

        meta_m = Zimtohrli().to("meta")
        with pytest.raises(RuntimeError, match="meta"):
            meta_m.load_state_dict({
                "sum_distance": torch.tensor(0.5, dtype=torch.float16),
                "total": torch.tensor(1, dtype=torch.int32),
            }, assign=False)
        assert meta_m.sum_distance.device == torch.device("meta")
        assert meta_m.total.device == torch.device("meta")

        # Partial assign=True across devices is rejected atomically (no split devices).
        with pytest.raises(RuntimeError, match="meta.*cpu|cpu.*meta"):
            meta_m.load_state_dict({"sum_distance": torch.tensor(0.5, dtype=torch.float16)}, assign=True)
        assert meta_m.sum_distance.device == torch.device("meta")
        assert meta_m.total.device == torch.device("meta")

        # Full assign=True materializes meta -> cpu cleanly and updates _device/_defaults for reset().
        src_half = torch.tensor(65500.0, dtype=torch.float16)
        meta_m.load_state_dict({
            "sum_distance": src_half,
            "total": torch.tensor(65500, dtype=torch.int32),
        }, assign=True)
        assert meta_m.device == torch.device("cpu")
        assert meta_m.sum_distance.device == torch.device("cpu")
        assert meta_m.total.device == torch.device("cpu")
        assert meta_m.sum_distance.dtype == torch.float64
        assert meta_m.total.dtype == torch.int64
        assert meta_m.dtype == torch.float64
        meta_m.update(pair_pred, pair_ref)
        assert meta_m.sum_distance.item() == pytest.approx(src_half.double().item() + pair_dist, rel=1e-12, abs=0.0)
        meta_m.reset()
        assert meta_m.sum_distance.device == torch.device("cpu")
        assert meta_m.total.device == torch.device("cpu")
        assert meta_m.sum_distance.dtype == torch.float64
        assert meta_m.total.dtype == torch.int64
        assert meta_m.total.item() == 0

    def test_invalid_state_dict_and_merge_entries_rejected_atomically(self):
        metric = Zimtohrli()
        metric.persistent(True)
        metric.load_state_dict({
            "sum_distance": torch.tensor(0.5, dtype=torch.float64),
            "total": torch.tensor(1, dtype=torch.int64),
        })
        before_sum = metric.sum_distance.clone()
        before_total = metric.total.clone()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            before_computed = metric.compute()

        bad_cases = (
            # Exact #303 witness 3: NaN float16 sum_distance + negative float32 total.
            ("issue_303_nan_and_neg_float_total", ValueError, {
                "sum_distance": torch.tensor(float("nan"), dtype=torch.float16),
                "total": torch.tensor(-1.5, dtype=torch.float32),
            }),
            ("float32_into_total", TypeError, {
                "sum_distance": torch.tensor(0.5, dtype=torch.float64),
                "total": torch.tensor(-1.5, dtype=torch.float32),
            }),
            ("bool_into_total", TypeError, {
                "sum_distance": torch.tensor(0.5, dtype=torch.float64),
                "total": torch.tensor(True, dtype=torch.bool),
            }),
            ("bool_into_sum_distance", TypeError, {
                "sum_distance": torch.tensor(True, dtype=torch.bool),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("complex64_into_sum_distance", TypeError, {
                "sum_distance": torch.tensor(0.5 + 0.0j, dtype=torch.complex64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("complex64_into_total", TypeError, {
                "sum_distance": torch.tensor(0.5, dtype=torch.float64),
                "total": torch.tensor(1 + 0j, dtype=torch.complex64),
            }),
            ("int64_into_sum_distance", TypeError, {
                "sum_distance": torch.tensor(1, dtype=torch.int64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("uint64_into_total", TypeError, {
                "sum_distance": torch.tensor(0.5, dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.uint64),
            }),
            ("non_tensor_sum_distance", TypeError, {
                "sum_distance": 0.5,
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("non_tensor_total", TypeError, {
                "sum_distance": torch.tensor(0.5, dtype=torch.float64),
                "total": 1,
            }),
            ("sparse_sum_distance", TypeError, {
                "sum_distance": torch.zeros((), dtype=torch.float64).to_sparse(),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("nested_sum_distance", TypeError, {
                "sum_distance": torch.nested.nested_tensor(
                    [torch.tensor([0.5], dtype=torch.float64)], layout=torch.jagged
                ),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("non_scalar_sum_distance", ValueError, {
                "sum_distance": torch.tensor([0.5], dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("non_scalar_total", ValueError, {
                "sum_distance": torch.tensor(0.5, dtype=torch.float64),
                "total": torch.tensor([1], dtype=torch.int64),
            }),
            ("nan_sum_distance", ValueError, {
                "sum_distance": torch.tensor(float("nan"), dtype=torch.float32),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("pos_inf_sum_distance", ValueError, {
                "sum_distance": torch.tensor(float("inf"), dtype=torch.float16),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("neg_inf_sum_distance", ValueError, {
                "sum_distance": torch.tensor(float("-inf"), dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("negative_sum_distance", ValueError, {
                "sum_distance": torch.tensor(-0.25, dtype=torch.float32),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("negative_total", ValueError, {
                "sum_distance": torch.tensor(0.5, dtype=torch.float64),
                "total": torch.tensor(-1, dtype=torch.int32),
            }),
        )

        for _label, exc_type, bad_state in bad_cases:
            for assign in (False, True):
                with pytest.raises(exc_type):
                    metric.load_state_dict(bad_state, assign=assign)
                assert metric.sum_distance.dtype == torch.float64
                assert metric.total.dtype == torch.int64
                assert torch.equal(metric.sum_distance, before_sum)
                assert torch.equal(metric.total, before_total)
                assert metric._computed is before_computed

        # Functorch-wrapped tensor rejected atomically.
        def _load_wrapped(x: torch.Tensor) -> torch.Tensor:
            metric.load_state_dict({
                "sum_distance": x,
                "total": torch.tensor(1, dtype=torch.int64),
            })
            return x

        with pytest.raises(RuntimeError, match="functorch"):
            torch.func.vmap(_load_wrapped)(torch.tensor([0.5, 1.0], dtype=torch.float64))
        assert torch.equal(metric.sum_distance, before_sum)
        assert torch.equal(metric.total, before_total)
        assert metric._computed is before_computed

        # merge_state also rejects bad dtypes atomically without mutating receiver.
        bad_merge_dicts = (
            {"sum_distance": torch.tensor(0.5, dtype=torch.float64), "total": torch.tensor(-1.5, dtype=torch.float32)},
            {"sum_distance": torch.tensor(0.5, dtype=torch.float64), "total": torch.tensor(1, dtype=torch.int32)},
            {"sum_distance": torch.tensor(0.5, dtype=torch.float16), "total": torch.tensor(1, dtype=torch.int64)},
            {"sum_distance": torch.tensor(0.5 + 0j, dtype=torch.complex64), "total": torch.tensor(1, dtype=torch.int64)},
        )
        for bad_merge in bad_merge_dicts:
            with pytest.raises(TypeError, match="torch.float64|torch.int64"):
                metric.merge_state(bad_merge)
            assert metric.sum_distance.dtype == torch.float64
            assert metric.total.dtype == torch.int64
            assert torch.equal(metric.sum_distance, before_sum)
            assert torch.equal(metric.total, before_total)
            assert metric._computed is before_computed


class _UncachedDistributedBypassMetric(Zimtohrli):
    """Planted-mistake control: pre-fix _wrap_compute returns stale local _computed in distributed mode."""

    def _wrap_compute(self, compute):
        return Metric._wrap_compute(self, compute)


class TestMetricStateContractHardening:
    def test_merge_state_enforces_full_state_contract_atomically(self):
        receiver = Zimtohrli()
        receiver.persistent(True)
        receiver.load_state_dict({
            "sum_distance": torch.tensor(0.75, dtype=torch.float64),
            "total": torch.tensor(3, dtype=torch.int64),
        })
        before_sum = receiver.sum_distance.clone()
        before_total = receiver.total.clone()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            before_computed = receiver.compute()

        bad_merge_cases = (
            ("nan_sum", ValueError, {
                "sum_distance": torch.tensor(float("nan"), dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("pos_inf_sum", ValueError, {
                "sum_distance": torch.tensor(float("inf"), dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("neg_inf_sum", ValueError, {
                "sum_distance": torch.tensor(float("-inf"), dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("neg_sum", ValueError, {
                "sum_distance": torch.tensor(-0.25, dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("neg_total", ValueError, {
                "sum_distance": torch.tensor(0.25, dtype=torch.float64),
                "total": torch.tensor(-1, dtype=torch.int64),
            }),
            ("positive_sum_zero_total", ValueError, {
                "sum_distance": torch.tensor(1.0, dtype=torch.float64),
                "total": torch.tensor(0, dtype=torch.int64),
            }),
            ("non_scalar_sum", ValueError, {
                "sum_distance": torch.tensor([0.25], dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("non_scalar_total", ValueError, {
                "sum_distance": torch.tensor(0.25, dtype=torch.float64),
                "total": torch.tensor([1], dtype=torch.int64),
            }),
            ("python_float_sum", TypeError, {
                "sum_distance": 0.25,
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("python_int_total", TypeError, {
                "sum_distance": torch.tensor(0.25, dtype=torch.float64),
                "total": 1,
            }),
            ("sparse_sum", TypeError, {
                "sum_distance": torch.zeros((), dtype=torch.float64).to_sparse(),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("nested_sum", TypeError, {
                "sum_distance": torch.nested.nested_tensor(
                    [torch.tensor([0.25], dtype=torch.float64)], layout=torch.jagged
                ),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("grad_tracking_sum", RuntimeError, {
                "sum_distance": torch.tensor(0.25, dtype=torch.float64, requires_grad=True),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("missing_total", ValueError, {
                "sum_distance": torch.tensor(0.25, dtype=torch.float64),
            }),
            ("missing_sum", ValueError, {
                "total": torch.tensor(1, dtype=torch.int64),
            }),
        )

        for label, exc_type, bad_state in bad_merge_cases:
            with pytest.raises(exc_type):
                receiver.merge_state(bad_state)
            assert torch.equal(receiver.sum_distance, before_sum), label
            assert torch.equal(receiver.total, before_total), label
            assert receiver._computed is before_computed, label

        # Forward-AD dual tensor rejected atomically by merge_state.
        with torch.autograd.forward_ad.dual_level():
            dual_sum = torch.autograd.forward_ad.make_dual(
                torch.tensor(0.25, dtype=torch.float64),
                torch.tensor(1.0, dtype=torch.float64),
            )
            with pytest.raises(RuntimeError, match="dual"):
                receiver.merge_state({
                    "sum_distance": dual_sum,
                    "total": torch.tensor(1, dtype=torch.int64),
                })
        assert torch.equal(receiver.sum_distance, before_sum)
        assert torch.equal(receiver.total, before_total)
        assert receiver._computed is before_computed

        # Functorch-wrapped tensor rejected atomically by merge_state.
        def _merge_wrapped(x: torch.Tensor) -> torch.Tensor:
            receiver.merge_state({
                "sum_distance": x,
                "total": torch.tensor(1, dtype=torch.int64),
            })
            return x

        with pytest.raises(RuntimeError, match="functorch"):
            torch.func.vmap(_merge_wrapped)(torch.tensor([0.25, 0.5], dtype=torch.float64))
        assert torch.equal(receiver.sum_distance, before_sum)
        assert torch.equal(receiver.total, before_total)
        assert receiver._computed is before_computed

        # Empty valid state (sum_distance == 0, total == 0) still merges cleanly.
        receiver.merge_state({
            "sum_distance": torch.tensor(0.0, dtype=torch.float64),
            "total": torch.tensor(0, dtype=torch.int64),
        })
        assert torch.equal(receiver.sum_distance, before_sum)
        assert torch.equal(receiver.total, before_total)

        # Planted-mistake negative control: unguarded Metric.merge_state + Metric._reduce_states
        # broadcasts 1-D shapes, accepts Python scalars, and merges (sum > 0, total == 0) into +inf.
        unguarded_shape = _UncheckedStateDictMetric()
        Metric.merge_state(unguarded_shape, {
            "sum_distance": torch.tensor([0.5], dtype=torch.float64),
            "total": torch.tensor(1, dtype=torch.int64),
        })
        assert unguarded_shape.sum_distance.shape == (1,)

        unguarded_scalar = _UncheckedStateDictMetric()
        Metric.merge_state(unguarded_scalar, {"sum_distance": 0.5, "total": 1})
        assert unguarded_scalar.sum_distance.item() == 0.5 and unguarded_scalar.total.item() == 1

        unguarded_inf = _UncheckedStateDictMetric()
        Metric.merge_state(unguarded_inf, {
            "sum_distance": torch.tensor(1.0, dtype=torch.float64),
            "total": torch.tensor(0, dtype=torch.int64),
        })
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            assert torch.isinf(unguarded_inf.compute()).item()

    def test_zero_total_positive_sum_rejected_on_load_atomically(self):
        metric = Zimtohrli()
        metric.persistent(True)
        metric.load_state_dict({
            "sum_distance": torch.tensor(0.5, dtype=torch.float64),
            "total": torch.tensor(2, dtype=torch.int64),
        })
        before_sum = metric.sum_distance.clone()
        before_total = metric.total.clone()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            before_computed = metric.compute()

        for strict in (True, False):
            for assign in (False, True):
                for sum_dtype in (torch.float32, torch.float64):
                    with pytest.raises(ValueError, match="total.*0|0"):
                        metric.load_state_dict({
                            "sum_distance": torch.tensor(1.0, dtype=sum_dtype),
                            "total": torch.tensor(0, dtype=torch.int64),
                        }, strict=strict, assign=assign)
                    assert torch.equal(metric.sum_distance, before_sum)
                    assert torch.equal(metric.total, before_total)
                    assert metric._computed is before_computed

        # Partial strict=False load that would leave (sum > 0, total == 0) fails atomically.
        with pytest.raises(ValueError, match="total.*0|0"):
            metric.load_state_dict({"total": torch.tensor(0, dtype=torch.int64)}, strict=False)
        assert torch.equal(metric.sum_distance, before_sum)
        assert torch.equal(metric.total, before_total)
        assert metric._computed is before_computed

        empty_metric = Zimtohrli()
        empty_metric.persistent(True)
        with pytest.raises(ValueError, match="total.*0|0"):
            empty_metric.load_state_dict(
                {"sum_distance": torch.tensor(0.5, dtype=torch.float64)}, strict=False
            )
        assert empty_metric.sum_distance.item() == 0.0 and empty_metric.total.item() == 0

        # Valid empty state (0.0, 0) loads cleanly and compute() returns documented NaN.
        metric.load_state_dict({
            "sum_distance": torch.tensor(0.0, dtype=torch.float64),
            "total": torch.tensor(0, dtype=torch.int64),
        })
        assert metric.sum_distance.item() == 0.0 and metric.total.item() == 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            assert torch.isnan(metric.compute()).item()

        # Planted-mistake negative control: pre-fix loader accepts (sum > 0, total == 0) -> +inf.
        broken = _UncheckedStateDictMetric()
        broken.persistent(True)
        broken.load_state_dict({
            "sum_distance": torch.tensor(1.0, dtype=torch.float64),
            "total": torch.tensor(0, dtype=torch.int64),
        })
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            assert torch.isinf(broken.compute()).item()

    def test_checked_int64_and_float64_overflow_rejected_atomically(self, monkeypatch):
        pair_pred, pair_ref, _ = _quiet_pair_and_distance()
        int64_max = (1 << 63) - 1

        # 1. total == 2**63 - 1 rejects update(), forward(), and merge_state() atomically.
        for dist_sync_on_step in (False, True):
            metric = Zimtohrli(
                dist_sync_on_step=dist_sync_on_step,
                distributed_available_fn=(lambda: True) if dist_sync_on_step else None,
                dist_sync_fn=(lambda value, group=None: [value]) if dist_sync_on_step else None,
            )
            metric.persistent(True)
            metric.load_state_dict({
                "sum_distance": torch.tensor(1.0, dtype=torch.float64),
                "total": torch.tensor(int64_max, dtype=torch.int64),
            })
            before_sum = metric.sum_distance.clone()
            before_total = metric.total.clone()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                # A synchronized compute() keeps no mean, so we save it ourselves.
                before_computed = metric._computed = metric.compute()

            with pytest.raises(OverflowError, match="int64"):
                metric.update(pair_pred, pair_ref)
            assert torch.equal(metric.sum_distance, before_sum)
            assert torch.equal(metric.total, before_total)
            assert metric.update_count == 0
            assert metric._computed is before_computed

            with pytest.raises(OverflowError, match="int64"):
                metric(pair_pred, pair_ref)
            assert torch.equal(metric.sum_distance, before_sum)
            assert torch.equal(metric.total, before_total)
            assert metric.update_count == 0
            assert metric._computed is before_computed

            if not dist_sync_on_step:
                with pytest.raises(OverflowError, match="int64"):
                    metric.merge_state({
                        "sum_distance": torch.tensor(0.25, dtype=torch.float64),
                        "total": torch.tensor(1, dtype=torch.int64),
                    })
                assert torch.equal(metric.sum_distance, before_sum)
                assert torch.equal(metric.total, before_total)
                assert metric._computed is before_computed

        # 2. 63x self-merge doubles cleanly 62 times to 2**62, then rejects the 63rd atomically.
        doubler = Zimtohrli()
        doubler.persistent(True)
        doubler.load_state_dict({
            "sum_distance": torch.tensor(0.25, dtype=torch.float64),
            "total": torch.tensor(1, dtype=torch.int64),
        })
        for _ in range(62):
            doubler.merge_state(doubler.clone())
        assert doubler.total.item() == 1 << 62
        before_doubled_sum = doubler.sum_distance.clone()
        before_doubled_total = doubler.total.clone()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            before_doubled_computed = doubler.compute()

        with pytest.raises(OverflowError, match="int64"):
            doubler.merge_state(doubler.clone())
        assert torch.equal(doubler.sum_distance, before_doubled_sum)
        assert torch.equal(doubler.total, before_doubled_total)
        assert doubler._computed is before_doubled_computed

        # The bound of 1 per example keeps checkpoints and merges far from float64 overflow.
        # We lift it to keep testing the overflow guard behind it.
        monkeypatch.setattr("torchzimtohrli.metric._MAX_SUM_PER_EXAMPLE", math.inf)

        # 3. float64 sum_distance overflow rejected atomically in merge_state(), update(), and forward().
        fmax_metric = Zimtohrli()
        fmax_metric.persistent(True)
        fmax_metric.load_state_dict({
            "sum_distance": torch.tensor(sys.float_info.max, dtype=torch.float64),
            "total": torch.tensor(1, dtype=torch.int64),
        })
        before_fmax_sum = fmax_metric.sum_distance.clone()
        before_fmax_total = fmax_metric.total.clone()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            before_fmax_computed = fmax_metric.compute()

        with pytest.raises(OverflowError, match="float64"):
            fmax_metric.merge_state({
                "sum_distance": torch.tensor(1.0e308, dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            })
        assert torch.equal(fmax_metric.sum_distance, before_fmax_sum)
        assert torch.equal(fmax_metric.total, before_fmax_total)
        assert fmax_metric._computed is before_fmax_computed

        monkeypatch.setattr(
            "torchzimtohrli.metric.zimtohrli",
            lambda preds, target, *args, **kwargs: torch.tensor([1.0e308], dtype=torch.float64),
        )
        with pytest.raises(OverflowError, match="float64"):
            fmax_metric.update(pair_pred, pair_ref)
        assert torch.equal(fmax_metric.sum_distance, before_fmax_sum)
        assert torch.equal(fmax_metric.total, before_fmax_total)
        assert fmax_metric._computed is before_fmax_computed

        with pytest.raises(OverflowError, match="float64"):
            fmax_metric(pair_pred, pair_ref)
        assert torch.equal(fmax_metric.sum_distance, before_fmax_sum)
        assert torch.equal(fmax_metric.total, before_fmax_total)
        assert fmax_metric._computed is before_fmax_computed

        # 4. Planted-mistake negative control: unguarded Metric._reduce_states wraps int64 negative
        # and overflows float64 to +inf.
        unguarded_int = Zimtohrli()
        unguarded_int.load_state_dict({
            "sum_distance": torch.tensor(1.0, dtype=torch.float64),
            "total": torch.tensor(int64_max, dtype=torch.int64),
        })
        Metric._reduce_states(unguarded_int, {
            "sum_distance": torch.tensor(0.25, dtype=torch.float64),
            "total": torch.tensor(1, dtype=torch.int64),
        })
        assert unguarded_int.total.item() == -(1 << 63)

        unguarded_float = Zimtohrli()
        unguarded_float.load_state_dict({
            "sum_distance": torch.tensor(1.0e308, dtype=torch.float64),
            "total": torch.tensor(1, dtype=torch.int64),
        })
        Metric._reduce_states(unguarded_float, {
            "sum_distance": torch.tensor(1.0e308, dtype=torch.float64),
            "total": torch.tensor(1, dtype=torch.int64),
        })
        assert torch.isinf(unguarded_float.sum_distance).item()

    def test_strict_load_state_dict_rejection_is_atomic_and_parent_boundary(self):
        metric = Zimtohrli()
        metric.persistent(True)
        metric.load_state_dict({
            "sum_distance": torch.tensor(1.5, dtype=torch.float64),
            "total": torch.tensor(3, dtype=torch.int64),
        })
        before_sum = metric.sum_distance.clone()
        before_total = metric.total.clone()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            before_computed = metric.compute()

        # Direct strict=True load with valid replacement totals + unexpected key is atomic.
        for assign in (False, True):
            with pytest.raises(RuntimeError, match="Unexpected key"):
                metric.load_state_dict({
                    "sum_distance": torch.tensor(0.25, dtype=torch.float16),
                    "total": torch.tensor(2, dtype=torch.int32),
                    "extra_key": torch.tensor(0),
                }, strict=True, assign=assign)
            assert torch.equal(metric.sum_distance, before_sum)
            assert torch.equal(metric.total, before_total)
            assert metric._computed is before_computed
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                assert metric.compute() is before_computed

        # Direct strict=True load missing a persistent key is atomic.
        with pytest.raises(RuntimeError, match="Missing key"):
            metric.load_state_dict({
                "sum_distance": torch.tensor(0.25, dtype=torch.float64),
            }, strict=True)
        assert torch.equal(metric.sum_distance, before_sum)
        assert torch.equal(metric.total, before_total)
        assert metric._computed is before_computed

        with pytest.raises(RuntimeError, match="Missing key"):
            metric.load_state_dict({}, strict=True)
        assert torch.equal(metric.sum_distance, before_sum)
        assert torch.equal(metric.total, before_total)
        assert metric._computed is before_computed

        # Planted-mistake negative control: bypassing Zimtohrli.load_state_dict via
        # torch.nn.Module.load_state_dict directly mutates metric before raising RuntimeError.
        leaky = Zimtohrli()
        leaky.persistent(True)
        leaky.load_state_dict({
            "sum_distance": torch.tensor(1.5, dtype=torch.float64),
            "total": torch.tensor(3, dtype=torch.int64),
        })
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            leaky_cached = leaky.compute()
        assert leaky_cached.item() == 0.5
        with pytest.raises(RuntimeError, match="Unexpected key"):
            torch.nn.Module.load_state_dict(
                leaky,
                {
                    "sum_distance": torch.tensor(0.25, dtype=torch.float16),
                    "total": torch.tensor(2, dtype=torch.int32),
                    "extra_key": torch.tensor(0),
                },
                strict=True,
            )
        assert leaky.sum_distance.item() == 0.25
        assert leaky.total.item() == 2
        assert leaky._computed is None

        # Parent-module boundary: invalid metric entries still fail atomically before mutating
        # the child metric, whereas PyTorch does not roll back a validly loaded child metric
        # when the outer Module.load_state_dict(..., strict=True) fails on a sibling key.
        child = Zimtohrli()
        child.persistent(True)
        child.load_state_dict({
            "sum_distance": torch.tensor(1.5, dtype=torch.float64),
            "total": torch.tensor(3, dtype=torch.int64),
        })
        parent = torch.nn.ModuleDict({"metric": child, "other": torch.nn.Linear(1, 1)})
        parent_state = parent.state_dict()
        bad_child_state = dict(parent_state)
        bad_child_state["metric.sum_distance"] = torch.tensor(float("nan"), dtype=torch.float64)
        with pytest.raises(ValueError):
            parent.load_state_dict(bad_child_state, strict=True)
        assert child.sum_distance.item() == 1.5 and child.total.item() == 3

        sibling_unexpected = dict(parent_state)
        sibling_unexpected["metric.sum_distance"] = torch.tensor(0.25, dtype=torch.float64)
        sibling_unexpected["metric.total"] = torch.tensor(2, dtype=torch.int64)
        sibling_unexpected["other.unexpected"] = torch.tensor(0.0)
        with pytest.raises(RuntimeError, match="Unexpected key"):
            parent.load_state_dict(sibling_unexpected, strict=True)
        assert child.sum_distance.item() == 0.25 and child.total.item() == 2

    def test_distributed_compute_bypasses_local_cache_while_single_process_caches(self):
        preds, target = pairs()

        # Single-process compute() preserves exact object caching.
        single = Zimtohrli()
        single.update(preds[:1], target[:1])
        cached = single.compute()
        assert single.compute() is cached

        # Distributed sync active: compute() bypasses local _computed so a rank that skipped
        # update() still enters the collective and observes remote updates.
        remote_sum = torch.tensor(0.0, dtype=torch.float64)
        remote_total = torch.tensor(0, dtype=torch.int64)
        sync_rounds = 0

        def gather(value: torch.Tensor, group=None):
            nonlocal sync_rounds
            if value.is_floating_point():
                sync_rounds += 1
                return [value, remote_sum]
            return [value, remote_total]

        distributed = Zimtohrli(distributed_available_fn=lambda: True, dist_sync_fn=gather)
        distributed.update(preds[:1], target[:1])
        s0 = zimtohrli(preds[:1], target[:1]).double().item()
        s1 = zimtohrli(preds[1:2], target[1:2]).double().item()
        assert abs(s0 - s1) > 1e-4

        v1 = distributed.compute()
        assert sync_rounds == 1
        torch.testing.assert_close(v1, torch.tensor(s0, dtype=torch.float32))

        # Remote rank updates while this rank does NOT call update().
        remote_sum = torch.tensor(s1, dtype=torch.float64)
        remote_total = torch.tensor(1, dtype=torch.int64)
        v2 = distributed.compute()
        assert sync_rounds == 2
        torch.testing.assert_close(v2, torch.tensor((s0 + s1) / 2.0, dtype=torch.float32))

        # Opting out via sync_on_compute=False preserves local caching without invoking gather.
        no_sync_calls = 0

        def unused_gather(value: torch.Tensor, group=None):
            nonlocal no_sync_calls
            no_sync_calls += 1
            return [value]

        local_only = Zimtohrli(
            sync_on_compute=False,
            distributed_available_fn=lambda: True,
            dist_sync_fn=unused_gather,
        )
        local_only.update(preds[:1], target[:1])
        local_cached = local_only.compute()
        assert local_only.compute() is local_cached
        assert no_sync_calls == 0

        # Planted-mistake negative control: pre-fix _wrap_compute returns stale cached value
        # and skips the collective entirely (which deadlocks peers in real distributed runs).
        stale_rounds = 0

        def stale_gather(value: torch.Tensor, group=None):
            nonlocal stale_rounds
            if value.is_floating_point():
                stale_rounds += 1
                return [value, remote_sum]
            return [value, remote_total]

        remote_sum = torch.tensor(0.0, dtype=torch.float64)
        remote_total = torch.tensor(0, dtype=torch.int64)
        broken = _UncachedDistributedBypassMetric(
            distributed_available_fn=lambda: True, dist_sync_fn=stale_gather
        )
        broken.update(preds[:1], target[:1])
        first_broken = broken.compute()
        assert stale_rounds == 1
        remote_sum = torch.tensor(s1, dtype=torch.float64)
        remote_total = torch.tensor(1, dtype=torch.int64)
        second_broken = broken.compute()
        assert stale_rounds == 1
        assert second_broken is first_broken


def test_nested_state_is_named_in_the_error():
    metric = Zimtohrli()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        nested = torch.nested.nested_tensor([torch.ones(2, dtype=torch.float64)])
    state = {"sum_distance": nested, "total": torch.tensor(1)}
    with pytest.raises(TypeError, match="got a nested tensor"):
        metric.load_state_dict(state)
    with pytest.raises(TypeError, match="got a nested tensor"):
        metric.merge_state(state)


def test_state_above_1_per_example_is_refused():
    # No distance exceeds 1, so no sequence of updates and merges reaches these sums.
    metric = Zimtohrli()
    metric.persistent(True)
    metric.update(*pairs())
    before = metric.sum_distance.item(), metric.compute()
    for dtype, value, total in ((torch.float64, 500.0, 1), (torch.float64, 2.008, 2), (torch.float32, 1.01, 1),
                                (torch.float64, 1.0e308, 2)):
        state = {"sum_distance": torch.tensor(value, dtype=dtype), "total": torch.tensor(total)}
        for load in (metric.load_state_dict, lambda s: torch.nn.ModuleList([metric]).load_state_dict(
                {f"0.{key}": tensor for key, tensor in s.items()})):
            with pytest.raises(ValueError, match="at most 1 per example"):
                load(state)
        with pytest.raises(ValueError, match="at most 1 per example"):
            metric.merge_state({**state, "sum_distance": state["sum_distance"].double()})
        assert (metric.sum_distance.item(), metric.total.item()) == (before[0], 3)
        assert metric._computed is before[1]


def _survives_a_checkpoint_and_a_merge(metric):
    metric.persistent(True)
    restored, merged = Zimtohrli(), Zimtohrli()
    restored.load_state_dict(metric.state_dict())
    merged.merge_state(metric)
    for other in (restored, merged):
        assert (other.sum_distance.item(), other.total.item()) == (metric.sum_distance.item(), metric.total.item())


@pytest.mark.parametrize(("dtype", "total"), [(torch.float16, 65500), (torch.bfloat16, 259), (torch.float32, 2**25 + 3)])
def test_the_largest_sum_survives_a_save_in_a_narrow_dtype(dtype, total):
    # Each of these dtypes rounds this total up, so the saved sum is above 1 per example.
    saved = torch.tensor(float(total), dtype=torch.float64).to(dtype)
    assert saved.item() > total
    metric = Zimtohrli()
    metric.load_state_dict({"sum_distance": saved, "total": torch.tensor(total)})
    _survives_a_checkpoint_and_a_merge(metric)


def test_the_largest_sum_of_a_very_long_run_is_accepted(monkeypatch):
    monkeypatch.setattr("torchzimtohrli.metric.zimtohrli", lambda preds, *args, **kwargs: torch.ones(len(preds)))
    batch = torch.zeros(3, 1)
    metric = Zimtohrli()
    metric.update(batch, batch)
    for _ in range(53):
        metric.merge_state(metric)
    _survives_a_checkpoint_and_a_merge(metric)
    # Past 2**53 examples float64 cannot count threes, so rounding lifts the sum above the count.
    for _ in range(200):
        metric.update(batch, batch)
    assert metric.sum_distance.item() > metric.total.item()
    _survives_a_checkpoint_and_a_merge(metric)
    # Ranks add their sums, which rounds once more for each rank.
    metric.sync(dist_sync_fn=lambda value, group=None: [value] * 3, distributed_available=lambda: True)
    _survives_a_checkpoint_and_a_merge(metric)


def test_parent_load_is_atomic_per_metric_only():
    holder = torch.nn.ModuleDict({"good": Zimtohrli(), "bad": Zimtohrli()})
    state = {
        "good.sum_distance": torch.tensor(1.0, dtype=torch.float64),
        "good.total": torch.tensor(2),
        "bad.sum_distance": torch.tensor(float("nan"), dtype=torch.float64),
        "bad.total": torch.tensor(1),
    }
    with pytest.raises(ValueError, match="'sum_distance'"):
        holder.load_state_dict(state)
    assert holder["good"].total.item() == 2 and holder["good"].sum_distance.item() == 1.0
    assert holder["bad"].total.item() == 0 and holder["bad"].sum_distance.item() == 0.0


def test_two_receivers_and_inference_inputs_keep_independent_state():
    preds, target = pairs()
    with torch.inference_mode():
        inside = preds[:2] * 1.0, target[:2] * 1.0
    donor = Zimtohrli()
    donor.persistent(True)
    assert donor.sum_distance.dtype == torch.float64
    donor.update(*inside)
    first, second = Zimtohrli(), Zimtohrli()
    state = donor.state_dict()
    first.load_state_dict(state)
    second.load_state_dict(state)
    # The two update orders agree, and one receiver's update leaves the other alone.
    first.update(preds[2:], target[2:])
    assert second.total.item() == donor.total.item() == 2
    reverse = Zimtohrli()
    reverse.update(preds[2:], target[2:])
    reverse.update(preds[:2], target[:2])
    torch.testing.assert_close(first.compute(), reverse.compute())


def test_forward_differentiates_the_target_alone():
    preds, target = pairs()
    reference = target[2:].clone().requires_grad_()
    Zimtohrli()(preds[2:], reference).backward()
    direct = target[2:].clone().requires_grad_()
    zimtohrli(preds[2:], direct).mean().backward()
    assert reference.grad.count_nonzero()
    torch.testing.assert_close(reference.grad, direct.grad)


@pytest.mark.parametrize("assign", [False, True])
def test_loading_keeps_a_tensor_subclass_and_promotes_its_value(assign):
    class Tagged(torch.Tensor):
        pass

    metric = Zimtohrli()
    metric.load_state_dict({
        "sum_distance": torch.tensor(0.5, dtype=torch.float32).as_subclass(Tagged),
        "total": torch.tensor(2, dtype=torch.int32).as_subclass(Tagged),
    }, assign=assign)
    assert type(metric.sum_distance) is Tagged and type(metric.total) is Tagged
    assert metric.sum_distance.dtype == torch.float64 and metric.total.dtype == torch.int64
    assert metric.compute().item() == 0.25


@pytest.mark.parametrize("region", ["update", "forward", "synced_forward", "compute",
                                    "compute_then_divide"])
def test_selective_checkpoint_around_the_metric_keeps_the_gradient(region):
    # Selective checkpointing hands saved results to operations by their order. A
    # recomputation that runs fewer operations than the forward pass gives the
    # caller's later operations the metric's results. Each policy saves one kind of
    # operation whose result the scorer does not modify in place.
    if not hasattr(torch.utils.checkpoint, "CheckpointPolicy"):
        pytest.skip("this Torch has no selective activation checkpointing")
    from torch.utils.checkpoint import (CheckpointPolicy, checkpoint,
                                        create_selective_checkpoint_contexts)

    saved = (torch.ops.aten.div.Tensor if region.startswith("compute")
             else torch.ops.aten.clone.default)
    # TorchMetrics then scores twice in forward(), first without the derivative.
    settings = {} if region != "synced_forward" else {
        "dist_sync_on_step": True, "distributed_available_fn": lambda: True,
        "dist_sync_fn": lambda value, group=None: [value]}
    generator = torch.Generator().manual_seed(0)
    target = (torch.rand(2, 4096, generator=generator) - 0.5) * 0.5
    preds = target + (torch.rand(2, 4096, generator=generator) - 0.5) * 0.2

    def policy(context, op, *args, **kwargs):
        return CheckpointPolicy.MUST_SAVE if op == saved else CheckpointPolicy.PREFER_RECOMPUTE

    def later(x):
        energy = x.square().sum()
        return (x.clone() * x).sum() * energy.item() + energy / x.abs().sum() * energy

    def body(metric, x):
        if region == "update":
            metric.update(x, target)
            return later(x)
        if region.endswith("forward"):
            return metric(x, target) * later(x)
        if region == "compute":
            return metric.compute() * later(x)
        mean = metric.compute()
        # A float64 division, like the metric's own, fails silently without the fix.
        quotient = x.double().square().sum() / x.numel()
        return quotient.square() * mean

    results = []
    for checkpointed in (False, True):
        metric = Zimtohrli(**settings)
        metric.update(preds[:1], target[:1])
        x = preds.clone().requires_grad_()
        if checkpointed:
            out = checkpoint(
                lambda a: body(metric, a), x, use_reentrant=False,
                context_fn=partial(create_selective_checkpoint_contexts, policy))
        else:
            out = body(metric, x)
        out.backward()
        results.append({
            "output": out.detach(), "gradient": x.grad, "sum_distance": metric.sum_distance,
            "total": metric.total, "update_count": torch.tensor(metric.update_count),
            "compute": metric.compute(),
        })
    plain, got = results
    differ = [name for name in plain if not torch.equal(plain[name], got[name])]
    assert not differ, differ


def test_draft_export_of_an_update_still_returns():
    # Leaving every dispatch mode, not only selective checkpointing, breaks export.
    if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 13):
        pytest.skip("draft_export of an update is only checked from PyTorch 2.13")
    target = torch.rand(2, 4096, generator=torch.Generator().manual_seed(0)) - 0.5

    class Update(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.metric = Zimtohrli()

        def forward(self, x):
            self.metric.update(x, target)
            return x * 2

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.export.draft_export(Update(), (target * 0.5,))
