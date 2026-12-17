"""TorchMetrics Audio conventions exercised through the installed package."""

import pytest
import torch

pytest.importorskip("torchmetrics", reason="requires torchzimtohrli[metrics]")

from torchmetrics import Metric

from torchzimtohrli import Zimtohrli, distance, distance_batch
from torchzimtohrli.functional import zimtohrli


def pairs():
    target = torch.linspace(-0.75, 0.75, 96)
    preds = torch.stack([target, torch.zeros_like(target), target.roll(17)])
    return preds, target.expand_as(preds)


def test_waveform_and_all_leading_dimensions():
    preds, target = pairs()
    values = zimtohrli(preds=preds, target=target, fs=48_000)
    assert values.shape == (3,) and values[0] < values[1]
    for i in range(3):
        scalar = zimtohrli(preds[i], target[i])
        assert scalar.shape == ()
        torch.testing.assert_close(scalar, distance(reference=target[i], estimate=preds[i]))
        torch.testing.assert_close(values[i], scalar)
    p = torch.stack([preds, preds.flip(0)]).transpose(0, 1)
    t = target[:, None, :].expand_as(p)
    channels = zimtohrli(p, t)
    assert channels.shape == (3, 2)
    torch.testing.assert_close(channels, distance_batch(t, p, reduction="none"))
    torch.testing.assert_close(zimtohrli(p[None], t[None])[0], channels)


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
    torch.testing.assert_close(metric.compute(), (previous_sum / 4).float(), rtol=0, atol=1e-6)


def test_rejected_gradient_budget_preserves_state_even_inside_no_grad():
    preds, target = pairs()
    metric = Zimtohrli()
    metric.update(preds, target)
    long = torch.zeros(16_385, requires_grad=True)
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
        with pytest.raises(ValueError, match=message):
            distance(target[0], preds[0])
        with pytest.raises(ValueError, match=message):
            distance_batch(target, preds)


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
    # For compute failure we need a cache miss to reach the callback.
    cached = metric.compute() if on_step else None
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
    expanded = torch.zeros(2, 257).expand(32, -1, -1).requires_grad_()
    dense = expanded.contiguous()
    with torch.inference_mode():
        for preds in (dense, expanded):
            with pytest.raises(ValueError, match="autograd requires"):
                metric(preds, dense.detach())
        assert metric.total.item() == 0
        assert metric(expanded.detach(), dense.detach()).item() == 0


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

    def spy(p, t, fs=48_000, *, backend="auto"):
        seen.append(backend)
        return real_zimtohrli(p, t, fs, backend=backend)

    monkeypatch.setattr("torchzimtohrli.metric.zimtohrli", spy)
    batch = metric(preds[:2], target[:2])
    metric.update(preds[2:], target[2:])
    assert seen == ["torch", "torch"]
    torch.testing.assert_close(batch, real_zimtohrli(preds[:2], target[:2], backend="torch").mean())
    torch.testing.assert_close(metric.compute(), real_zimtohrli(preds, target, backend="torch").mean())
    assert metric.clone().backend == "torch"

    monkeypatch.undo()
    fused = Zimtohrli(backend="cuda_fused")
    assert fused.backend == "cuda_fused"
    with pytest.raises(ValueError, match="CUDA waveforms"):
        fused.update(preds[:1], target[:1])
    assert fused.total.item() == 0 and fused.update_count == 0


@pytest.mark.parametrize(
    ("use_reentrant", "ckpt_kwargs", "post_square"),
    [
        (True, {}, True),
        (True, {}, False),
        (False, {}, True),
        (False, {"debug": True}, True),
        (False, {}, False),
        (False, {"early_stop": False}, False),
    ],
    ids=[
        "reentrant-square",
        "reentrant-direct",
        "nonreentrant-square",
        "nonreentrant-square-debug",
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
