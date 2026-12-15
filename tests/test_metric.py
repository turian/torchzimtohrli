"""TorchMetrics Audio conventions exercised through the installed package."""

import pytest
import torch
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


def test_prediction_gradients_survive_forward():
    preds, target = pairs()
    pred = preds[2].clone().requires_grad_()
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
    for x in (torch.tensor(0.0), torch.zeros(0, 1), torch.zeros(1, 0)):
        with pytest.raises(ValueError, match="nonempty"):
            zimtohrli(x, x)
