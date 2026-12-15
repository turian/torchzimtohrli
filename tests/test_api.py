"""Installed-package smoke checks. We use only public calls, pytest and torch."""

import pytest
import torch

from torchzimtohrli import distance, distance_batch
from torchzimtohrli.functional import zimtohrli


def test_signed_pair_mono_and_batch_shapes():
    x = torch.linspace(-0.75, 0.75, 96)
    y = x.roll(13) * 0.5
    score = distance(x, y, sample_rate=48000)
    assert score.shape == ()
    assert score.device == x.device and score.dtype == torch.float32
    assert torch.isfinite(score) and score > 0
    for a, b in ((x, y), (x[None], y[None])):
        channels = distance(a, b, reduction="none")
        assert channels.shape == (1,)
        torch.testing.assert_close(channels[0], score)
    batch = distance_batch(x[None, None], y[None, None])
    assert batch.shape == (1,)
    torch.testing.assert_close(batch[0], score)
    with pytest.raises(ValueError, match="48000 Hz"):
        distance(x, y, sample_rate=16000)


def test_channel_swap_is_visible_before_folding():
    x = torch.linspace(-0.8, 0.8, 64)
    reference = x.expand(2, -1)
    estimate = torch.stack((x, torch.zeros_like(x)))
    channels = distance(reference, estimate, reduction="none")
    assert channels.shape == (2,)
    assert channels[0] <= 1e-6 and channels[1] > channels[0]
    swapped = estimate.flip(0)
    reordered = distance(reference, swapped, reduction="none")
    torch.testing.assert_close(reordered, channels.flip(0))
    torch.testing.assert_close(distance(reference, estimate), channels.mean())
    torch.testing.assert_close(distance(reference, swapped), channels.mean())
    rms = distance(reference, estimate, reduction="rms")
    torch.testing.assert_close(rms, (channels.square().sum() / 2).sqrt())
    assert rms > channels.mean()


def test_empty_waveform_identifies_operand_before_shape_mismatch():
    sample = torch.ones(1)
    empty = sample[:0]
    with pytest.raises(ValueError, match=r"preds \(estimate\) must have nonempty"):
        zimtohrli(empty, sample)
    with pytest.raises(ValueError, match=r"target \(reference\) must have nonempty"):
        zimtohrli(sample, empty)


def test_silence_one_sample_and_final_impulse():
    # A lone drive update has yet to reach the last accumulator. The final
    # impulse in a 33-sample signal reaches earlier drives via FIR lookahead.
    silence = torch.zeros(33)
    impulse = silence.clone()
    impulse[-1] = 1
    baseline = distance(silence, silence)
    assert 0 <= baseline <= 1e-6
    torch.testing.assert_close(distance(silence[-1:], impulse[-1:]), baseline)
    torch.testing.assert_close(zimtohrli(impulse[-1:], silence[-1:]), baseline)
    assert distance(silence, impulse) > baseline


def test_noncontiguous_inputs_and_independent_calls():
    storage = torch.linspace(-1, 1, 130)
    before = storage.clone()
    reference, estimate = storage[::2], storage[1::2]
    first = distance(reference, estimate)
    distance(estimate, torch.zeros_like(estimate))
    torch.testing.assert_close(distance(reference, estimate), first, rtol=0, atol=0)
    torch.testing.assert_close(distance(reference.clone(), estimate.clone()), first)
    assert torch.equal(storage.view(torch.int32), before.view(torch.int32))
