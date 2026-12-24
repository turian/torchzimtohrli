"""Installed-package smoke checks. We use only public calls, pytest and torch."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

import torchzimtohrli
from torchzimtohrli import (
    ZimtohrliDetails,
    zimtohrli,
    zimtohrli_details,
    zimtohrli_to_mos,
)


def test_torch_alone_in_a_worker_thread():
    # One view operation exposed the Python 3.15 crash independently of the scorer.
    values = torch.arange(6.0).reshape(2, 3)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(lambda: values.movedim(0, 1).sum().item()).result()
    assert result == 15.0


def test_thread_pool_calls_match_serial_calls_bitwise():
    def _bits(values: torch.Tensor) -> list[int]:
        return values.detach().contiguous().view(torch.int32).flatten().tolist()

    g = torch.Generator().manual_seed(5)
    pairs = []
    for _ in range(8):
        reference = torch.rand(3, 400, generator=g) * 2 - 1
        estimate = (reference + 0.1 * torch.randn(3, 400, generator=g)).clamp(-1, 1)
        pairs.append((estimate, reference))
    serial = [_bits(zimtohrli(*pair)) for pair in pairs]
    # A swapped or shared result would be visible: every call differs.
    assert len({tuple(bits) for bits in serial}) == len(pairs)
    with ThreadPoolExecutor(max_workers=4) as pool:
        parallel = list(pool.map(lambda pair: _bits(zimtohrli(*pair)), pairs * 2))
    assert parallel == serial * 2


def test_signed_pair_mono_and_batch_shapes():
    target = torch.linspace(-0.75, 0.75, 96)
    preds = target.roll(13) * 0.5
    score = zimtohrli(preds, target, fs=48_000)
    assert score.shape == ()
    assert score.device == target.device and score.dtype == torch.float32
    assert torch.isfinite(score) and score > 0
    assert isinstance(torchzimtohrli.__version__, str) and torchzimtohrli.__version__
    assert not hasattr(torchzimtohrli, "distance")
    assert not hasattr(torchzimtohrli, "distance_batch")

    details = zimtohrli_details(reference=target, degraded=preds, fs=48_000)
    assert isinstance(details, ZimtohrliDetails)
    assert details.sample_rate == 48_000
    assert details.channel_distances.shape == (1,)
    torch.testing.assert_close(details.distance, score, rtol=0, atol=0)
    torch.testing.assert_close(details.channel_distances[0], score, rtol=0, atol=0)
    torch.testing.assert_close(details.mos, zimtohrli_to_mos(score), rtol=0, atol=0)

    batch = zimtohrli(preds[None, None], target[None, None], channel_dim=-2)
    assert batch.shape == (1,)
    torch.testing.assert_close(batch[0], score)
    with pytest.raises(ValueError, match="48000 Hz"):
        zimtohrli(preds, target, fs=16_000)
    with pytest.raises(TypeError):
        zimtohrli_details(target, preds)  # type: ignore[misc]


def test_channel_swap_is_visible_before_folding():
    x = torch.linspace(-0.8, 0.8, 64)
    reference = x.expand(2, -1)
    estimate = torch.stack((x, torch.zeros_like(x)))
    channels = zimtohrli(estimate, reference)
    assert channels.shape == (2,)
    assert channels[0] <= 1e-6 and channels[1] > channels[0]
    swapped = estimate.flip(0)
    reordered = zimtohrli(swapped, reference)
    torch.testing.assert_close(reordered, channels.flip(0))
    torch.testing.assert_close(zimtohrli(estimate, reference, channel_dim=-2), channels.mean())
    torch.testing.assert_close(zimtohrli(swapped, reference, channel_dim=-2), channels.mean())
    rms = zimtohrli(estimate, reference, channel_dim=-2, channel_reduction="rms")
    torch.testing.assert_close(rms, (channels.square().sum() / 2).sqrt())
    assert rms > channels.mean()
    details = zimtohrli_details(
        reference=reference, degraded=estimate, channel_dim=-2, channel_reduction="rms"
    )
    torch.testing.assert_close(details.distance, rms, rtol=0, atol=0)
    torch.testing.assert_close(details.channel_distances, channels, rtol=0, atol=0)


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
    baseline = zimtohrli(silence, silence)
    assert 0 <= baseline <= 1e-6
    torch.testing.assert_close(zimtohrli(impulse[-1:], silence[-1:]), baseline)
    torch.testing.assert_close(
        zimtohrli_details(reference=silence[-1:], degraded=impulse[-1:]).distance, baseline
    )
    assert zimtohrli(impulse, silence) > baseline
    assert zimtohrli(silence, impulse) > baseline


def test_noncontiguous_inputs_and_independent_calls():
    storage = torch.linspace(-1, 1, 130)
    before = storage.clone()
    reference, estimate = storage[::2], storage[1::2]
    first = zimtohrli(estimate, reference)
    zimtohrli(torch.zeros_like(estimate), estimate)
    torch.testing.assert_close(zimtohrli(estimate, reference), first, rtol=0, atol=0)
    torch.testing.assert_close(zimtohrli(estimate.clone(), reference.clone()), first)
    assert torch.equal(storage.view(torch.int32), before.view(torch.int32))
