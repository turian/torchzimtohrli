"""Check channel association before NSIM and the divisor after it."""

import hashlib
import math
import struct

import pytest
import torch

from torchzimtohrli import _api, zimtohrli
from torchzimtohrli._api import distance_batch
from torchzimtohrli._perceptual import scale_pair


def _stereo_inputs():
    # Independent reconstruction from the synthetic-stereo specification and inventory
    # pinned in docs/nsim.md. Each record contains seven full frames.
    samples = 7 * 564
    table = [round(16384 * math.sin(math.tau * k / 256)) for k in range(257)]
    step = 48_000_000 // 256
    center = []
    for i in range(samples):
        index, offset = divmod(i * 1_001_040 % 48_000_000, step)
        value = table[index] * (step - offset) + table[index + 1] * offset
        magnitude = (abs(value) + step // 2) // step
        center.append((-magnitude if value < 0 else magnitude) / 32768)

    def noise(x):
        result = []
        for _ in range(samples):
            x ^= (x << 13) & 0xFFFFFFFF
            x ^= x >> 17
            x ^= (x << 5) & 0xFFFFFFFF
            result.append(((x >> 16) - 32768) / 65536)
        return result

    a, d = noise(0x1A2B3C4D), noise(0x8192A3B4)
    ca, ac, cd, dc = [center, a], [a, center], [center, d], [d, center]
    for (left, right), digest in (
        (ca, "7ad042e4ad9bf03d2832f8a1c8b5083d3c5ff609f204e00b737ebfcccbab5fd5"),
        (ac, "a9747af659659d26ba17ef3ee9dd37e734cb42eb754efa24c344c22a1e2f6c62"),
        (cd, "8b6875389b7c2708800416dda9be079f92bf74af79303e986a0944b3a6aa389f"),
        (dc, "46cf867578d1d6654f0b9b06ddaae8ebfd1675b613d711ab1b10c1655376e4dd"),
    ):
        raw = struct.pack(f"<{samples * 2}f", *left, *right)
        assert hashlib.sha256(raw).hexdigest() == digest
    # exchange-3948, asymmetric-3948, permuted-3948
    return [ca, ca, ac], [ac, cd, dc]


@torch.no_grad()
def test_stereo_association_and_rms_on_pinned_pairs(monkeypatch):
    reference, estimate = (torch.tensor(x, dtype=torch.float32) for x in _stereo_inputs())

    def score(reduction):
        return distance_batch(reference, estimate, reduction=reduction)

    def check_channels(channels):
        assert channels[1, 0] < channels[1, 1], "asymmetric-3948 lost channel contrast"
        assert torch.equal(channels[1], channels[2].flip(0))

    original = score("none")
    check_channels(original)

    def mix_before_scaling(a, b):
        # In exchange-3948, the same two spectra arrive in opposite orders.
        assert torch.equal(a[:2], b[:2].flip(0)) and not torch.equal(a[0], a[1])

        def mix(x):
            return ((x[0::2] + x[1::2]) / 2).repeat_interleave(2, dim=0)

        mixed_a, mixed_b = mix(a), mix(b)
        assert torch.equal(mixed_a[:2], mixed_b[:2])
        return scale_pair(mixed_a, mixed_b)

    with monkeypatch.context() as patch:
        patch.setattr(_api, "scale_pair", mix_before_scaling)
        mixed = score("none")
        with pytest.raises(AssertionError, match="asymmetric-3948 lost channel contrast"):
            check_channels(mixed)
        assert torch.equal(mixed[:, 0], mixed[:, 1])
        assert (mixed[0] < original[0]).all()
    assert torch.equal(score("none"), original)

    left, right = original.unbind(1)
    squared_sum = left.square() + right.square()
    expected = (squared_sum / 2).sqrt()
    assert torch.equal(score("rms"), expected)

    def euclidean(channels, reduction):
        assert reduction == "rms" and torch.equal(channels, original)
        return channels.square().sum(1).sqrt()

    with monkeypatch.context() as patch:
        patch.setattr(_api, "reduce_channels", euclidean)
        wrong = score("rms")
        assert torch.equal(wrong, squared_sum.sqrt())
        assert (wrong > expected).all()
    assert torch.equal(score("rms"), expected)


@torch.no_grad()
def test_stereo_single_channel_polarity_reversal_scores_zero_despite_mono_cancellation():
    # Regression for https://github.com/turian/torchzimtohrli/issues/357:
    # Zimtohrli scores each stereo channel independently using squared band
    # energies, so flipping one channel's polarity ([x, x] vs [x, -x]) scores
    # exactly 0.0 even though a mono downmix cancels completely to silence.
    samples = 2 * 564
    t = torch.arange(samples, dtype=torch.float32) / 48_000.0
    x = 0.5 * torch.sin(2.0 * math.pi * 440.0 * t) + 0.25 * torch.sin(
        2.0 * math.pi * 1_500.0 * t
    )
    assert x.abs().max().item() > 0.5

    ref = torch.stack((x, x), dim=0)
    est = torch.stack((x, -x), dim=0)

    # Mono downmix of the polarity-inverted estimate cancels completely to silence.
    mono_ref = ref.mean(dim=0)
    mono_est = est.mean(dim=0)
    assert torch.equal(mono_ref, x)
    assert torch.equal(mono_est, torch.zeros_like(x))

    # Per-channel, mean-pooled, RMS-pooled, and batched stereo scores are all 0.0.
    zero_pair = torch.zeros(2, dtype=torch.float32)
    zero_scalar = torch.tensor(0.0, dtype=torch.float32)
    assert torch.equal(zimtohrli(est, ref), zero_pair)
    for reduction in ("mean", "rms"):
        assert torch.equal(
            zimtohrli(est, ref, channel_dim=-2, channel_reduction=reduction),
            zero_scalar,
        )
        assert torch.equal(
            zimtohrli(est[None], ref[None], channel_dim=-2, channel_reduction=reduction),
            torch.zeros(1, dtype=torch.float32),
        )
        assert torch.equal(
            distance_batch(ref[None], est[None], reduction=reduction),
            torch.zeros(1, dtype=torch.float32),
        )

    # Positive controls: the mono cancellation itself scores strictly positive,
    # and changing the inverted channel's amplitude is detected on that channel.
    assert zimtohrli(mono_est, mono_ref).item() > 1e-3
    attenuated = torch.stack((x, -0.5 * x), dim=0)
    att_scores = zimtohrli(attenuated, ref)
    assert att_scores[0].item() == 0.0
    assert att_scores[1].item() > 0.0
