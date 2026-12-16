"""Metamorphic relations between public calls on CPU.

Each relation rearranges independent lanes or channels and predicts the
rearranged result. Lanes are scored independently, so we require exact
agreement. The pinned stereo and batch tests already cover reversal,
channel exchange on the estimate only and noncontiguous gains.
"""

import torch

from torchzimtohrli import distance, distance_batch
from torchzimtohrli.functional import zimtohrli

SAMPLES = 600  # One complete 564-sample block and a partial tail.


def _signals(lanes: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return distinct reference and estimate lanes [lanes, SAMPLES]."""
    gen = torch.Generator().manual_seed(seed)
    n = torch.arange(SAMPLES, dtype=torch.float64)
    reference, estimate = [], []
    for lane in range(lanes):
        kind = lane % 4
        if kind == 0:
            x = 0.3 * torch.randn(SAMPLES, generator=gen, dtype=torch.float64)
        elif kind == 1:
            x = 0.5 * torch.sin(2 * torch.pi * (200 + 150 * lane) * n / 48_000)
        elif kind == 2:
            x = torch.zeros(SAMPLES, dtype=torch.float64)
            x[torch.randint(SAMPLES, (5,), generator=gen)] = 0.8
        else:
            x = torch.zeros(SAMPLES, dtype=torch.float64)
        noise = torch.randn(SAMPLES, generator=gen, dtype=torch.float64)
        y = x * (0.4 + 0.1 * lane) + 0.05 * noise
        reference.append(x.clamp(-1, 1).float())
        estimate.append(y.roll(lane).clamp(-1, 1).float())
    return torch.stack(reference), torch.stack(estimate)


def _exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_permutation_and_copies_match_single_calls():
    reference, estimate = _signals(6)
    reference, estimate = reference[:, None], estimate[:, None]
    single = torch.stack([distance(r, e, reduction="none") for r, e in zip(reference, estimate)])
    assert single.unique().numel() == 6
    full = distance_batch(reference, estimate, reduction="none")
    _exact(full, single)
    order = torch.randperm(6, generator=torch.Generator().manual_seed(3))
    _exact(distance_batch(reference[order], estimate[order], reduction="none"), single[order])
    # Copies as stride-0 views and as dense repeats.
    for copies in (
        (reference[2:3].expand(5, -1, -1), estimate[2:3].expand(5, -1, -1)),
        (reference[2:3].repeat(5, 1, 1), estimate[2:3].repeat(5, 1, 1)),
    ):
        _exact(distance_batch(*copies, reduction="none"), single[2].expand(5, 1))


def test_functional_restores_any_leading_axes():
    reference, estimate = _signals(12)
    flat = zimtohrli(estimate, reference)
    assert flat.shape == (12,)
    for shape in ((12,), (3, 4), (2, 3, 2), (1, 2, 1, 6, 1)):
        values = zimtohrli(estimate.reshape(*shape, -1), reference.reshape(*shape, -1))
        assert values.shape == shape
        _exact(values.flatten(), flat)
    # A transposed, noncontiguous view returns the transposed result.
    grid_r, grid_e = reference.reshape(3, 4, -1), estimate.reshape(3, 4, -1)
    transposed = zimtohrli(grid_e.transpose(0, 1), grid_r.transpose(0, 1))
    _exact(transposed, flat.reshape(3, 4).T)


def test_duplicated_mono_and_channel_exchange():
    reference, estimate = _signals(4)
    mono = distance_batch(reference[:, None], estimate[:, None], reduction="none")
    stereo_r = reference[:, None].expand(-1, 2, -1)
    stereo_e = estimate[:, None].expand(-1, 2, -1)
    _exact(distance_batch(stereo_r, stereo_e, reduction="none"), mono.expand(-1, 2))
    for reduction in ("mean", "rms"):
        _exact(distance_batch(stereo_r, stereo_e, reduction=reduction), mono[:, 0])

    # Distinct channels: exchanging both sides exchanges the channel scores.
    pair_r, pair_e = reference.reshape(2, 2, -1), estimate.reshape(2, 2, -1)
    channels = distance_batch(pair_r, pair_e, reduction="none")
    assert (channels[:, 0] != channels[:, 1]).all()
    _exact(distance_batch(pair_r.flip(1), pair_e.flip(1), reduction="none"), channels.flip(1))
    for reduction in ("mean", "rms"):
        _exact(
            distance_batch(pair_r.flip(1), pair_e.flip(1), reduction=reduction),
            distance_batch(pair_r, pair_e, reduction=reduction),
        )


def test_reductions_and_shapes_for_one_and_two_channels():
    reference, estimate = _signals(6)
    for batch, channels in ((1, 1), (6, 1), (1, 2), (3, 2)):
        r = reference[: batch * channels].reshape(batch, channels, -1)
        e = estimate[: batch * channels].reshape(batch, channels, -1)
        none = distance_batch(r, e, reduction="none")
        assert none.shape == (batch, channels)
        mean = distance_batch(r, e, reduction="mean")
        rms = distance_batch(r, e, reduction="rms")
        assert mean.shape == rms.shape == (batch,)
        if channels == 1:
            # sqrt(fl(v * v)) == v for float32 v that neither underflows nor overflows.
            assert (none > 1e-15).all()
            _exact(mean, none[:, 0])
            _exact(rms, none[:, 0])
        else:
            assert (rms > mean).all()
        last = batch - 1
        assert distance(r[last], e[last], reduction="none").shape == (channels,)
        _exact(distance(r[last], e[last], reduction="none"), none[last])
        _exact(distance(r[last], e[last], reduction="rms"), rms[last])
    assert distance(reference[0], estimate[0], reduction="none").shape == (1,)
    mono = distance(reference[0], estimate[0])
    _exact(distance(reference[0], estimate[0], reduction="rms"), mono)


def test_public_calls_agree_with_their_argument_roles():
    # zimtohrli is prediction-first. distance and distance_batch are reference-first.
    reference, estimate = _signals(4)
    r, e = reference.reshape(2, 2, -1), estimate.reshape(2, 2, -1)
    functional = zimtohrli(e, r)
    _exact(functional, distance_batch(r, e, reduction="none"))
    _exact(functional.mean(-1), distance_batch(r, e))
    _exact(functional[1], distance(r[1], e[1], reduction="none"))
    # These inputs score the same in both orders. The directional tie in
    # test_batch.py shows that the roles can change a score.


def test_out_of_band_characterization():
    # Observed on macOS arm64 CPU. A 10 Hz tone lies below the lowest band
    # edge, yet on a tonal reference it scores above an in-band 1 kHz tone at
    # the same amplitude. A 23 kHz tone barely registers against noise.
    # https://github.com/turian/torchzimtohrli/issues/207
    samples = 8 * 564
    n = torch.arange(samples, dtype=torch.float64)
    fade = torch.ones(samples, dtype=torch.float64)
    ramp = torch.sin(0.5 * torch.pi * torch.arange(480, dtype=torch.float64) / 480) ** 2
    fade[:480], fade[-480:] = ramp, ramp.flip(0)

    def tone(hz, amplitude):
        return amplitude * fade * torch.sin(2 * torch.pi * hz * n / 48_000)

    gen = torch.Generator().manual_seed(7)
    noise = 0.2 * torch.randn(samples, generator=gen, dtype=torch.float64)
    references = torch.stack([tone(440, 0.4)] * 2 + [noise] * 2).float()
    added = torch.stack([tone(10, 0.05), tone(1000, 0.05), tone(23_000, 0.05), tone(1000, 0.05)])
    estimates = (references + added.float()).clamp(-1, 1)
    sub, tonal, high, broadband = distance_batch(references[:, None], estimates[:, None]).tolist()
    assert sub > 1.5 * tonal > 0
    assert 0 <= high < 0.01 * broadband
