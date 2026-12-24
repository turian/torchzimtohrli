"""Silence, tiny waveforms and leakage at the public scoring call."""

import hashlib
import warnings

import pytest
import torch

from torchzimtohrli import zimtohrli

# 45 signed PCM16 counts, then zeros:
# https://github.com/turian/verifyzimtohrli/issues/157
_PULSE = (
    -17617, 32767, 3095, -20502, 329, 10603, -2692, -6274, 1956, 2774, -1948, -1595,
    1084, 503, -887, -305, 418, -5, -330, -22, 126, -61, -107, 14, 27, -39, -31, 9, 1,
    -18, -8, 3, -3, -7, -2, 0, -2, -3, -1, 0, -1, -1, 0, 0, -1,
)


def _pulse(samples: int) -> torch.Tensor:
    wave = torch.zeros(samples)
    wave[: len(_PULSE)] = torch.tensor(_PULSE, dtype=torch.float32) / 32768
    return wave


@pytest.mark.parametrize(
    "samples, google",
    # Google bca3c9c, static SSE2, scored both directions.
    [(128, 2.0**-24), (1128, 0.0)],
)
def test_pulse_against_silence_matches_google(samples, google):
    assert hashlib.sha256(_pulse(1128).numpy().tobytes()).hexdigest() == (
        "bc407329cd49eac2d547079484c7550cb77c89148acd69084d829515060729d6"
    )
    pulse, silence = _pulse(samples), torch.zeros(samples)
    assert [zimtohrli(pulse, silence).item(), zimtohrli(silence, pulse).item()] == [google] * 2


def test_constant_levels_around_one_pcm_count_step():
    half = torch.tensor(0.5 / 32768)
    mid = torch.tensor(40.5 / 32768)
    up, down = torch.tensor(1.0), torch.tensor(-1.0)
    levels = torch.stack(
        [
            torch.tensor(0.0),
            half.nextafter(down),
            half,
            half.nextafter(up),
            torch.tensor(40.25 / 32768),
            mid,
            mid.nextafter(up),
            torch.tensor(41 / 32768),
        ]
    )
    quiet = levels[:, None].expand(-1, 5120).clone()
    square = torch.where(torch.arange(5120) % 96 < 48, 0.5, -0.5).expand_as(quiet).clone()
    assert torch.equal(zimtohrli(quiet, quiet), torch.zeros(len(levels)))
    for preds, target in ((square, quiet), (quiet, square)):
        batched = zimtohrli(preds, target)
        single = torch.stack([zimtohrli(p, t) for p, t in zip(preds, target)])
        reversed_ = zimtohrli(preds.flip(0), target.flip(0)).flip(0)
        warnings.warn(f"levels: {batched.tolist()}")
        assert torch.isfinite(batched).all() and (batched > 0).all()
        assert (batched - single).abs().max() <= 1e-6
        assert (batched - reversed_).abs().max() <= 1e-6
