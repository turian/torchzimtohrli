"""The 44.1 to 48 kHz example keeps the pair aligned and its axes intact."""

import runpy
from pathlib import Path

import pytest
import torch

EXAMPLE = runpy.run_path(str(Path(__file__).parents[1] / "examples/resample.py"))
to_48k = EXAMPLE["to_48k"]


def _tones(rate: int, samples: int) -> torch.Tensor:
    t = torch.arange(samples, dtype=torch.float64) / rate
    hz = torch.tensor([220.0, 997.0, 3_000.0, 9_000.0], dtype=torch.float64)
    return (0.5 * torch.sin(2 * torch.pi * hz[:, None] * t)).float().reshape(2, 2, samples)


def test_resampled_tones_keep_time_origin_axes_and_length():
    preds, target = _tones(44_100, 4_411), 0.5 * _tones(44_100, 4_411)
    out_preds, out_target = to_48k(preds, target, fs=44_100)
    expected = _tones(48_000, 4_802)  # ceil(4411 * 160 / 147)
    assert out_preds.shape == out_target.shape == expected.shape
    assert out_preds.dtype == out_target.dtype == torch.float32
    # Away from the zero-padded edges we match tones sampled at 48 kHz.
    # A delay of one output sample would miss by about 0.014 even at 220 Hz.
    torch.testing.assert_close(out_preds[..., 64:-64], expected[..., 64:-64], rtol=0, atol=2e-3)
    torch.testing.assert_close(out_target, 0.5 * out_preds, rtol=0, atol=1e-7)


def test_48k_is_untouched_and_bad_input_is_refused():
    preds, target = _tones(48_000, 480), _tones(48_000, 480)
    out_preds, out_target = to_48k(preds, target, fs=48_000)
    assert out_preds is preds and out_target is target
    with pytest.raises(ValueError, match="same shape"):
        to_48k(preds, target[..., :-1], fs=44_100)
    with pytest.raises(ValueError, match="44100"):
        to_48k(preds, target, fs=16_000)
    # A full-scale step rings past one. We raise instead of clipping.
    step = torch.cat((-torch.ones(100), torch.ones(100)))
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        to_48k(step, step, fs=44_100)
    nan = torch.full((200,), float("nan"))
    with pytest.raises(ValueError, match="finite"):
        to_48k(nan, nan, fs=44_100)


def test_example_runs(capsys):
    EXAMPLE["main"]()
    assert capsys.readouterr().out.startswith("Distances")


@pytest.mark.parametrize("fs", [44_100, 48_000])
@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
def test_integer_samples_are_refused_not_silenced(fs, dtype):
    # The resampling filter cast to an integer dtype is zero, so PCM counts came
    # out as all zeros and the caller scored silence.
    pcm = torch.full((2_000,), 1, dtype=dtype)
    with pytest.raises(TypeError, match="floating-point"):
        to_48k(pcm, pcm, fs=fs)
    scaled = pcm.float() / 32768
    for preds, target in ((pcm, scaled), (scaled, pcm)):
        with pytest.raises(TypeError, match="floating-point"):
            to_48k(preds, target, fs=fs)
