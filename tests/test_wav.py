import struct
import wave

import pytest
import torch

from examples.score_wav import read_pcm16, score
from torchzimtohrli.functional import zimtohrli


def write(path, rate, left):
    with wave.open(str(path), "wb") as target:
        target.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        target.writeframes(struct.pack("<hh", left, 32767) * 64)


def test_stereo_pcm16_scale_layout_order_and_rate(tmp_path):
    pred, ref = tmp_path / "pred.wav", tmp_path / "ref.wav"
    write(pred, 48_000, 0)
    write(ref, 48_000, -32768)
    decoded = read_pcm16(ref)
    assert decoded.shape == (2, 64)
    assert decoded[:, 0].tolist() == [-1.0, 32767 / 32768]
    expected = zimtohrli(read_pcm16(pred), decoded)
    assert expected[0] > expected[1]
    torch.testing.assert_close(score(pred, ref), expected)
    write(pred, 44_100, 0)
    with pytest.raises(ValueError, match="48000"):
        score(pred, ref)
