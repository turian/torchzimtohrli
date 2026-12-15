import struct
import wave

import pytest
import torch

from examples.score_wav import read_pcm16, score
from torchzimtohrli.functional import zimtohrli


def write(path, rate, left, tail=b""):
    with wave.open(str(path), "wb") as target:
        target.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        target.writeframes(struct.pack("<hh", left, 32767) * 64 + tail)


def test_stereo_pcm16_scale_layout_order_and_rate(tmp_path):
    pred, ref = tmp_path / "pred.wav", tmp_path / "ref.wav"
    write(pred, 48_000, 0)
    write(ref, 48_000, -32768)
    decoded = read_pcm16(ref)
    assert decoded.shape == (2, 64)
    assert decoded[:, 0].tolist() == [-1.0, 32767 / 32768]
    expected = zimtohrli(read_pcm16(pred), decoded)
    assert expected[0] > expected[1]
    torch.testing.assert_close(score(ref, pred), expected)
    write(pred, 44_100, 0)
    with pytest.raises(ValueError, match="48000"):
        score(ref, pred)


def test_zero_frame_wav_is_rejected_but_one_silent_frame_scores(tmp_path):
    empty, silent = tmp_path / "empty.wav", tmp_path / "silent.wav"
    for path, frames in ((empty, 0), (silent, 1)):
        with wave.open(str(path), "wb") as target:
            target.setparams((1, 2, 48_000, 0, "NONE", "not compressed"))
            target.writeframes(bytes(2 * frames))

    with pytest.raises(ValueError, match="expected 1 to 816000 frames"):
        score(empty, empty)
    assert 0 <= score(silent, silent).item() <= 1e-6


def test_incomplete_stereo_frame_cannot_be_scored_as_an_equal_length_pair(tmp_path):
    pred, ref = tmp_path / "pred.wav", tmp_path / "ref.wav"
    write(ref, 48_000, 0)
    write(pred, 48_000, 0, tail=struct.pack("<h", -32768))
    with pytest.raises(ValueError, match="incomplete PCM16 frame"):
        score(ref, pred)
    write(pred, 48_000, 0)
    torch.testing.assert_close(score(ref, pred), score(ref, ref))
