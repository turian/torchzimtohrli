"""Score two aligned, uncompressed 48 kHz PCM16 WAV files without resampling."""

import argparse
import sys
import wave
from array import array
from pathlib import Path

import torch

from torchzimtohrli.functional import zimtohrli


def read_pcm16(path: Path) -> torch.Tensor:
    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        frames = source.getnframes()
        if source.getframerate() != 48_000:
            raise ValueError(f"{path}: expected 48000 Hz")
        if channels not in (1, 2) or source.getsampwidth() != 2 or source.getcomptype() != "NONE":
            raise ValueError(f"{path}: expected uncompressed mono or stereo PCM16")
        if not 1 <= frames <= 816_000:
            raise ValueError(f"{path}: expected 1 to 816000 frames")
        # getnframes() rounds down. Read one frame beyond that count to
        # catch a partial final frame within the WAV data chunk.
        data = source.readframes(frames + 1)
    if len(data) != frames * channels * 2:
        raise ValueError(f"{path}: truncated WAV data or incomplete PCM16 frame")
    samples = array("h", data)
    if sys.byteorder != "little":
        samples.byteswap()
    return torch.tensor(samples, dtype=torch.float32).reshape(frames, channels).T / 32768


def score(reference: Path, prediction: Path) -> torch.Tensor:
    return zimtohrli(preds=read_pcm16(prediction), target=read_pcm16(reference), fs=48_000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("prediction", type=Path)
    args = parser.parse_args()
    distances = score(args.reference, args.prediction)
    print("Channel distances", distances.tolist())
    print("Channel mean", distances.mean().item())
