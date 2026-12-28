"""Score two aligned, uncompressed 48 kHz PCM16 WAV files without resampling."""

import argparse
import errno
import os
import stat
import struct
import sys
from array import array
from pathlib import Path

import torch

from torchzimtohrli import zimtohrli

_SENTINEL_SIZE = 0xFFFFFFFF
_WAVE_FORMAT_PCM = 1
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
_PCM_SUBFORMAT = bytes.fromhex("0100000000001000800000aa00389b71")
_SAMPLE_RATE = 48_000
_MAX_FRAMES = 816_000
_MAX_FILE_BYTES = 512 * 1024 * 1024


def _format_chunk_id(chunk_id: bytes) -> str:
    if all(0x20 <= byte <= 0x7E for byte in chunk_id):
        return chunk_id.decode("ascii")
    return "0x" + chunk_id.hex()


def _read_regular_bytes(path: Path | str) -> bytes:
    """Read raw bytes from a regular, non-symlink file without following a final symlink.

    Windows lacks O_NOFOLLOW, so only os.lstat rejects a symlink there.
    """
    lstat = os.lstat(path)
    if stat.S_ISLNK(lstat.st_mode):
        raise ValueError(f"{path}: symlinked WAV input is not allowed")
    if not stat.S_ISREG(lstat.st_mode):
        raise ValueError(f"{path}: expected a regular WAV file")
    if lstat.st_size > _MAX_FILE_BYTES:
        raise ValueError(
            f"{path}: WAV file size {lstat.st_size} exceeds maximum {_MAX_FILE_BYTES}"
        )

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"{path}: symlinked WAV input is not allowed") from exc
        if exc.errno == errno.EISDIR:
            raise ValueError(f"{path}: expected a regular WAV file") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{path}: expected a regular WAV file")
        if st.st_size > _MAX_FILE_BYTES:
            raise ValueError(
                f"{path}: WAV file size {st.st_size} exceeds maximum {_MAX_FILE_BYTES}"
            )
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(_MAX_FILE_BYTES + 1)
    finally:
        os.close(fd)
    if len(raw) > _MAX_FILE_BYTES:
        raise ValueError(f"{path}: WAV file size exceeds maximum {_MAX_FILE_BYTES}")
    return raw


def _read_pcm16_samples(path: Path | str) -> tuple[array, int]:
    """Return the interleaved samples and the channel count, or refuse the file."""
    raw = _read_regular_bytes(path)
    size = len(raw)
    if size == 0:
        raise ValueError(f"{path}: empty WAV file")
    if size < 12:
        raise ValueError(f"{path}: truncated RIFF/WAVE header ({size} bytes < 12)")
    if raw[0:4] != b"RIFF":
        raise ValueError(f"{path}: invalid RIFF header")
    (riff_size,) = struct.unpack_from("<I", raw, 4)
    if riff_size == _SENTINEL_SIZE:
        raise ValueError(f"{path}: 0xFFFFFFFF sentinel size in RIFF header")
    if raw[8:12] != b"WAVE":
        raise ValueError(f"{path}: invalid WAVE header")
    declared_total = riff_size + 8
    if declared_total != size:
        raise ValueError(
            f"{path}: RIFF size mismatch (header declares {declared_total} bytes, file has {size})"
        )

    view = memoryview(raw)
    offset = 12
    fmt: tuple[int, int] | None = None
    data: memoryview | None = None
    fact_samples: int | None = None
    while offset < size:
        if size - offset < 8:
            raise ValueError(f"{path}: truncated chunk header at byte {offset}")
        chunk_id = raw[offset : offset + 4]
        chunk_name = _format_chunk_id(chunk_id)
        (chunk_size,) = struct.unpack_from("<I", raw, offset + 4)
        if chunk_size == _SENTINEL_SIZE:
            raise ValueError(f"{path}: 0xFFFFFFFF sentinel size in {chunk_name} chunk")
        payload_start = offset + 8
        available = size - payload_start
        if chunk_size > available:
            raise ValueError(
                f"{path}: truncated {chunk_name} chunk (declares {chunk_size} bytes, {available} available)"
            )
        payload_end = payload_start + chunk_size
        payload = view[payload_start:payload_end]

        if chunk_size % 2 == 1:
            if payload_end >= size:
                raise ValueError(
                    f"{path}: missing RIFF pad byte after odd-sized {chunk_name} chunk"
                )
            pad = raw[payload_end]
            if pad != 0:
                raise ValueError(
                    f"{path}: non-zero RIFF pad byte 0x{pad:02x} after odd-sized {chunk_name} chunk"
                )
            offset = payload_end + 1
        else:
            offset = payload_end

        if chunk_id == b"fmt ":
            if fmt is not None:
                raise ValueError(f"{path}: duplicate fmt chunk")
            if chunk_size < 16:
                raise ValueError(f"{path}: invalid fmt chunk size {chunk_size}")
            format_tag, channels, sample_rate, byte_rate, block_align, bits_per_sample = (
                struct.unpack_from("<HHIIHH", payload, 0)
            )
            if format_tag == _WAVE_FORMAT_EXTENSIBLE:
                # The channel mask (bytes 20 to 24) only assigns speaker positions. It changes
                # neither the samples nor their order, so any value is accepted.
                if chunk_size != 40 or struct.unpack_from("<H", payload, 16)[0] != 22:
                    raise ValueError(f"{path}: invalid extensible fmt chunk")
                if payload[24:40] == _PCM_SUBFORMAT:
                    if struct.unpack_from("<H", payload, 18)[0] != bits_per_sample:
                        raise ValueError(f"{path}: valid bits differ from the sample size")
                    format_tag = _WAVE_FORMAT_PCM
            elif format_tag == _WAVE_FORMAT_PCM and chunk_size not in (16, 18):
                raise ValueError(f"{path}: invalid fmt chunk size {chunk_size}")
            if format_tag != _WAVE_FORMAT_PCM or channels not in (1, 2) or bits_per_sample != 16:
                raise ValueError(f"{path}: expected uncompressed mono or stereo PCM16")
            if sample_rate != _SAMPLE_RATE:
                raise ValueError(f"{path}: expected {_SAMPLE_RATE} Hz")
            if chunk_size == 18 and struct.unpack_from("<H", payload, 16)[0] != 0:
                raise ValueError(f"{path}: non-zero cbSize in PCM fmt chunk")
            expected_block_align = channels * 2
            if block_align != expected_block_align:
                raise ValueError(
                    f"{path}: inconsistent fmt block_align {block_align} (expected {expected_block_align})"
                )
            expected_byte_rate = sample_rate * expected_block_align
            if byte_rate != expected_byte_rate:
                raise ValueError(
                    f"{path}: inconsistent fmt byte_rate {byte_rate} (expected {expected_byte_rate})"
                )
            fmt = (channels, block_align)
        elif chunk_id == b"data":
            if fmt is None:
                raise ValueError(f"{path}: data chunk appeared before fmt chunk")
            if data is not None:
                raise ValueError(f"{path}: duplicate data chunk")
            data = payload
        elif chunk_id == b"fact":
            if fact_samples is not None:
                raise ValueError(f"{path}: duplicate fact chunk")
            if chunk_size < 4:
                raise ValueError(
                    f"{path}: truncated fact chunk (declares {chunk_size} bytes, need 4)"
                )
            (fact_samples,) = struct.unpack_from("<I", payload, 0)

    if fmt is None:
        raise ValueError(f"{path}: missing fmt chunk")
    if data is None:
        raise ValueError(f"{path}: missing data chunk")
    channels, block_align = fmt
    if len(data) % block_align != 0:
        raise ValueError(
            f"{path}: incomplete PCM16 frame (data length {len(data)} not divisible by block_align {block_align})"
        )
    frames = len(data) // block_align
    if frames == 0:
        raise ValueError(f"{path}: empty WAV data chunk (0 samples)")
    if fact_samples is not None and fact_samples != frames:
        raise ValueError(
            f"{path}: fact chunk declares {fact_samples} frames, data chunk has {frames}"
        )

    samples = array("h")
    samples.frombytes(data)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples, channels


def read_pcm16(path: Path | str) -> torch.Tensor:
    samples, channels = _read_pcm16_samples(path)
    frames = len(samples) // channels
    if frames > _MAX_FRAMES:
        raise ValueError(f"{path}: expected at most {_MAX_FRAMES} frames, got {frames}")
    return torch.tensor(samples, dtype=torch.float32).reshape(frames, channels).T / 32768


def score(reference: Path | str, prediction: Path | str) -> torch.Tensor:
    return zimtohrli(preds=read_pcm16(prediction), target=read_pcm16(reference), fs=_SAMPLE_RATE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("prediction", type=Path)
    args = parser.parse_args()
    distances = score(args.reference, args.prediction)
    print("Channel distances", distances.tolist())
    print("Channel mean", distances.mean().item())


if __name__ == "__main__":
    main()
