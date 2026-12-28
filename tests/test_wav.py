"""Fail-closed RIFF/WAVE container checks for examples/score_wav.py."""

import errno
import io
import os
import runpy
import stat
import struct
import sys
import wave
from array import array
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

import examples.score_wav as score_wav_module
from examples.score_wav import read_pcm16, score
from torchzimtohrli.functional import zimtohrli


def _chunk(chunk_id: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if len(payload) % 2 == 1 else b""
    return chunk_id + struct.pack("<I", len(payload)) + payload + pad


def _pcm16_bytes(samples: list[int]) -> bytes:
    buf = array("h", samples)
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes()


def _build_wav(
    data: bytes,
    *,
    channels: int = 2,
    sample_rate: int = 48_000,
    format_tag: int = 1,
    bits_per_sample: int = 16,
    block_align: int | None = None,
    byte_rate: int | None = None,
    fmt_extra: bytes = b"",
    extra_before: tuple[tuple[bytes, bytes], ...] = (),
    extra_after: tuple[tuple[bytes, bytes], ...] = (),
    fact_samples: int | None = None,
) -> bytes:
    bytes_per_sample = bits_per_sample // 8
    if block_align is None:
        block_align = channels * bytes_per_sample
    if byte_rate is None:
        byte_rate = sample_rate * block_align
    fmt_payload = (
        struct.pack(
            "<HHIIHH",
            format_tag,
            channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
        )
        + fmt_extra
    )
    body = bytearray()
    for chunk_id, payload in extra_before:
        body.extend(_chunk(chunk_id, payload))
    body.extend(_chunk(b"fmt ", fmt_payload))
    if fact_samples is not None:
        body.extend(_chunk(b"fact", struct.pack("<I", fact_samples)))
    body.extend(_chunk(b"data", data))
    for chunk_id, payload in extra_after:
        body.extend(_chunk(chunk_id, payload))
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + bytes(body)


def _unprotected_wave_read_pcm16(path: Path) -> torch.Tensor:
    """Historical stdlib wave.open loader kept only as a planted-mistake control."""
    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        frames = source.getnframes()
        if source.getframerate() != 48_000:
            raise ValueError(f"{path}: expected 48000 Hz")
        if channels not in (1, 2) or source.getsampwidth() != 2 or source.getcomptype() != "NONE":
            raise ValueError(f"{path}: expected uncompressed mono or stereo PCM16")
        if not 1 <= frames <= 816_000:
            raise ValueError(f"{path}: expected 1 to 816000 frames")
        data = source.readframes(frames + 1)
    if len(data) != frames * channels * 2:
        raise ValueError(f"{path}: truncated WAV data or incomplete PCM16 frame")
    samples = array("h", data)
    if sys.byteorder != "little":
        samples.byteswap()
    return torch.tensor(samples, dtype=torch.float32).reshape(frames, channels).T / 32768


def write(path: Path, rate: int, left: int, tail: bytes = b"") -> None:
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


def test_clean_mono_stereo_ancillary_chunks_and_fact_round_trip(tmp_path):
    mono_samples = [-32768, -1234, 0, 1234, 32767]
    mono_path = tmp_path / "mono.wav"
    mono_path.write_bytes(_build_wav(_pcm16_bytes(mono_samples), channels=1))
    mono = read_pcm16(mono_path)
    assert mono.dtype == torch.float32
    assert mono.shape == (1, 5)
    assert mono.tolist() == [[sample / 32768 for sample in mono_samples]]

    # Stereo PCM16 with odd-sized ancillary chunks (valid 0x00 RIFF pad bytes),
    # 18-byte PCM fmt chunk (cbSize=0), and matching fact chunk.
    stereo_interleaved = [-32768, 32767, 1000, -1000, 0, 1, -1, 2048]
    stereo_path = tmp_path / "stereo_padded.wav"
    stereo_path.write_bytes(
        _build_wav(
            _pcm16_bytes(stereo_interleaved),
            channels=2,
            fmt_extra=b"\x00\x00",
            extra_before=((b"JUNK", b"odd"),),
            extra_after=((b"PAD ", b"xyz"),),
            fact_samples=4,
        )
    )
    stereo = read_pcm16(str(stereo_path))
    assert stereo.dtype == torch.float32
    assert stereo.shape == (2, 4)
    assert stereo.tolist() == [
        [sample / 32768 for sample in (-32768, 1000, 0, -1)],
        [sample / 32768 for sample in (32767, -1000, 1, 2048)],
    ]

    stdout = io.StringIO()
    with (
        patch.object(sys, "argv", ["score_wav.py", str(stereo_path), str(stereo_path)]),
        redirect_stdout(stdout),
    ):
        score_wav_module.main()
    assert "Channel distances" in stdout.getvalue()
    assert "Channel mean" in stdout.getvalue()


def _extensible(*, size=22, valid_bits=16, mask=3, subformat=1) -> bytes:
    guid = struct.pack("<I", subformat) + bytes.fromhex("00001000800000aa00389b71")
    return struct.pack("<HHI", size, valid_bits, mask) + guid


def test_extensible_pcm16_matches_plain_pcm16_and_other_variants_are_rejected(tmp_path):
    data = _pcm16_bytes([-32768, 32767, 1000, -1000])
    path = tmp_path / "input.wav"
    for channels, mask in ((1, 4), (1, 0), (2, 3), (2, 0), (2, 0x3F), (2, 4)):
        path.write_bytes(_build_wav(data, channels=channels))
        plain = read_pcm16(path)
        path.write_bytes(
            _build_wav(data, channels=channels, format_tag=0xFFFE, fmt_extra=_extensible(mask=mask))
        )
        assert torch.equal(read_pcm16(path), plain)
    for extra, message in (
        (_extensible(subformat=3), "expected uncompressed mono or stereo PCM16"),
        (_extensible()[:-1] + b"\x00", "expected uncompressed mono or stereo PCM16"),
        (_extensible(valid_bits=12), "valid bits differ"),
        (_extensible(valid_bits=24), "valid bits differ"),
        (_extensible(size=0), "invalid extensible fmt chunk"),
        (_extensible(size=24), "invalid extensible fmt chunk"),
        (b"", "invalid extensible fmt chunk"),
        (_extensible() + b"\x00\x00", "invalid extensible fmt chunk"),
    ):
        path.write_bytes(_build_wav(data, format_tag=0xFFFE, fmt_extra=extra))
        with pytest.raises(ValueError, match=message):
            read_pcm16(path)
    # An extensible header must pass the same checks as a plain one.
    for fields, message in (
        ({"sample_rate": 44_100}, "expected 48000 Hz"),
        ({"channels": 4}, "expected uncompressed mono or stereo PCM16"),
        ({"block_align": 2, "byte_rate": 192_000}, "inconsistent fmt block_align"),
        ({"byte_rate": 12_345}, "inconsistent fmt byte_rate"),
    ):
        path.write_bytes(_build_wav(data, format_tag=0xFFFE, fmt_extra=_extensible(), **fields))
        with pytest.raises(ValueError, match=message):
            read_pcm16(path)


def test_zero_frame_wav_is_rejected_but_one_silent_frame_scores(tmp_path):
    empty, silent = tmp_path / "empty.wav", tmp_path / "silent.wav"
    for path, frames in ((empty, 0), (silent, 1)):
        with wave.open(str(path), "wb") as target:
            target.setparams((1, 2, 48_000, 0, "NONE", "not compressed"))
            target.writeframes(bytes(2 * frames))

    with pytest.raises(ValueError, match="empty WAV data chunk"):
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


def test_malformed_and_unsupported_riff_containers_fail_closed(tmp_path):
    valid = _build_wav(_pcm16_bytes([1000, -1000, 2000, -2000]), channels=2)
    data_pos = valid.index(b"data")

    riff_sentinel = bytearray(valid)
    riff_sentinel[4:8] = struct.pack("<I", 0xFFFFFFFF)

    data_sentinel = bytearray(valid)
    data_sentinel[data_pos + 4 : data_pos + 8] = struct.pack("<I", 0xFFFFFFFF)

    truncated_data = bytearray(valid)
    truncated_data[data_pos + 4 : data_pos + 8] = struct.pack("<I", 192_000)

    truncated_chunk_body = (
        _chunk(b"fmt ", struct.pack("<HHIIHH", 1, 1, 48_000, 96_000, 2, 16))
        + _chunk(b"data", _pcm16_bytes([1, 2]))
        + b"JUNK"
    )
    truncated_chunk_header = (
        b"RIFF" + struct.pack("<I", 4 + len(truncated_chunk_body)) + b"WAVE" + truncated_chunk_body
    )

    # A chunk header is eight bytes long.
    seven_bytes_left = valid + b"JUNK" + bytes(3)
    seven_bytes_left = seven_bytes_left[:4] + struct.pack("<I", len(seven_bytes_left) - 8) + seven_bytes_left[8:]

    nonzero_pad = bytearray(
        _build_wav(_pcm16_bytes([1, 2]), channels=1, extra_before=((b"JUNK", b"odd"),))
    )
    junk_pos = nonzero_pad.index(b"JUNK")
    nonzero_pad[junk_pos + 8 + 3] = 0x01

    missing_pad_body = (
        _chunk(b"fmt ", struct.pack("<HHIIHH", 1, 1, 48_000, 96_000, 2, 16))
        + _chunk(b"data", _pcm16_bytes([1, 2]))
        + b"PAD "
        + struct.pack("<I", 3)
        + b"xyz"
    )
    missing_pad = b"RIFF" + struct.pack("<I", 4 + len(missing_pad_body)) + b"WAVE" + missing_pad_body

    data_before_fmt_body = _chunk(b"data", _pcm16_bytes([1, 2])) + _chunk(
        b"fmt ", struct.pack("<HHIIHH", 1, 1, 48_000, 96_000, 2, 16)
    )
    data_before_fmt = (
        b"RIFF" + struct.pack("<I", 4 + len(data_before_fmt_body)) + b"WAVE" + data_before_fmt_body
    )

    fmt_only_body = _chunk(b"fmt ", struct.pack("<HHIIHH", 1, 1, 48_000, 96_000, 2, 16))
    missing_data = b"RIFF" + struct.pack("<I", 4 + len(fmt_only_body)) + b"WAVE" + fmt_only_body

    missing_fmt = b"RIFF" + struct.pack("<I", 4) + b"WAVE"

    short_fmt_body = _chunk(b"fmt ", b"\x01\x00" * 7) + _chunk(b"data", _pcm16_bytes([1, 2]))
    short_fmt = b"RIFF" + struct.pack("<I", 4 + len(short_fmt_body)) + b"WAVE" + short_fmt_body

    truncated_fact_body = (
        _chunk(b"fmt ", struct.pack("<HHIIHH", 1, 1, 48_000, 96_000, 2, 16))
        + _chunk(b"fact", b"\x02\x00")
        + _chunk(b"data", _pcm16_bytes([1, 2]))
    )
    truncated_fact = (
        b"RIFF" + struct.pack("<I", 4 + len(truncated_fact_body)) + b"WAVE" + truncated_fact_body
    )

    duplicate_fmt = _build_wav(
        _pcm16_bytes([1, 2]),
        channels=1,
        extra_after=((b"fmt ", struct.pack("<HHIIHH", 1, 1, 48_000, 96_000, 2, 16)),),
    )

    conflicting_fmt_after_data = _build_wav(
        _pcm16_bytes([1, 2]),
        channels=1,
        extra_after=((b"fmt ", struct.pack("<HHIIHH", 1, 2, 48_000, 192_000, 4, 16)),),
    )

    duplicate_data = _build_wav(
        _pcm16_bytes([1, 2]),
        channels=1,
        extra_after=((b"data", _pcm16_bytes([3, 4])),),
    )

    duplicate_fact = _build_wav(
        _pcm16_bytes([1, 2]),
        channels=1,
        fact_samples=2,
        extra_after=((b"fact", struct.pack("<I", 2)),),
    )

    over_max_frames = _build_wav(bytes(816_001 * 2), channels=1)

    cases = [
        ("empty_0byte", b"", r"empty WAV file"),
        ("truncated_header", b"RIFF\x00\x00", r"truncated RIFF/WAVE header"),
        ("corrupt_riff_magic", b"NOPE" + valid[4:], r"invalid RIFF header"),
        ("corrupt_wave_header", valid[:8] + b"AVI " + valid[12:], r"invalid WAVE header"),
        ("riff_sentinel_u32max", bytes(riff_sentinel), r"0xFFFFFFFF sentinel"),
        ("data_sentinel_u32max", bytes(data_sentinel), r"0xFFFFFFFF sentinel"),
        ("trailing_garbage", valid + b"TRAILING", r"RIFF size mismatch"),
        ("empty_chunk_after_riff_size", valid + _chunk(b"JUNK", b""), r"RIFF size mismatch"),
        ("truncated_file_outer", valid[:-2], r"RIFF size mismatch"),
        ("truncated_chunk_header", truncated_chunk_header, r"truncated chunk header"),
        ("seven_bytes_left", seven_bytes_left, r"truncated chunk header"),
        ("truncated_data", bytes(truncated_data), r"truncated data chunk"),
        ("missing_fmt", missing_fmt, r"missing fmt chunk"),
        ("missing_data", missing_data, r"missing data chunk"),
        ("data_before_fmt", data_before_fmt, r"data chunk appeared before fmt"),
        ("duplicate_fmt", duplicate_fmt, r"duplicate fmt chunk"),
        ("conflicting_fmt_after_data", conflicting_fmt_after_data, r"duplicate fmt chunk"),
        ("duplicate_data", duplicate_data, r"duplicate data chunk"),
        ("duplicate_fact", duplicate_fact, r"duplicate fact chunk"),
        ("truncated_fact", truncated_fact, r"truncated fact chunk"),
        ("nonzero_pad_byte", bytes(nonzero_pad), r"non-zero RIFF pad byte"),
        ("missing_pad_byte", missing_pad, r"missing RIFF pad byte"),
        ("short_fmt", short_fmt, r"invalid fmt chunk size 14"),
        ("long_fmt_20", _build_wav(_pcm16_bytes([0, 0]), channels=1, fmt_extra=b"\x00" * 4), r"invalid fmt chunk size 20"),
        ("plain_fmt_40", _build_wav(_pcm16_bytes([0, 0]), channels=1, fmt_extra=_extensible()), r"invalid fmt chunk size 40"),
        ("nonzero_cbsize", _build_wav(_pcm16_bytes([0, 0]), channels=1, fmt_extra=b"\x02\x00"), r"non-zero cbSize"),
        ("unsupported_float32", _build_wav(b"\x00" * 8, channels=1, format_tag=3, bits_per_sample=32), r"expected uncompressed mono or stereo PCM16"),
        ("format_tag_3_with_16_bits", _build_wav(_pcm16_bytes([0, 0]), channels=1, format_tag=3), r"expected uncompressed mono or stereo PCM16"),
        ("unsupported_sr_44100", _build_wav(_pcm16_bytes([0, 0]), channels=1, sample_rate=44_100), r"expected 48000 Hz"),
        ("unsupported_ch_3", _build_wav(_pcm16_bytes([0, 0, 0]), channels=3), r"expected uncompressed mono or stereo PCM16"),
        ("unsupported_pcm24", _build_wav(b"\x00" * 6, channels=1, bits_per_sample=24), r"expected uncompressed mono or stereo PCM16"),
        ("inconsistent_block_align", _build_wav(_pcm16_bytes([0, 0]), channels=1, block_align=4, byte_rate=96_000), r"inconsistent fmt block_align"),
        ("inconsistent_byte_rate", _build_wav(_pcm16_bytes([0, 0]), channels=1, byte_rate=12_345), r"inconsistent fmt byte_rate"),
        ("odd_bytes_pcm16", _build_wav(b"\x01\x02\x03\x04\x05", channels=2), r"incomplete PCM16 frame"),
        ("even_partial_frame_stereo", _build_wav(b"\x00" * 6, channels=2), r"incomplete PCM16 frame"),
        ("header_only_0samples", _build_wav(b"", channels=2), r"empty WAV data chunk"),
        ("over_max_frames", over_max_frames, r"expected at most 816000 frames, got 816001"),
        ("fact_mismatch", _build_wav(_pcm16_bytes([0, 0]), channels=1, fact_samples=99), r"fact chunk declares 99 frames"),
        ("fact_too_low", _build_wav(_pcm16_bytes([0, 0]), channels=1, fact_samples=1), r"fact chunk declares 1 frames"),
    ]

    valid_path = tmp_path / "valid.wav"
    valid_path.write_bytes(valid)

    for name, payload, pattern in cases:
        bad_path = tmp_path / f"{name}.wav"
        bad_path.write_bytes(payload)
        with pytest.raises(ValueError, match=pattern):
            read_pcm16(bad_path)

    longest_path = tmp_path / "longest.wav"
    longest_path.write_bytes(_build_wav(bytes(816_000 * 2), channels=1))
    assert read_pcm16(longest_path).shape[-1] == 816_000

    # Exercise the CLI __main__ entrypoint on a corrupt witness without spawning a subprocess.
    sentinel_path = tmp_path / "riff_sentinel_u32max.wav"
    script_path = Path(score_wav_module.__file__).resolve()
    with (
        patch.object(sys, "argv", [str(script_path), str(valid_path), str(sentinel_path)]),
        pytest.raises(ValueError, match=r"0xFFFFFFFF sentinel"),
    ):
        runpy.run_path(str(script_path), run_name="__main__")


def test_non_regular_and_symlinked_wav_inputs_fail_closed(tmp_path, monkeypatch):
    valid_path = tmp_path / "valid.wav"
    valid_path.write_bytes(_build_wav(_pcm16_bytes([1000, -1000] * 4), channels=2))

    # Non-regular path (directory) must fail closed.
    with pytest.raises(ValueError, match="regular WAV file"):
        read_pcm16(tmp_path)

    # The path can change between lstat and open. O_NOFOLLOW then raises ELOOP for a symlink.
    for code, error, message in (
        (errno.ELOOP, ValueError, "symlinked WAV input"),
        (errno.EISDIR, ValueError, "expected a regular WAV file"),
        (errno.EACCES, PermissionError, "refused by the test"),
    ):
        def refuse(_path, _flags, code=code):
            raise OSError(code, "refused by the test")

        with monkeypatch.context() as mp:
            mp.setattr(os, "open", refuse)
            with pytest.raises(error, match=message):
                read_pcm16(valid_path)

    # Real symlinked file and dangling symlink must fail closed.
    link_path = tmp_path / "link.wav"
    dangling_path = tmp_path / "dangling.wav"
    try:
        link_path.symlink_to(valid_path)
        dangling_path.symlink_to(tmp_path / "nonexistent.wav")
    except (OSError, NotImplementedError):
        if sys.platform == "win32":
            pytest.skip("symlinks require elevated privileges on Windows")
        raise

    for path in (link_path, dangling_path):
        with pytest.raises(ValueError, match="symlinked WAV input"):
            read_pcm16(path)


def _fake_stat(mode, size):
    return os.stat_result((mode, 0, 0, 1, 0, 0, size, 0, 0, 0))


def test_file_type_and_size_are_checked_before_and_after_opening(tmp_path, monkeypatch):
    path = tmp_path / "valid.wav"
    path.write_bytes(_build_wav(_pcm16_bytes([1000, -1000] * 4)))
    limit = score_wav_module._MAX_FILE_BYTES
    assert limit == 512 * 1024 * 1024
    fifo = _fake_stat(stat.S_IFIFO | 0o600, path.stat().st_size)
    large = _fake_stat(stat.S_IFREG | 0o600, limit + 1)
    too_large = f"WAV file size {limit + 1} exceeds maximum {limit}"

    def unexpected(*args, **kwargs):
        raise AssertionError("the reader went on after a failed check")

    for check, result, next_call, message in (
        ("lstat", fifo, "open", "expected a regular WAV file"),
        ("lstat", large, "open", too_large),
        ("fstat", fifo, "fdopen", "expected a regular WAV file"),
        ("fstat", large, "fdopen", too_large),
    ):
        close = MagicMock(wraps=os.close)
        with monkeypatch.context() as mp:
            mp.setattr(os, check, lambda _, result=result: result)
            mp.setattr(os, next_call, unexpected)
            mp.setattr(os, "close", close)
            with pytest.raises(ValueError, match=message):
                read_pcm16(path)
        assert close.call_count == (check == "fstat")


def test_read_stops_one_byte_past_the_limit_and_closes_the_file(tmp_path, monkeypatch):
    path = tmp_path / "input.wav"
    data = _build_wav(_pcm16_bytes([1000, -1000] * 4))
    size_check = _fake_stat(stat.S_IFREG | 0o600, len(data))
    fdopen = os.fdopen
    # The second file grew after both size checks.
    for content in (data, data + b"xyz"):
        path.write_bytes(content)
        streams, close = [], MagicMock(wraps=os.close)

        def observe(*args, **kwargs):
            streams.append(MagicMock(wraps=fdopen(*args, **kwargs)))
            streams[-1].__enter__.return_value = streams[-1]
            return streams[-1]

        with monkeypatch.context() as mp:
            mp.setattr(score_wav_module, "_MAX_FILE_BYTES", len(data))
            mp.setattr(os, "lstat", lambda _: size_check)
            mp.setattr(os, "fstat", lambda _: size_check)
            mp.setattr(os, "fdopen", observe)
            mp.setattr(os, "close", close)
            if content == data:
                assert score_wav_module._read_regular_bytes(path) == data
            else:
                with pytest.raises(ValueError, match=f"exceeds maximum {len(data)}"):
                    score_wav_module._read_regular_bytes(path)
        (stream,) = streams
        stream.read.assert_called_once_with(len(data) + 1)
        close.assert_called_once()


def test_planted_mistake_stdlib_wave_open_accepts_corrupt_containers(tmp_path):
    """Prove the RIFF/WAVE guard is load-bearing by showing wave.open accepts corrupt containers."""
    valid = _build_wav(_pcm16_bytes([1000, -1000] * 32), channels=2)

    riff_sentinel = bytearray(valid)
    riff_sentinel[4:8] = struct.pack("<I", 0xFFFFFFFF)

    nonzero_pad = bytearray(
        _build_wav(_pcm16_bytes([1000, -1000] * 32), channels=2, extra_before=((b"JUNK", b"odd"),))
    )
    junk_pos = nonzero_pad.index(b"JUNK")
    nonzero_pad[junk_pos + 8 + 3] = 0x01

    silently_accepted_by_wave = (
        ("riff_sentinel_u32max", bytes(riff_sentinel), r"0xFFFFFFFF sentinel"),
        ("trailing_garbage", valid + b"TRAILING", r"RIFF size mismatch"),
        (
            "duplicate_data",
            _build_wav(
                _pcm16_bytes([1000, -1000] * 32),
                channels=2,
                extra_after=((b"data", _pcm16_bytes([1, 2])),),
            ),
            r"duplicate data chunk",
        ),
        (
            "inconsistent_block_align",
            _build_wav(
                _pcm16_bytes([1000, -1000] * 32),
                channels=2,
                block_align=8,
                byte_rate=192_000,
            ),
            r"inconsistent fmt block_align",
        ),
        (
            "inconsistent_byte_rate",
            _build_wav(_pcm16_bytes([1000, -1000] * 32), channels=2, byte_rate=12_345),
            r"inconsistent fmt byte_rate",
        ),
        (
            "nonzero_cbsize",
            _build_wav(_pcm16_bytes([1000, -1000] * 32), channels=2, fmt_extra=b"\x02\x00"),
            r"non-zero cbSize",
        ),
        ("nonzero_pad_byte", bytes(nonzero_pad), r"non-zero RIFF pad byte"),
        (
            "fact_mismatch",
            _build_wav(_pcm16_bytes([1000, -1000] * 32), channels=2, fact_samples=99),
            r"fact chunk declares 99 frames",
        ),
    )

    valid_path = tmp_path / "valid.wav"
    valid_path.write_bytes(valid)
    expected = read_pcm16(valid_path)
    for name, payload, pattern in silently_accepted_by_wave:
        bad_path = tmp_path / f"{name}.wav"
        bad_path.write_bytes(payload)
        pcm = _unprotected_wave_read_pcm16(bad_path)
        # It reads each file as if it were valid. A second data chunk is lost without an error.
        assert torch.equal(pcm, expected), name
        assert zimtohrli(pcm, pcm).max().item() <= 1e-6
        with pytest.raises(ValueError, match=pattern):
            read_pcm16(bad_path)
