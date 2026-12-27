"""Choose freely licensed FSD50K clips, cut one excerpt from each and pass it through real codecs.

    fsd50k.py NEW_DIR   fetch the evaluation split from Zenodo and write the excerpts and credits.csv
    fsd50k.py fake DIR  write a small archive in the same form, with clips that we must refuse
    fsd50k.py check     planted checks of the licence filter, the selection, the cut and the codecs

We take at most one clip per Freesound uploader, and only CC0 or CC BY clips. This script scores nothing.
"""

import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import urllib.request
import wave
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from scipy.signal import fftconvolve, resample_poly
from stage import CONTEXT, excerpt_start

# https://zenodo.org/records/4060432, version 1.0: size and MD5 as the record lists them.
RECORD = "https://zenodo.org/records/4060432/files/{}?download=1"
FILES = {
    "FSD50K.metadata.zip": (6_700_838, "b9ea0c829a411c1d42adb9da539ed237"),
    "FSD50K.eval_audio.z01": (3_221_225_472, "3090670eaeecc013ca1ff84fe4442aeb"),
    "FSD50K.eval_audio.zip": (3_037_675_767, "6fa47636c3a3ad5c7dfeba99f2637982"),
}
# Every other licence is refused. Exact strings, so a new spelling is refused as well.
LICENCES = {
    "http://creativecommons.org/publicdomain/zero/1.0/": "CC0 1.0",
    "http://creativecommons.org/licenses/by/3.0/": "CC BY 3.0",
}
# The companion verifier has already scored these clips:
# https://github.com/turian/verifyzimtohrli/blob/main/fixtures/fsd50k/subset.json
SCORED_BEFORE = frozenset("""
19437 38117 55082 55438 62476 90795 149395 163381 165235 171765 172361 174640 182509 185057 186374 193328
214989 218462 231959 245943 257435 325019 325942 328817 329859 330901 333632 338046 340470 340867 371544
424817
""".split())
ORDER = "real-audio-fsd50k-v1:"
TUNING, HELD_OUT = 60, 400
RATE, SAMPLES = 48000, 96000
CODECS = {
    "MP3 64 kbps": ("mp3", "libmp3lame", "64k"),
    "AAC 48 kbps": ("m4a", "aac", "48k"),
    "Opus 24 kbps": ("opus", "libopus", "24k"),
}
# Freesound levels vary widely and an Adam step has a fixed size, so we play every excerpt at one level.
LEVEL, PEAK, QUIET = 10 ** (-23 / 20), 10 ** (-1 / 20), 10 ** (-60 / 20)
# The dataset has its own licence and authors, beside those of each clip.
DATASET = """FSD50K 1.0 by Eduardo Fonseca, Xavier Favory, Jordi Pons, Frederic Font and Xavier Serra
Source: https://doi.org/10.5281/zenodo.4060432
Licence: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
Paper: FSD50K: An Open Dataset of Human-Labeled Sound Events, https://arxiv.org/abs/2010.00475
Changes: we selected the clips in credits.csv, which gives the author, licence and changes of each.
The authors do not endorse this work.
"""
CHANGES = "converted to 48 kHz, scaled, cut to an excerpt, then degraded and altered by gradient descent"


class Refused(ValueError):
    """The clip does not fit the protocol. We take the uploader's next clip."""


def order(text):
    return hashlib.sha256((ORDER + text).encode()).hexdigest()


def eligible(info):
    """List (uploader, clip ids) in hash order. Drop clips under any other licence before opening audio."""
    clips = defaultdict(list)
    for clip, row in info.items():
        if row["license"] in LICENCES:
            clips[row["uploader"]].append(clip)
    # Drop the uploaders of clips that we have scored before.
    return [(name, sorted(clips[name], key=order)) for name in sorted(clips, key=order) if not SCORED_BEFORE & set(clips[name])]


def credit(clip, row, split):
    """Return the attribution that CC BY asks for. We record the same for CC0."""
    if row["license"] not in LICENCES:
        raise ValueError(f"clip {clip} is neither CC0 nor CC BY")
    if not (clip.isdigit() and row["title"].strip() and row["uploader"].strip()):
        raise ValueError(f"clip {clip} cannot be credited")
    return {"clip": clip, "split": split, "title": row["title"], "uploader": row["uploader"], "licence": LICENCES[row["license"]],
            "licence link": row["license"], "source": f"https://freesound.org/s/{clip}/", "changes": CHANGES}


def read_clip(raw):
    with wave.open(io.BytesIO(raw)) as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 44100):
            raise ValueError("expected mono PCM16 at 44.1 kHz")
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2") / 2.0**15


def through_codec(x, codec):
    """Encode and decode a whole mono clip. The container stores the codec's delay, so ffmpeg removes it."""
    suffix, encoder, rate = CODECS[codec]
    raw = ["-f", "f32le", "-ar", str(RATE), "-ac", "1"]
    with tempfile.TemporaryDirectory() as tmp:
        coded = str(Path(tmp) / f"clip.{suffix}")
        ffmpeg = [get_ffmpeg_exe(), "-nostdin", "-v", "error", "-threads", "1"]
        encode = [*ffmpeg, *raw, "-i", "pipe:0", "-c:a", encoder, "-b:a", rate, coded]
        subprocess.run(encode, input=x.astype("<f4").tobytes(), check=True)
        out = subprocess.run([*ffmpeg, "-i", coded, *raw, "pipe:1"], check=True, capture_output=True).stdout
    return np.frombuffer(out, "<f4")


def lag(x, y, reach=2400):
    """Return the shift in samples at which x best matches y."""
    size = 2 * len(x)
    match = np.fft.irfft(np.fft.rfft(x, size) * np.conj(np.fft.rfft(y, size)), size)
    return int(np.argmax(np.r_[match[-reach:], match[: reach + 1]])) - reach


def prepare(raw):
    """Return one clip's context, excerpt and codec versions at a common level."""
    samples = read_clip(raw)
    digest = hashlib.sha256(samples.astype("<f8").tobytes()).hexdigest()
    x = resample_poly(samples, 160, 147)
    if len(x) < CONTEXT + SAMPLES:
        raise Refused("too short")
    if not x.any():
        raise Refused("silent")
    try:
        start = excerpt_start(x, digest, SAMPLES, 0)
    except ValueError:
        raise Refused("silent") from None
    excerpt = slice(start, start + SAMPLES)
    rms = np.sqrt(np.mean(x[excerpt] ** 2))
    if rms < QUIET:
        raise Refused("quieter than -60 dBFS")
    x = (x * min(LEVEL / rms, PEAK / np.abs(x).max())).astype(np.float32)
    versions = {}
    for codec in CODECS:
        coded = through_codec(x, codec)
        if len(coded) < excerpt.stop:
            raise Refused(f"{codec} shortened the clip")
        versions[codec] = np.clip(coded[excerpt], -1, 1)
        if np.array_equal(versions[codec], x[excerpt]):
            raise Refused(f"{codec} changed nothing")
    return {"digest": digest, "context": x[start - CONTEXT : start], "target": x[excerpt], "processed": versions}


def fetch(name, folder, tries=3):
    """Download one file of the record and check its size and MD5. Start again after a lost connection."""
    size, md5 = FILES[name]
    seen, total = hashlib.md5(usedforsecurity=False), 0
    try:
        with urllib.request.urlopen(RECORD.format(name), timeout=120) as source, (folder / name).open("wb") as out:
            while block := source.read(1 << 22):
                out.write(block)
                seen.update(block)
                total += len(block)
    except OSError:
        if tries == 1:
            raise
        return fetch(name, folder, tries - 1)
    if (total, seen.hexdigest()) != (size, md5):
        raise ValueError(f"{name} differs from the Zenodo record")


def download(folder):
    with ThreadPoolExecutor(len(FILES)) as pool:
        list(pool.map(lambda name: fetch(name, folder), FILES))


def stage(output, fill=download, tuning=TUNING, held_out=HELD_OUT):
    """Fill a folder with the archive, then walk uploaders in hash order until both sets are full."""
    output.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        fill(folder)
        with zipfile.ZipFile(folder / "FSD50K.metadata.zip") as archive:
            info = json.loads(archive.read("FSD50K.metadata/eval_clips_info_FSD50K.json"))
        # The record's README asks for this step, because the audio is a split archive.
        subprocess.run(["zip", "-q", "-s", "0", "FSD50K.eval_audio.zip", "--out", "whole.zip"], cwd=folder, check=True)
        people = eligible(info)
        index, credits, refused, digests = [], [], Counter(), set()

        def first_fit(person):
            reasons = []
            for clip in person[1]:
                with zipfile.ZipFile(folder / "whole.zip") as archive:
                    raw = archive.read(f"FSD50K.eval_audio/{clip}.wav")
                try:
                    return clip, prepare(raw), reasons
                except Refused as reason:
                    reasons.append(str(reason))
            return None, None, reasons

        wanted = tuning + held_out
        with ThreadPoolExecutor(8) as pool:
            for begin in range(0, len(people), 32):
                for clip, parts, reasons in pool.map(first_fit, people[begin : begin + 32]):
                    if len(index) == wanted:
                        break
                    refused.update(reasons)
                    if clip is None:
                        continue
                    if parts["digest"] in digests:
                        refused["repeats another clip"] += 1
                        continue
                    digests.add(parts["digest"])
                    split = "tuning" if len(index) < tuning else "held out"
                    credits.append(credit(clip, info[clip], split))
                    np.savez(output / f"{clip}.npz", context=parts["context"], target=parts["target"], **parts["processed"])
                    index.append({"clip": clip, "digest": parts["digest"], "tuning": split == "tuning", "processed": list(CODECS),
                                  "file": hashlib.sha256((output / f"{clip}.npz").read_bytes()).hexdigest(),
                                  "lag": {k: lag(v, parts["target"]) for k, v in parts["processed"].items()}})
                print(f"{len(index)}/{wanted} clips", flush=True)
                if len(index) == wanted:
                    break
    if len(index) != wanted:
        raise ValueError(f"only {len(index)} of {wanted} clips fit")
    with (output / "credits.csv").open("w", newline="") as out:
        rows = csv.DictWriter(out, credits[0])
        rows.writeheader()
        rows.writerows(credits)
    (output / "dataset-credit.txt").write_text(DATASET)
    text = json.dumps(index)
    (output / "index.json").write_text(text)
    print(json.dumps({
        "clips": len(index), "eligible uploaders": len(people), "refused": refused,
        "licences": Counter(c["licence"] for c in credits), "index SHA-256": hashlib.sha256(text.encode()).hexdigest(),
        "clips whose best match is not at lag 0": {k: sum(c["lag"][k] != 0 for c in index) for k in CODECS},
    }), flush=True)


def fake(folder, people=14):
    """Write synthetic clips in FSD50K's form: a metadata file and an audio archive split in parts."""
    rng = np.random.default_rng(7)
    zero, by = LICENCES
    info, sounds = {}, {}

    def add(clip, uploader, licence, seconds=3.2, gain=0.3, sound=None):
        t = np.arange(int(44100 * seconds)) / 44100
        if sound is None:
            pitch = 110 * 2 ** rng.uniform(0, 3)
            tones = sum(np.sin(2 * np.pi * pitch * k * t + rng.uniform(0, 6)) / k for k in range(1, 9))
            noise = np.convolve(rng.standard_normal(len(t)), np.ones(4) / 4, "same")
            sound = (tones / 4 + noise * rng.uniform(0.05, 1)) * (0.55 + 0.45 * np.sin(2 * np.pi * rng.uniform(1, 6) * t))
            sound = np.round(sound / np.abs(sound).max() * gain * 32767).astype("<i2")
        info[clip] = {"title": f"clip, {clip}", "description": "", "tags": [], "license": licence, "uploader": uploader}
        sounds[clip] = sound
        return sound

    for k in range(people):
        add(str(100 + k), f"person {k}", (zero, by)[k % 2], gain=10 ** rng.uniform(-2, 0))
    first = add("200", "person 0", by)  # a second clip by one uploader
    add("300", "noncommercial", "http://creativecommons.org/licenses/by-nc/3.0/")
    add("301", "sampling", "http://creativecommons.org/licenses/sampling+/1.0/")
    add("302", "short", zero, seconds=2.4)
    add("303", "silent", zero, sound=np.zeros(3 * 44100, "<i2"))
    add("304", "quiet", zero, gain=2e-4)
    add("305", "copies 1", zero, sound=first)
    add("306", "copies 2", zero, sound=first)
    with zipfile.ZipFile(folder / "FSD50K.metadata.zip", "w") as archive:
        archive.writestr("FSD50K.metadata/eval_clips_info_FSD50K.json", json.dumps(info))
    audio = folder / "FSD50K.eval_audio"
    audio.mkdir()
    for clip, sound in sounds.items():
        with wave.open(str(audio / f"{clip}.wav"), "wb") as wav:
            wav.setparams((1, 2, 44100, 0, "NONE", ""))
            wav.writeframes(sound.tobytes())
    subprocess.run(["zip", "-q", "-r", "-s", "1m", "FSD50K.eval_audio.zip", "FSD50K.eval_audio"], cwd=folder, check=True)
    assert (folder / "FSD50K.eval_audio.z01").exists(), "the fake archive must be split too"


def check():
    zero, by = LICENCES
    # The licence filter must refuse everything else, before audio is read and again when we write the credit.
    others = [f"http://creativecommons.org/licenses/{k}/3.0/" for k in ("by-nc", "by-nd", "by-sa", "by-nc-sa")]
    others += ["http://creativecommons.org/licenses/sampling+/1.0/", by.rstrip("/"), "", "CC BY"]
    info = {str(k): {"title": "t", "uploader": f"u{k}", "license": v} for k, v in enumerate((zero, by, *others))}
    assert {c for _, clips in eligible(info) for c in clips} == {"0", "1"}
    known = next(iter(SCORED_BEFORE))
    assert not eligible({k: {"title": "t", "uploader": "u", "license": zero} for k in (known, "5")})
    for bad in (*({"title": "t", "uploader": "u", "license": v} for v in others), {"title": " ", "uploader": "u", "license": by}):
        try:
            credit("5", bad, "tuning")
        except ValueError:
            continue
        raise AssertionError(f"credited {bad}")
    assert len(SCORED_BEFORE) == 32 and all(re.fullmatch(r"\d+", c) for c in SCORED_BEFORE)

    # A planted shift must be found, and no codec may leave one.
    rng = np.random.default_rng(1)
    noise = np.convolve(rng.standard_normal(3 * RATE), np.ones(6) / 6, "same").astype(np.float32) * 0.1
    assert [lag(np.roll(noise, k), noise) for k in (0, 1, -7, 1105)] == [0, 1, -7, 1105]
    for codec in CODECS:
        coded = through_codec(noise, codec)
        assert len(coded) >= len(noise), (codec, len(coded))
        coded = coded[: len(noise)]
        error = 10 * np.log10(np.sum(noise**2) / np.sum((coded - noise) ** 2))
        assert lag(coded, noise) == 0 and 0 < error < 60, (codec, lag(coded, noise), error)
        print(f"{codec}: lag 0, SNR {error:.1f} dB on synthetic noise", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "clips"
        stage(output, fake, tuning=3, held_out=11)
        index = json.loads((output / "index.json").read_text())
        credits = list(csv.DictReader((output / "credits.csv").open(newline="")))
        assert len({c["uploader"] for c in credits}) == len(index) == 14 and [c["clip"] for c in credits] == [c["clip"] for c in index]
        assert not {c["clip"] for c in credits} & {"300", "301", "302", "303", "304"}
        assert len({"305", "306", "200"} & {c["clip"] for c in credits}) == 1, "one recording was used twice"
        assert [c["tuning"] for c in index] == [True] * 3 + [False] * 11
        assert "Fonseca" in (output / "dataset-credit.txt").read_text()
        source = Path(tmp) / "source"
        source.mkdir()
        fake(source)
        for c in index:
            # Allow the two samples by which a codec's best match can move. A late cut moves it further.
            assert max(map(abs, c["lag"].values())) <= 2, c["lag"]
            whole = resample_poly(read_clip((source / "FSD50K.eval_audio" / f"{c['clip']}.wav").read_bytes()), 160, 147)
            with np.load(output / f"{c['clip']}.npz") as parts:
                # The context and the excerpt must be one unbroken piece of the scaled clip.
                piece = np.r_[parts["context"], parts["target"]].astype(float)
                begin = int(np.argmax(fftconvolve(whole, piece[::-1], "valid")))
                match = whole[begin : begin + len(piece)]
                assert np.abs(piece - match * (piece @ match) / (match @ match)).max() < 1e-6, "the context is from another place"
            with np.load(output / f"{c['clip']}.npz") as parts:
                assert parts["context"].shape == (CONTEXT,) and all(parts[k].shape == (SAMPLES,) for k in ("target", *CODECS))
                rms, peak = np.sqrt(np.mean(parts["target"].astype(float) ** 2)), np.abs(parts["target"]).max()
                assert rms <= LEVEL * 1.001 and peak <= PEAK * 1.001 and (rms > LEVEL * 0.999 or peak > PEAK * 0.5), (rms, peak)
        try:
            stage(Path(tmp) / "more", fake, tuning=3, held_out=12)
        except ValueError as error:
            assert "only 14 of 15" in str(error)
        else:
            raise AssertionError("filled a set from refused clips")
    print("selection checks pass", flush=True)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["check"]:
            check()
        case ["fake", folder]:
            fake(Path(folder))
        case [output]:
            stage(Path(output).absolute())
        case _:
            sys.exit(__doc__)
