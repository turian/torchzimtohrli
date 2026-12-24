"""Run the real-audio gradient protocol on ODAQ recordings.

https://github.com/turian/torchzimtohrli/issues/426#issuecomment-8001067130

    study.py stage CLIPS          fetch and verify ODAQ, then keep only the excerpts we need
    study.py fake CLIPS           write synthetic excerpts in the same form
    study.py run CLIPS ROWS       tune, run the held-out originals once, and print averages
    study.py check                planted checks of the reader and the decision rules

CLIPS and ROWS stay private. Only the printed averages may be published.
"""

import hashlib
import io
import json
import math
import multiprocessing
import os
import random
import struct
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from descend import (
    ARMS,
    LEARNING_RATES,
    SAMPLES,
    SCORERS,
    STEPS,
    controls,
    damage,
    descend,
    orientation,
    outcome,
    synthetic,
)

REVISION = "64f2f2e7f8bc43a788d534a6c95a1372eacccf3b"
AUDIO = "2024-icassp/ODAQ_listening_test"
# A shift of 600 cents tested 600 cents further away reads twice the excerpt, plus the resampling filter.
HALF = SAMPLES + 64
ANCHORS = ("LP35.wav", "LP70.wav")
PAIRS, RESAMPLES = 20, 10_000
GUESS = ("pitch", "pitch 30", "pitch 600", "level", "level 2", "level 10")


def ratings(documents):
    """Return [vote count, sum] by trial and file, the form that the pinned digest covers."""
    scores = defaultdict(list)
    for document in documents:
        for trial in ET.fromstring(document).iterfind("trials/trial"):
            for result in trial.iterfind("testFile"):
                if result.attrib["fileName"] != "reference.wav":
                    scores[f"{trial.attrib['trialName']}/{result.attrib['fileName']}"].append(float(result.attrib["score"]))
    return {key: [len(values), sum(values)] for key, values in sorted(scores.items())}


def read_wav(raw):
    """Decode 48 kHz stereo PCM16, PCM24 or float32 to float64 [samples, 2]."""
    stream = io.BytesIO(raw)
    riff, _, wave = struct.unpack("<4sI4s", stream.read(12))
    chunks = {}
    while len(head := stream.read(8)) == 8:
        name, size = struct.unpack("<4sI", head)
        chunks[name] = stream.read(size + size % 2)[:size]
        if len(chunks[name]) != size:
            raise ValueError("truncated WAV")
    kind, channels, rate, _, _, bits = struct.unpack("<HHIIHH", chunks[b"fmt "][:16])
    if kind == 0xFFFE:
        kind = struct.unpack("<H", chunks[b"fmt "][24:26])[0]
    if (riff, wave, channels, rate) != (b"RIFF", b"WAVE", 2, 48000):
        raise ValueError("expected 48 kHz stereo WAV")
    data = chunks[b"data"]
    if (kind, bits) == (3, 32):
        values = np.frombuffer(data, "<f4").astype(np.float64)
    elif (kind, bits) == (1, 16):
        values = np.frombuffer(data, "<i2") / 2.0**15
    elif (kind, bits) == (1, 24):
        padded = np.zeros((len(data) // 3, 4), np.uint8)
        padded[:, 1:] = np.frombuffer(data, np.uint8).reshape(-1, 3)
        values = padded.view("<i4")[:, 0] / 2.0**31
    else:
        raise ValueError("unexpected WAV encoding")
    return values.reshape(-1, 2)


def excerpt_start(left, digest):
    """Pick a start from the hash, among those within 20 dB of the loudest excerpt and clear of both ends."""
    energy = np.concatenate(([0.0], np.cumsum(left**2)))
    starts = np.arange(HALF - SAMPLES // 2, len(left) - HALF - SAMPLES // 2 + 1)
    power = energy[starts + SAMPLES] - energy[starts]
    loud = starts[power >= power.max() / 100]
    if not power.max() > 0:
        raise ValueError("silent original")
    return int(loud[int(digest[:16], 16) % len(loud)])


def stage(output):
    from benchmarks import odaq_collection as hub

    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        groups = hub.download(REVISION, root)
        cohorts = [hub.Cohort(root, key, groups[key], SimpleNamespace(ratings=ratings)) for key in ("2024-icassp", "2024-aes")]
        votes = ratings(c.read(n) for c in cohorts for n in c.namelist() if n.endswith(".xml"))
        originals = defaultdict(list)
        for trial in sorted({key.split("/")[0] for key in votes}):
            originals[trial.split("_", 1)[1]].append(trial)
        clips = []
        for trials in originals.values():
            references = [read_wav((root / AUDIO / trial / "reference.wav").read_bytes()) for trial in trials]
            if not all(np.array_equal(r, references[0]) for r in references):
                raise ValueError("one original has different reference recordings")
            digest = hashlib.sha256(references[0].astype("<f8").tobytes()).hexdigest()
            left = references[0][:, 0]
            start = excerpt_start(left, digest)
            processed = {}
            for trial in trials:
                # Lowest quality means the lowest mean rating. Ties go to the first name.
                rated = {k: v for k, v in votes.items() if k.startswith(trial + "/") and k.split("/")[1] not in ANCHORS}
                assert len(rated) == 5 and {n for n, _ in rated.values()} == {42}, "expected five files with 42 votes each"
                worst = min(sorted(rated), key=lambda k: rated[k][1])
                full = read_wav((root / AUDIO / worst).read_bytes())
                if full.shape != references[0].shape:
                    raise ValueError("processed recording has another length")
                processed[f"ODAQ {trial.split('_')[0]}"] = torch.from_numpy(full[start : start + SAMPLES, 0].copy())
            middle = start + SAMPLES // 2
            clips.append({"digest": digest, "source": torch.from_numpy(left[middle - HALF : middle + HALF].copy()), "processed": processed})
    save(clips, output)


def save(clips, output):
    assert len({c["digest"] for c in clips}) == len(clips), "two originals share a recording"
    clips.sort(key=lambda c: c["digest"])
    for rank, clip in enumerate(clips):
        clip["tuning"] = rank < len(clips) // 4
    torch.save(clips, output)
    print(f"{len(clips)} originals, {len(clips) // 4} for tuning, {sum(len(c['processed']) for c in clips)} ODAQ versions", flush=True)


def fake(output):
    clips = []
    for seed in range(8):
        source = synthetic(10 + seed, 2 * HALF)
        middle = source[HALF - SAMPLES // 2 : HALF + SAMPLES // 2]
        kernel = torch.ones(1, 1, 9, dtype=torch.float64) / 9
        dull = torch.nn.functional.conv1d(middle[None, None], kernel, padding=4)[0, 0]
        processed = {"ODAQ LP": dull} | ({"ODAQ PE": 0.9 * dull} if seed % 2 else {})
        clips.append({"digest": hashlib.sha256(source.numpy().tobytes()).hexdigest(), "source": source, "processed": processed})
    save(clips, output)


def job(task):
    kind, clip, arm, rate, extra, steps = task
    seed = int(clip["digest"][16:28], 16)
    row = {"kind": kind, "original": clip["digest"], "arm": arm, "rate": rate}
    if kind == "orientation":
        draw = random.Random(f"{seed} {extra}")
        cents = draw.choice((-1, 1)) * math.exp(draw.uniform(math.log(10), math.log(600)))
        level = draw.uniform(1, 12)
        if clip["source"].abs().max() * 10 ** ((level + 10) / 20) > 1:
            level = -level
        return row | {"pair": extra, "right": orientation(arm, clip["source"], cents, level)}
    target = clip["source"][HALF - SAMPLES // 2 : HALF + SAMPLES // 2]
    start = (clip["processed"] | damage(target, seed))[extra]
    x, faults = descend(arm, start, target, rate, steps=steps)
    return row | {"damage": extra} | faults | outcome(x, start, target)


def tasks(clips, kind, arms, rates, steps, pairs=PAIRS):
    if kind == "orientation":
        return [(kind, c, arm, None, pair, steps) for c in clips for arm in arms for pair in range(pairs)]
    names = ("attenuation 6 dB", "noise 20 dB", "clipping 30%")
    return [(kind, c, arm, rate, d, steps) for c in clips for arm in arms for rate in rates[arm] for d in (*c["processed"], *names)]


def by_original(rows, value, part=None):
    """Average ODAQ versions first, then the four damage types, so each original counts once."""
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        real = r["damage"].startswith("ODAQ")
        if part is None or real == (part == "real"):
            cells[r["original"]]["ODAQ" if real else r["damage"]].append(r[value])
    return {o: float(np.mean([np.mean(v) for v in damages.values()])) for o, damages in sorted(cells.items())}


def interval(values):
    values = np.asarray(values, dtype=np.float64)
    picks = np.random.default_rng(426).integers(0, len(values), (RESAMPLES, len(values)))
    low, high = np.quantile(values[picks].mean(1), (0.025, 0.975))
    return float(values.mean()), float(low), float(high)


def difference(rows, arm, base, value, part=None):
    a, b = (by_original([r for r in rows if r["arm"] == name], value, part) for name in (arm, base))
    assert a.keys() == b.keys(), "arms cover different originals"
    return interval([a[o] - b[o] for o in a])


def choose(rows):
    means = {(arm, rate): np.mean(list(by_original([r for r in rows if (r["arm"], r["rate"]) == (arm, rate)], "snr gain dB").values()))
             for arm in ARMS for rate in LEARNING_RATES}
    return {arm: (max(LEARNING_RATES, key=lambda rate: means[arm, rate]),) for arm in ARMS}


def show(value):
    return "{:+.3f} [{:+.3f}, {:+.3f}]".format(*value)


def report(rows):
    """Print averages only, and return the options that the protocol lets us offer."""
    snr, band = "snr gain dB", "band error change dB"
    for arm in ARMS:
        mine = [r for r in rows if r["arm"] == arm]
        better = {"2f": lambda r: r["2f change"] > 0, "zi": lambda r: r["zimtohrli change"] < 0}.get(arm[:2])
        print("arm", json.dumps({
            "arm": arm, "rate": mine[0]["rate"], "runs": len(mine),
            **{f"{value}, {part or 'all'}": show(interval(list(by_original(mine, value, part).values())))
               for value in (snr, band, "2f change", "zimtohrli change") for part in (None, "real", "synthetic")},
            "score up while SNR down": float(np.mean([better(r) and r[snr] < 0 for r in mine])) if better else None,
            "runs with a zero gradient": float(np.mean([r["zero"] > 0 for r in mine])),
            "runs with a nonfinite gradient": float(np.mean([r["nonfinite"] for r in mine])),
            "path changes per run": float(np.mean([r["path changes"] for r in mine])) if "zimtohrli" in arm else None,
        }), flush=True)
    offers = []
    for arm, base in (("2f straight-through", "2f released"), *((f"{s} + spectral", "spectral") for s in SCORERS)):
        for part in (None, "real", "synthetic"):
            gain, error = (difference(rows, arm, base, value, part) for value in (snr, band))
            print(f"{arm} minus {base}, {part or 'all'}: SNR {show(gain)} dB, band error {show(error)} dB", flush=True)
            if part is None and gain[1] > 0 and (error[1] <= 0 if base == "2f released" else error[2] < 0):
                offers.append(arm)
    print("offer:", ", ".join(offers) or "nothing", flush=True)
    return offers


def report_orientation(rows):
    for arm in SCORERS:
        for key in GUESS:
            cells = defaultdict(list)
            for r in rows:
                if r["arm"] == arm:
                    cells[r["original"]].append(r["right"][key])
            print(f"{arm}, {key}: {show(interval([np.mean(v) for _, v in sorted(cells.items())]))}", flush=True)


def run(path, output, steps=STEPS, pairs=PAIRS):
    clips = torch.load(path, weights_only=True)
    tuning, held = ([c for c in clips if c["tuning"] == flag] for flag in (True, False))
    workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, torch.set_num_threads, (1,)) as pool, output.open("x") as out:
        def work(name, items):
            # Zimtohrli takes almost all of the time, so start those jobs first.
            items = sorted(items, key=lambda t: "zimtohrli" not in t[2])
            rows, begin = [], time.monotonic()
            for i, row in enumerate(pool.imap_unordered(job, items), 1):
                rows.append(row)
                out.write(json.dumps(row) + "\n")
                out.flush()
                if i % max(1, len(items) // 10) == 0 or i == len(items):
                    print(f"{name} {i}/{len(items)}, {(time.monotonic() - begin) / 60:.1f} min", flush=True)
            assert len(rows) == len(items)
            return rows

        rates = choose(work("tuning", tasks(tuning, "tuning", ARMS, dict.fromkeys(ARMS, LEARNING_RATES), steps)))
        print("chosen rates", json.dumps(rates), flush=True)
        rows = work("held out", tasks(held, "held out", ARMS, rates, steps))
        turns = work("orientation", tasks(held, "orientation", SCORERS, None, steps, pairs))
    report(rows)
    report_orientation(turns)


def check():
    """Require the reader to be exact and the decision rules to follow planted effects."""
    pcm = np.array([[-(2**23), 2**23 - 1], [1, -1], [256, -512]])

    def wav(kind, bits, data, extensible=False):
        fmt = struct.pack("<HHIIHH", 0xFFFE if extensible else kind, 2, 48000, 48000 * bits // 4, bits // 4, bits)
        if extensible:
            fmt += struct.pack("<HHIH", 22, bits, 3, kind) + bytes(14)
        body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"LIST" + struct.pack("<I", 3) + b"abc\0"
        body += b"data" + struct.pack("<I", len(data)) + data
        return b"RIFF" + struct.pack("<I", len(body)) + body

    packed = b"".join(int(v).to_bytes(3, "little", signed=True) for v in pcm.ravel())
    for extensible in (False, True):
        assert np.array_equal(read_wav(wav(1, 24, packed, extensible)), pcm / 2**23)
    assert np.array_equal(read_wav(wav(1, 16, (pcm // 256).astype("<i2").tobytes())), (pcm // 256) / 2**15)
    assert np.array_equal(read_wav(wav(3, 32, (pcm / 2**23).astype("<f4").tobytes())), (pcm / 2**23).astype("f4"))
    left = np.r_[np.zeros(2 * HALF), np.ones(4 * HALF)]
    for digest in ("0" * 64, "f" * 64):
        start = excerpt_start(left, digest)
        assert start >= 2 * HALF - SAMPLES and start + SAMPLES // 2 + HALF <= len(left)

    def planted(effects):
        noise = random.Random(1)
        rows = []
        for original in range(17):
            for kind in ("ODAQ LP", *(("ODAQ PE",) if original == 3 else ()), "attenuation 6 dB", "noise 20 dB", "clipping 30%"):
                for arm in ARMS:
                    gain, error = effects.get(arm, (0, 0))
                    rows.append({"original": str(original), "arm": arm, "rate": 1e-4, "damage": kind, "zero": 0, "nonfinite": 0,
                                 "path changes": 0, "2f change": 1.0, "zimtohrli change": -0.1,
                                 "snr gain dB": gain + noise.gauss(0, 0.5), "band error change dB": error + noise.gauss(0, 0.5)})
        return rows

    aid, mix = "2f straight-through", "zimtohrli + spectral"
    for effects, offered in (
        ({}, []),
        ({aid: (1, 0)}, [aid]),
        ({aid: (1, 1)}, []),
        ({aid: (-1, 0)}, []),
        ({mix: (1, -1)}, [mix]),
        ({mix: (1, 0)}, []),
        ({mix: (0, -1)}, []),
    ):
        assert report(planted(effects)) == offered, effects
    print("study checks pass", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    match sys.argv[1:]:
        case ["stage", clips]:
            stage(Path(clips))
        case ["fake", clips]:
            fake(Path(clips))
        case ["run", clips, rows]:
            controls()
            run(Path(clips), Path(rows))
        case ["rehearse", clips, rows]:
            run(Path(clips), Path(rows), steps=1, pairs=2)
        case ["check"]:
            check()
        case _:
            sys.exit(__doc__)
