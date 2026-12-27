"""Run the real-audio gradient protocol on private ODAQ excerpts from stage.py.

https://github.com/turian/torchzimtohrli/issues/426#issuecomment-8001067130

    study.py fake CLIPS           write synthetic excerpts in the same form
    study.py run CLIPS ROWS       tune, run the held-out originals once, and print averages
    study.py rehearse CLIPS ROWS  the same with one step
    study.py check                planted checks of the reader, the split and the decision rules

CLIPS and ROWS stay private. Only the printed averages may be published.
"""

import contextlib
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
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch2fmodel
from descend import (
    ARMS,
    LEARNING_RATES,
    SCORERS,
    STEPS,
    SYNTHETIC,
    controls,
    damage,
    descend,
    orientation,
    outcome,
    synthetic,
)
from stage import CONTEXT, HALF, SAMPLES, cut, excerpt_start, family, read_wav, save

PAIRS, RESAMPLES = 20, 10_000
GUESS = ("pitch", "pitch 30", "pitch 600", "level", "level 2", "level 10")
SNR, BAND = "snr gain dB", "band error change dB"
MIDDLE = slice(HALF - SAMPLES // 2, HALF + SAMPLES // 2)


def fake(output):
    """Eight synthetic originals in six families, two of them with a second ODAQ version."""
    clips = []
    for seed in range(8):
        left = synthetic(10 + seed, CONTEXT + 3 * HALF).numpy()
        dull = np.convolve(left, np.ones(9) / 9, "same")
        processed = {"ODAQ LP": dull} | ({"ODAQ PE": 0.9 * dull} if seed in (2, 5) else {})
        clips.append(cut(left, hashlib.sha256(left.tobytes()).hexdigest(), str(min(seed, 5)), processed))
    save(clips, output)


def load(path):
    with np.load(path) as arrays:
        clips = json.loads(str(arrays["index"]))
        for i, clip in enumerate(clips):
            clip["context"], clip["source"] = (torch.from_numpy(arrays[f"{i}/{key}"].copy()) for key in ("context", "source"))
            clip["processed"] = {name: torch.from_numpy(arrays[f"{i}/{name}"].copy()) for name in clip["processed"]}
    return clips


def job(task):
    kind, clip, arm, rate, extra, steps = task
    seed = int(clip["digest"][16:28], 16)
    row = {"kind": kind, "original": clip["digest"], "family": clip["family"], "arm": arm, "rate": rate}
    if kind == "orientation":
        draw = random.Random(f"{seed} {extra}")
        cents = draw.choice((-1, 1)) * math.exp(draw.uniform(math.log(10), math.log(600)))
        return row | {"pair": extra} | orientation(arm, clip["source"], clip["context"], cents, draw.uniform(1, 12))
    target = clip["source"][MIDDLE]
    start = (clip["processed"] | damage(target, seed))[extra].clamp(-1, 1)
    x, faults = descend(arm, start, target, clip["context"], rate, steps=steps)
    return row | {"damage": extra} | faults | outcome(x, start, target, clip["context"])


def tasks(clips, kind, arms, rates, steps, pairs=PAIRS):
    if kind == "orientation":
        return [(kind, c, arm, None, pair, steps) for c in clips for arm in arms for pair in range(pairs)]
    return [(kind, c, arm, rate, d, steps) for c in clips for arm in arms for rate in rates[arm] for d in (*c["processed"], *SYNTHETIC)]


def by_family(rows, value, part=None):
    """Average ODAQ versions, then damage types, then originals, so each family counts once. Codec damage is real too."""
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        real = r["damage"] not in SYNTHETIC
        if (part is None or real == (part == "real")) and not math.isnan(r[value]):
            cells[r["family"]][r["original"]]["ODAQ" if r["damage"].startswith("ODAQ") else r["damage"]].append(r[value])
    return {f: float(np.mean([np.mean([np.mean(v) for v in damages.values()]) for damages in originals.values()]))
            for f, originals in sorted(cells.items())}


def interval(values, level=0.95):
    """Return the mean and its limits from resampling families."""
    values = np.asarray(values, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("cannot average these values")
    picks = np.random.default_rng(426).integers(0, len(values), (RESAMPLES, len(values)))
    low, high = np.quantile(values[picks].mean(1), ((1 - level) / 2, (1 + level) / 2))
    return float(values.mean()), float(low), float(high)


def difference(rows, arm, base, value, part=None, level=0.95):
    a, b = (by_family([r for r in rows if r["arm"] == name], value, part) for name in (arm, base))
    assert a.keys() == b.keys(), "arms cover different families"
    return interval([a[f] - b[f] for f in a], level)


def choose(rows, arms=ARMS, rates=LEARNING_RATES):
    def mean(arm, rate):
        return interval(list(by_family([r for r in rows if (r["arm"], r["rate"]) == (arm, rate)], SNR).values()))[0]
    return {arm: (max(rates, key=lambda rate: mean(arm, rate)),) for arm in arms}


def show(value):
    return "{:+.3f} [{:+.3f}, {:+.3f}]".format(*value)


def report(rows):
    """Print averages only, and return the options that the protocol lets us offer."""
    for arm in ARMS:
        mine = [r for r in rows if r["arm"] == arm]
        better = {"2f": lambda r: r["2f change"] > 0, "zi": lambda r: r["zimtohrli change"] < 0}.get(arm[:2])
        print("arm", json.dumps({
            "arm": arm, "rate": mine[0]["rate"], "runs": len(mine),
            **{f"{value}, {part or 'all'}": show(interval(list(by_family(mine, value, part).values())))
               for value in (SNR, BAND, "2f change", "zimtohrli change") for part in (None, "real", "synthetic")},
            "score up while SNR down": float(np.mean([better(r) and r[SNR] < 0 for r in mine])) if better else None,
            "runs with a zero gradient": float(np.mean([r["zero"] > 0 for r in mine])),
            "runs with a nonfinite score or gradient": float(np.mean([r["nonfinite"] for r in mine])),
            "runs with an unscored change": float(np.mean([math.isnan(r["2f change"]) or math.isnan(r["zimtohrli change"]) for r in mine])),
            "path changes per run": float(np.mean([r["path changes"] for r in mine])) if "zimtohrli" in arm else None,
        }), flush=True)
    whole = {}
    for arm, base in (("2f straight-through", "2f released"), *((f"{s} + spectral", "spectral") for s in SCORERS)):
        for part in (None, "real", "synthetic"):
            gain, error = (difference(rows, arm, base, value, part) for value in (SNR, BAND))
            print(f"{arm} minus {base}, {part or 'all'}: SNR {show(gain)} dB, band error {show(error)} dB", flush=True)
            if part is None:
                whole[arm] = gain, error
    offers = []
    gain, error = whole.pop("2f straight-through")
    own = interval(list(by_family([r for r in rows if r["arm"] == "2f straight-through"], SNR).values()))
    if gain[1] > 0 and own[1] > 0 and error[1] <= 0:
        offers.append("2f straight-through")
    for arm, (gain, error) in whole.items():
        # Without the training aid itself, there is no combination of it to offer.
        if gain[1] > 0 and error[2] < 0 and ("straight-through" not in arm or "2f straight-through" in offers):
            offers.append(arm)
    print("offer:", ", ".join(offers) or "nothing", flush=True)
    return offers


def report_orientation(rows):
    """Print the share right, by family. Only pitch has a guessing rate of 0.5, because its sign was drawn at random."""
    for arm in SCORERS:
        for key in GUESS:
            for raised in ((None,) if key.startswith("pitch") else (True, False)):
                mine = [r for r in rows if r["arm"] == arm and (raised is None or r["raised"] == raised)]
                cells = defaultdict(lambda: defaultdict(list))
                for r in mine:
                    cells[r["family"]][r["original"]].append(r["right"][key] == 1)
                label = f"{arm}, {key}" + {None: "", True: ", raised", False: ", lowered"}[raised]
                if len(cells) < 3:
                    print(f"{label}: withheld, {len(cells)} families", flush=True)
                    continue
                value = interval([np.mean([np.mean(v) for v in originals.values()]) for _, originals in sorted(cells.items())])
                ties, unscored = (np.mean([r["right"][key] == v for r in mine]) for v in (0, None))
                print(f"{label}: {show(value)}, {len(mine)} pairs in {len(cells)} families, "
                      f"ties {ties:.3f}, unscored {unscored:.3f}", flush=True)


def run(path, output, steps=STEPS, pairs=PAIRS):
    clips = load(path)
    frames = [int(torch2fmodel.two_f_model_details(reference=w, degraded=w, return_coverage=True)[1].modulation_eligible_frames)
              for w in (torch.cat((c["context"], c["source"][MIDDLE])) for c in clips)]
    print("2f frames that count modulation, fewest:", min(frames), flush=True)
    if min(frames) <= 0:
        raise ValueError("2f cannot count modulation on every original")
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
        report(work("held out", tasks(held, "held out", ARMS, rates, steps)))
        report_orientation(work("orientation", tasks(held, "orientation", SCORERS, None, steps, pairs)))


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
    left = np.r_[np.zeros(CONTEXT), np.ones(4 * HALF)]
    for digest in ("0" * 64, "f" * 64):
        start = excerpt_start(left, digest)
        assert start >= CONTEXT and start + SAMPLES // 2 + HALF <= len(left)
    titles = ("Cosmos_remix1_LD6", "Cosmos_remix3_LD3", "speech_music_1_LD0", "speech_music_3_LD3", "Dream_LD0", "39_clapping")
    assert [family(t) for t in titles] == ["Cosmos", "Cosmos", "speech_music", "speech_music", "Dream", "39_clapping"]
    with tempfile.TemporaryDirectory() as tmp:
        fake(Path(tmp) / "clips.npz")
        clips = load(Path(tmp) / "clips.npz")
        sides = [{c["family"] for c in clips if c["tuning"] == side} for side in (True, False)]
        assert not sides[0] & sides[1] and [len(v) for v in sides] == [1, 5]
        for c in clips:
            left = next(v for v in (synthetic(10 + k, CONTEXT + 3 * HALF) for k in range(8))
                        if hashlib.sha256(v.numpy().tobytes()).hexdigest() == c["digest"])
            start = excerpt_start(left.numpy(), c["digest"])
            assert torch.equal(torch.cat((c["context"], c["source"][MIDDLE])), left[start - CONTEXT : start + SAMPLES])

    # One family with many originals must weigh the same as a family with one.
    lopsided = [{"family": f, "original": o, "damage": "noise 20 dB", SNR: v} for f, o, v in (("a", "1", 0.0), ("a", "2", 0.0), ("a", "3", 0.0), ("b", "4", 1.0))]
    assert interval(list(by_family(lopsided, SNR).values()))[0] == 0.5

    def planted(effects):
        noise = random.Random(1)
        rows = []
        for original in range(17):
            for kind in ("ODAQ LP", *(("ODAQ PE",) if original == 3 else ()), "attenuation 6 dB", "noise 20 dB", "clipping 30%"):
                for arm in ARMS:
                    gain, error = effects.get(arm, (0, 0))
                    rows.append({"original": str(original), "family": str(min(original, 12)), "arm": arm, "rate": 1e-4, "damage": kind,
                                 "zero": 0, "nonfinite": 0, "path changes": 0, "2f change": math.nan if original == 1 else 1.0,
                                 "zimtohrli change": -0.1, SNR: gain + noise.gauss(0, 0.5), BAND: error + noise.gauss(0, 0.5)})
        return rows

    released, aid, mix, aided = "2f released", "2f straight-through", "zimtohrli + spectral", "2f straight-through + spectral"
    for effects, offered in (
        ({}, []),
        ({aid: (1, 0)}, [aid]),
        ({aid: (1, 1)}, []),
        ({aid: (-1, 0)}, []),
        ({released: (-3, 0), aid: (-1, 0)}, []),
        ({mix: (1, -1)}, [mix]),
        ({mix: (1, 0)}, []),
        ({mix: (0, -1)}, []),
        ({aided: (1, -1)}, []),
        ({"2f released + spectral": (1, -1), aided: (1, -1)}, ["2f released + spectral"]),
        ({aid: (1, 0), aided: (1, -1)}, [aid, aided]),
    ):
        # Keep planted results out of the log that carries the real ones.
        with contextlib.redirect_stdout(io.StringIO()):
            got = report(planted(effects))
        assert got == offered, (effects, got)
    print("study checks pass", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    match sys.argv[1:]:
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
