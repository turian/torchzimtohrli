"""Fetch and verify ODAQ, then keep only the private excerpts that the study needs.

    python stage.py NEW_DIR

NEW_DIR holds recordings under their own licenses, some of them noncommercial. Keep it
on the worker and outside the checkout. It is deleted with the worker.
"""

import hashlib
import io
import json
import re
import shutil
import struct
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REVISION = "64f2f2e7f8bc43a788d534a6c95a1372eacccf3b"
AUDIO = "2024-icassp/ODAQ_listening_test"
NOTICES = ("_detailed_license.csv", "_license_disclaimer.txt")
ANCHORS = ("LP35.wav", "LP70.wav")
SAMPLES = 16384
# 2f counts modulation only from frame 24. This much of the original before the excerpt
# lets it act on all of the excerpt.
CONTEXT = 24 * 1024
# A shift of 600 cents tested 600 cents further away reads twice the excerpt, plus the resampling filter.
HALF = SAMPLES + 64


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


def excerpt_start(left, digest, samples=SAMPLES, after=HALF - SAMPLES // 2):
    """Pick a start from the hash, among those within 20 dB of the loudest excerpt with room on both sides.

    We leave CONTEXT samples before the excerpt and `after` samples behind it.
    """
    energy = np.concatenate(([0.0], np.cumsum(left**2)))
    starts = np.arange(CONTEXT, len(left) - samples - after + 1)
    power = energy[starts + samples] - energy[starts]
    if not power.max() > 0:
        raise ValueError("silent original")
    loud = starts[power >= power.max() / 100]
    return int(loud[int(digest[:16], 16) % len(loud)])


def family(title):
    """Remixes from one film or speech recording share a family, which stays on one side of the split."""
    return re.sub(r"(_remix\d+|_\d+)?_LD\d+$", "", title)


def cut(left, digest, group, processed):
    """Keep one original's context and shift source, and the matching excerpt of each processed version."""
    start = excerpt_start(left, digest)
    middle = start + SAMPLES // 2
    return {
        "digest": digest,
        "family": hashlib.sha256(group.encode()).hexdigest(),
        "context": left[start - CONTEXT : start],
        "source": left[middle - HALF : middle + HALF],
        "processed": {name: full[start : start + SAMPLES] for name, full in processed.items()},
    }


def save(clips, output):
    """Rank families by hash and tune on the first quarter. Print counts and pooled ranges only."""
    assert len({c["digest"] for c in clips}) == len(clips), "two originals share a recording"
    ranked = defaultdict(list)
    for clip in sorted(clips, key=lambda c: c["digest"]):
        ranked[clip["family"]].append(clip)
    tuning = set(list(ranked)[: len(ranked) // 4])
    arrays, index, snrs = {}, [], []
    for i, clip in enumerate(c for group in ranked.values() for c in group):
        target = clip["source"][HALF - SAMPLES // 2 : HALF + SAMPLES // 2]
        for name, version in clip["processed"].items():
            error = np.sum((version - target) ** 2)
            if not error > 0:
                raise ValueError("a processed excerpt equals its original")
            snrs.append(10 * np.log10(np.sum(target**2) / error))
            arrays[f"{i}/{name}"] = version
        arrays[f"{i}/context"], arrays[f"{i}/source"] = clip["context"], clip["source"]
        index.append({"digest": clip["digest"], "family": clip["family"], "tuning": clip["family"] in tuning, "processed": list(clip["processed"])})
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("nonfinite sample")
    np.savez(output, index=json.dumps(index), **arrays)
    print(json.dumps({
        "originals": len(index), "families": len(ranked), "tuning families": len(tuning),
        "tuning originals": sum(c["tuning"] for c in index), "ODAQ versions": len(snrs),
        "starting SNR dB, quartiles": np.quantile(snrs, (0, 0.25, 0.5, 0.75, 1)).round(1).tolist(),
        "largest peak": round(max(float(np.abs(a).max()) for a in arrays.values()), 3),
    }), flush=True)


def stage(output):
    from benchmarks import odaq_collection as hub

    output.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        groups = hub.download(REVISION, root)
        cohorts = [hub.Cohort(root, key, groups[key], SimpleNamespace(ratings=ratings)) for key in ("2024-icassp", "2024-aes")]
        votes = ratings(c.read(n) for c in cohorts for n in c.namelist() if n.endswith(".xml"))
        originals = defaultdict(list)
        for trial in sorted({key.split("/")[0] for key in votes}):
            originals[trial.split("_", 1)[1]].append(trial)
        clips = []
        for title, trials in originals.items():
            references = [read_wav((root / AUDIO / trial / "reference.wav").read_bytes()) for trial in trials]
            if not all(np.array_equal(r, references[0]) for r in references):
                raise ValueError("one original has different reference recordings")
            processed = {}
            for trial in trials:
                # Lowest quality means the lowest mean rating. Ties go to the first name.
                rated = {k: v for k, v in votes.items() if k.startswith(trial + "/") and k.split("/")[1] not in ANCHORS}
                if len(rated) != 5 or {n for n, _ in rated.values()} != {42}:
                    raise ValueError("expected five files with 42 votes each")
                full = read_wav((root / AUDIO / min(sorted(rated), key=lambda k: rated[k][1])).read_bytes())
                if full.shape != references[0].shape:
                    raise ValueError("processed recording has another length")
                processed[f"ODAQ {trial.split('_')[0]}"] = full[:, 0]
            digest = hashlib.sha256(references[0].astype("<f8").tobytes()).hexdigest()
            clips.append(cut(references[0][:, 0], digest, family(title), processed))
        found = len(clips), len({c["family"] for c in clips}), sum(len(c["processed"]) for c in clips)
        if found != (22, 17, 30):
            raise ValueError(f"expected 22 originals in 17 families with 30 versions, found {found}")
        save(clips, output / "clips.npz")
        for name in NOTICES:
            shutil.copy(root / "2024-icassp" / name, output)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        stage(Path(sys.argv[1]).absolute())
    except (ValueError, OSError, KeyError) as error:
        # File names can appear in errors, so print only the type unless the message is ours.
        sys.exit(f"stage failed: {type(error).__name__}" + (f": {error}" if type(error) is ValueError else ""))
