"""Merging the parts of a split ODAQ run, with a planted mistake for every refusal."""

import copy
import json
import os
import subprocess
import sys
import time

import pytest

from benchmarks import odaq
from tools.verification import odaq_split as split

WHEEL, MANIFEST = "a" * 64, "b" * 64
FILES = {"odaq.py": "c" * 64}
SETTINGS = {
    "python": "3.13.18", "torch": "2.14.1+cpu", "capability": "AVX512", "threads": 1,
    "environment": dict.fromkeys(split.THREADS, "1"), "deterministic": True, "files": FILES,
}
EXPECTED = {
    "run": "run", "repeat": 1, "wheel_sha256": WHEEL, "manifest_sha256": MANIFEST,
    "capability": "AVX512", "files": FILES,
}


def manifest():
    """30 trials in interleaved lengths, so that some batches hold 14 pairs and some seven."""
    return [
        {
            "id": f"trial{trial}/case{case}.wav", "samples_per_channel": 40 + trial % 4,
            "reference_sha256": f"{trial:064x}", "estimate_sha256": f"{1000 + 7 * trial + case:064x}",
        }
        for trial in range(30) for case in range(7)
    ]


PAIRS = manifest()
BATCHES = list(odaq.batches(PAIRS))
DISTANCES = {pair["id"]: [i / 512, (i + 1) / 1024] for i, pair in enumerate(PAIRS)}


def observe(number):
    """What a process observes in one batch."""
    batch = BATCHES[number - 1]
    return {
        "call": {
            "fs": 48000, "dtype": "torch.float32",
            "preds": [pair["estimate_sha256"] for pair in batch],
            "target": [pair["reference_sha256"] for pair in batch],
            "distances": [DISTANCES[pair["id"]] for pair in batch],
        },
        "paths": [f"{100 * number + lane:064x}" for lane in range(2 * len(batch))],
        "peaks": [[[1, 128], [1, 128], [lane, number], lane % 2, [True, False]]
                  for lane in range(2 * len(batch))],
        "usage": {"pairs": len(batch), "samples_per_channel": batch[0]["samples_per_channel"],
                  "forward_ns": number},
    }


def record(repeat, part, numbers):
    seen = [observe(number) for number in numbers]
    chosen = {pair["id"] for number in numbers for pair in BATCHES[number - 1]}
    rows = [{"id": pair["id"], "distances": DISTANCES[pair["id"]]}
            for pair in PAIRS if pair["id"] in chosen]
    scores = json.dumps({
        "version": "odaq-v1-bsu", "manifest_sha256": MANIFEST, "profile": "torch",
        "device": "cpu", "rows": rows, "batches": numbers,
    })
    return {
        "schema": "odaq-part-v1", "run": "run", "repeat": repeat, "part": part, "batches": numbers,
        "pid": 100 * repeat + part, "settings": SETTINGS, "scores": scores,
        "installed": {
            "schema": "installed-odaq-part-v1", "qualification": "UNMEASURED",
            "manifest_sha256": MANIFEST, "wheel_sha256": WHEEL, "device": "cpu",
            "channels": 2 * len(rows), "batches": numbers,
            "predictions_sha256": split.sha256(scores.encode()),
        },
        "calls": [item["call"] for item in seen], "paths": [item["paths"] for item in seen],
        "peaks": [item["peaks"] for item in seen],
        "resources": {
            "timings": {"forward_ns": sum(numbers)},
            "resources": {"trial_rows": 210, "scored_rows": len(rows),
                          "scored_channels": 2 * len(rows), "batches": [item["usage"] for item in seen]},
        },
        "elapsed_s": 1.0, "peak_rss_kib": 1000 + part,
    }


def records(repeat=1, parts=3):
    plan = split.split([batch[0]["samples_per_channel"] for batch in BATCHES], parts)
    return [copy.deepcopy(record(repeat, part, numbers)) for part, numbers in enumerate(plan, 1)]


def seal(items):
    raws = [json.dumps(item).encode() for item in items]
    return [(raw, split.sha256(raw)) for raw in raws]


def merged(items, **changes):
    return split.merge(BATCHES, PAIRS, seal(items), dict(EXPECTED, **changes))


def rescore(item, change):
    """Change the scores of a part and sign them again."""
    scores = json.loads(item["scores"])
    change(scores)
    item["scores"] = json.dumps(scores)
    item["installed"]["predictions_sha256"] = split.sha256(item["scores"].encode())


@pytest.mark.parametrize("parts", [1, 2, 3, 7, len(BATCHES)])
def test_merged_parts_equal_one_process(parts):
    files, processes, settings = merged(records(parts=parts))
    # Written out here as benchmarks/odaq.py and verify_wheel.py write them.
    seen = [observe(number) for number in range(1, len(BATCHES) + 1)]
    scores = json.dumps({
        "version": "odaq-v1-bsu", "manifest_sha256": MANIFEST, "profile": "torch", "device": "cpu",
        "rows": [{"id": pair["id"], "distances": DISTANCES[pair["id"]]} for pair in PAIRS],
    }).encode()
    assert files[""] == scores
    assert files[".installed.json"] == json.dumps({
        "schema": "installed-odaq-v1", "qualification": "UNMEASURED", "manifest_sha256": MANIFEST,
        "wheel_sha256": WHEEL, "device": "cpu", "channels": 420,
        "predictions_sha256": split.sha256(scores),
    }).encode()
    assert files[".calls.json"] == json.dumps([item["call"] for item in seen]).encode()
    assert files[".paths"] == json.dumps([path for item in seen for path in item["paths"]]).encode()
    assert files[".peaks"] == json.dumps([peak for item in seen for peak in item["peaks"]]).encode()
    resources = json.loads(files[".resources"])
    assert resources["resources"]["batches"] == [item["usage"] for item in seen]
    assert resources["resources"]["scored_channels"] == 420
    assert resources["timings"]["forward_ns"] == sum(item["usage"]["forward_ns"] for item in seen)
    assert len(processes) == parts and settings == SETTINGS


def drop(items):
    items.pop()


def repeat_part(items):
    items.append(copy.deepcopy(items[0]))


def overlap(items):
    # Another process scored a batch that already has a part.
    items.append(record(1, 9, items[0]["batches"][:1]))


def unknown(items):
    items[0]["batches"][-1] = len(BATCHES) + 1


def unscored(items):
    # The part claims one batch more than it scored.
    items[0]["batches"] = sorted(items[0]["batches"] + items.pop()["batches"])


def reorder(items):
    # Two pairs of one length trade places. The shapes still fit.
    call = items[0]["calls"][0]
    call["preds"][:2] = call["preds"][1::-1]


def change_call(items):
    items[0]["calls"][0]["distances"][0][0] += 2**-24


def change_scores(items):
    scores = json.loads(items[0]["scores"])
    scores["rows"][0]["distances"][0] += 2**-24
    items[0]["scores"] = json.dumps(scores)


def change_signed_scores(items):
    rescore(items[0], lambda scores: scores["rows"][0]["distances"].reverse())


def lose_row(items):
    rescore(items[0], lambda scores: scores["rows"].pop())
    items[0]["installed"]["channels"] -= 2


def rename_row(items):
    rescore(items[0], lambda scores: scores["rows"][0].update(id="trial0/other.wav"))


def nested(*keys, value):
    def change(items):
        target = items[1]
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
    return change


def other_manifest(items):
    rescore(items[1], lambda scores: scores.update(manifest_sha256="d" * 64))
    items[1]["installed"]["manifest_sha256"] = "d" * 64


def other_device(items):
    rescore(items[1], lambda scores: scores.update(device="cuda"))
    items[1]["installed"]["device"] = "cuda"


@pytest.mark.parametrize("plant, reason", [
    (drop, "batches missing"),
    (repeat_part, "batch scored twice"),
    (overlap, "batch scored twice"),
    (unknown, "unknown batch"),
    (unscored, "scores and receipt disagree"),
    (reorder, "call and scores disagree"),
    (change_call, "call and scores disagree"),
    (change_scores, "scores and receipt disagree"),
    (change_signed_scores, "call and scores disagree"),
    (lose_row, "wrong pairs"),
    (rename_row, "wrong pairs"),
    (nested("schema", value="installed-odaq-v1"), "part of another run"),
    (nested("run", value="earlier"), "part of another run"),
    (nested("repeat", value=2), "part of another repeat"),
    (nested("installed", "wheel_sha256", value="d" * 64), "another wheel"),
    (other_manifest, "another manifest"),
    (nested("installed", "manifest_sha256", value="d" * 64), "another manifest"),
    (other_device, "another device"),
    (nested("installed", "schema", value="installed-odaq-v1"), "scores and receipt disagree"),
    (nested("settings", "torch", value="2.13.0+cpu"), "other settings"),
    (nested("settings", "python", value="3.12.1"), "other settings"),
    (nested("settings", "threads", value=2), "expected one thread"),
    (nested("settings", "environment", "OMP_NUM_THREADS", value="4"), "expected one thread"),
    (nested("settings", "deterministic", value=False), "expected deterministic"),
    (nested("settings", "capability", value="AVX2"), "wrong CPU capability"),
    (nested("settings", "files", "odaq.py", value="d" * 64), "other code"),
    (nested("paths", 0, 0, value="not a digest"), "wrong path or peak count"),
    (lambda items: items[1]["paths"][0].pop(), "wrong path or peak count"),
    (lambda items: items[1]["peaks"][0].pop(), "wrong path or peak count"),
    (lambda items: items[1]["paths"].pop(), "missing observation"),
    (lambda items: items[1]["calls"].pop(), "missing observation"),
    (nested("resources", "resources", "batches", 0, "forward_ns", value=0), "wrong measurements"),
    (nested("resources", "resources", "trial_rows", value=209), "parts disagree about the manifest"),
    (nested("pid", value=101), "one process scored two parts"),
])
def test_merge_refuses_a_planted_mistake(plant, reason):
    items = records()
    merged(items)
    plant(items)
    with pytest.raises(split.Refused, match=reason):
        merged(items)


def test_merge_refuses_bytes_that_the_process_did_not_print():
    parts = seal(records())
    split.merge(BATCHES, PAIRS, parts, EXPECTED)
    raw, digest = parts[1]
    with pytest.raises(split.Refused, match="altered part"):
        split.merge(BATCHES, PAIRS, [parts[0], (raw + b" ", digest), parts[2]], EXPECTED)


def test_every_part_must_use_the_required_capability():
    items = records()
    for item in items:
        item["settings"]["capability"] = "AVX2"
    merged(items, capability=None)
    with pytest.raises(split.Refused, match="wrong CPU capability"):
        merged(items)


def test_repeats_must_agree_bit_for_bit_in_separate_processes():
    first, second = (merged(records(repeat), repeat=repeat)[:2] for repeat in (1, 2))
    split.compare_repeats([first, second])
    for suffix in split.EXACT:
        changed = dict(second[0])
        changed[suffix] = changed[suffix].replace(b"1", b"2", 1)
        with pytest.raises(split.Refused, match="repeats differ in"):
            split.compare_repeats([first, (changed, second[1])])
    with pytest.raises(split.Refused, match="one process served two repeats"):
        split.compare_repeats([first, first])


def test_complete_readers_refuse_the_output_of_one_part():
    # Rust refuses unknown fields. A part also has fewer than 210 rows.
    assert "batches" in json.loads(records()[0]["scores"])


def test_parts_cover_every_batch_once_and_balance_by_audio_length():
    lengths = [816, 300, 480, 500, 816, 240, 700, 650, 640, 480]
    for parts in range(1, len(lengths) + 1):
        plan = split.split(lengths, parts)
        assert sorted(n for numbers in plan for n in numbers) == list(range(1, len(lengths) + 1))
        totals = [sum(lengths[n - 1] for n in numbers) for numbers in plan]
        # The last batch given to the longest part was no longer than any gap to the others.
        assert max(totals) - min(totals) <= max(lengths)
    assert split.choose_parts(lengths, processes=4, repeats=2) == 2
    # The longest batch sets the time, so we start no process that cannot shorten the run.
    best = split.choose_parts(lengths, processes=64, repeats=2)
    longest = max(sum(lengths[n - 1] for n in numbers) for numbers in split.split(lengths, best))
    assert longest == 816 and best < len(lengths)
    assert split.choose_parts([5] * 160, processes=1000, repeats=2) == split.MAX_PARTS
    assert split.choose_parts(lengths, processes=1, repeats=2) == 1


@pytest.mark.parametrize("files, cpus", [
    ({"cpu.max": "200000 100000\n"}, 2),
    ({"cpu.max": "max 100000\n"}, None),
    ({"cpu.max": "50000 100000\n"}, 1),
    ({"cpu/cpu.cfs_quota_us": "100000", "cpu/cpu.cfs_period_us": "100000"}, 1),
    ({"cpu/cpu.cfs_quota_us": "-1", "cpu/cpu.cfs_period_us": "100000"}, None),
    ({}, None),
])
def test_limits_read_the_cpus_the_worker_really_has(tmp_path, monkeypatch, files, cpus):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(8)), raising=False)
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    (tmp_path / "memory.max").write_text("4096\n")
    assert split._limits(tmp_path) == (cpus or 8, 4096)


def test_a_failed_part_stops_the_others():
    def job(code):
        return [sys.executable, "-c", code], dict(os.environ)

    done, _ = split.launch({(1, 1): job("print('ok')"), (2, 1): job("print('ok')")}, 1)
    assert done == {(1, 1): "ok", (2, 1): "ok"}
    start = time.monotonic()
    with pytest.raises(split.Refused, match="part 2 of repeat 1 exited 3"):
        split.launch({(1, 1): job("import time; time.sleep(300)"), (1, 2): job("raise SystemExit(3)")}, 2)
    assert time.monotonic() - start < 60


@pytest.mark.parametrize("arguments, reason", [
    (["--cpus", "0"], "--cpus must be at least 1"), (["--repeats", "1"], "invalid choice"),
])
def test_command_refuses_invalid_choices(tmp_path, arguments, reason):
    command = [sys.executable, "-IB", split.__file__, odaq.__file__, tmp_path, MANIFEST,
               tmp_path / "new", *arguments]
    done = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert done.returncode == 2 and reason in done.stderr
    assert not (tmp_path / "new").exists()
