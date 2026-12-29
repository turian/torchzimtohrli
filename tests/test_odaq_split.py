"""Merging the parts of a split ODAQ run, with a planted mistake for every refusal."""

import copy
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from benchmarks import odaq
from tools.verification import odaq_split as split

WHEEL = "a" * 64
FILES = {"odaq.py": "c" * 64}
SETTINGS = {
    "python": "3.13.18", "torch": "2.14.1+cpu", "capability": "AVX512", "threads": 1,
    "environment": dict.fromkeys(split.THREADS, "1"), "deterministic": True, "files": FILES,
}
def manifest():
    """30 trials in interleaved lengths, so that some batches hold 14 pairs and some seven."""
    return [
        {
            "id": f"trial{trial}/case{case}.wav", "samples_per_channel": 40 + trial % 4,
            "reference_sha256": f"{trial:064x}", "estimate_sha256": f"{1000 + 7 * trial + case:064x}",
            "channels": 2, "ratings": 42, "mos": 50,
        }
        for trial in range(30) for case in range(7)
    ]


PAIRS = manifest()
RAW_MANIFEST = json.dumps({"version": "odaq-v1-bsu", "sample_rate": 48000, "pairs": PAIRS}).encode()
MANIFEST = split.sha256(RAW_MANIFEST)
EXPECTED = {
    "run": "run", "repeat": 1, "wheel_sha256": WHEEL, "manifest_sha256": MANIFEST,
    "capability": "AVX512", "files": FILES,
}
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
    (nested("resources", "resources", "batches", 0, "pairs", value=1), "wrong measurements"),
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


def command(tmp_path, monkeypatch, *options, change=None, limits=(64, 64 * split.PROCESS_BYTES)):
    """Run the whole command. Only the scoring processes are replaced, by written records."""
    (tmp_path / "manifest.json").write_bytes(RAW_MANIFEST)
    launched = []
    for name in split.THREADS:
        monkeypatch.setenv(name, "8")

    def launch(jobs, limit):
        launched.append((len(jobs), limit))
        printed = {}
        for key, (argv, env) in jobs.items():
            # A part takes one thread, whatever its caller uses.
            assert {env[name] for name in split.THREADS} == {"1"}
            spec = json.loads(argv[-2])
            item = copy.deepcopy(record(spec["repeat"], spec["part"], spec["batches"]))
            item["run"] = spec["run"]
            item["settings"]["files"] = split.sources(odaq.__file__)
            if change is not None and key == (2, 1):
                change(item)
            raw = json.dumps(item).encode()
            if item:
                Path(argv[-1]).write_bytes(raw)
            printed[key] = split.sha256(raw)
        return printed, dict.fromkeys(jobs, [0.0, 1.0])

    monkeypatch.setattr(split, "launch", launch)
    monkeypatch.setattr(split, "_limits", lambda: limits)
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setenv("ZIMT_WHEEL_SHA256", WHEEL)
    split.main([odaq.__file__, str(tmp_path), MANIFEST, str(tmp_path / "new"), *options])
    return launched[0]


def other_distance(item):
    """A consistent record of a process that measured another distance."""
    item["calls"][0]["distances"][0] = [0.5, 0.25]
    name = BATCHES[item["batches"][0] - 1][0]["id"]
    rescore(item, lambda scores: next(
        row for row in scores["rows"] if row["id"] == name).update(distances=[0.5, 0.25]))


@pytest.mark.parametrize("change, options, reason", [
    (other_distance, [], "repeats differ in scores"),
    (lambda item: item["paths"][0].reverse(), [], "repeats differ in .paths"),
    (lambda item: item["peaks"][0].reverse(), [], "repeats differ in .peaks"),
    (lambda item: item["settings"].update(torch="2.13.0"), ["--parts", "1"],
     "repeats used other settings"),
    (lambda item: item.clear(), [], "part 1 of repeat 2 wrote no record"),
    (None, ["--capability", "AVX2"], "wrong CPU capability"),
])
def test_command_refuses_repeats_that_disagree(tmp_path, monkeypatch, capsys, change, options, reason):
    with pytest.raises(SystemExit) as exit:
        command(tmp_path, monkeypatch, *options, change=change)
    assert exit.value.code == 2 and f"ODAQ split refused: {reason}" in capsys.readouterr().err
    assert not (tmp_path / "new").exists()


def test_a_signal_leaves_no_output_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(split, "_stops", [])
    with pytest.raises(SystemExit) as exit:
        command(tmp_path, monkeypatch, change=lambda item: split._stops.append(signal.SIGTERM))
    assert exit.value.code == 128 + signal.SIGTERM
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("ignored", [[], [signal.SIGHUP]], ids=["shell", "nohup"])
def test_command_leaves_an_ignored_signal_ignored(monkeypatch, ignored):
    handled = []
    monkeypatch.setattr(signal, "getsignal", lambda number: signal.SIG_IGN if number in ignored else signal.SIG_DFL)
    monkeypatch.setattr(signal, "signal", lambda number, _: handled.append(number))
    monkeypatch.setattr(split, "run", lambda args: {})
    split.main(["scorer", "stage", "pin", "new"])
    assert set(handled) == {signal.SIGTERM, signal.SIGHUP} - set(ignored)


@pytest.mark.parametrize("limits, options, processes", [
    ((64, 64), [], 16), ((5, 64), [], 5), ((64, 6), [], 6), ((64, 0.5), [], 1),
    ((64, 64), ["--cpus", "3"], 3), ((2, 64), ["--cpus", "3"], 2),
])
def test_command_starts_no_more_processes_than_fit(tmp_path, monkeypatch, limits, options, processes):
    # We count memory here in processes that fit.
    limits = limits[0], int(limits[1] * split.PROCESS_BYTES)
    launched = command(tmp_path, monkeypatch, "--parts", "8", *options, limits=limits)
    assert launched == (16, processes)
    names = {f"{r}.json{s}" for r in (1, 2) for s in (*split.EXACT, ".resources", ".process")}
    assert {path.name for path in (tmp_path / "new").iterdir()} == names
    # Its files hold private distances.
    assert (tmp_path / "new").stat().st_mode & 0o777 == 0o700


def test_command_keeps_an_existing_directory(tmp_path, monkeypatch, capsys):
    (tmp_path / "new").mkdir()
    (tmp_path / "new" / "file").write_text("kept")
    with pytest.raises(SystemExit) as exit:
        command(tmp_path, monkeypatch)
    assert exit.value.code == 2 and "cannot create a new output directory" in capsys.readouterr().err
    assert (tmp_path / "new" / "file").read_text() == "kept"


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
    ({"memory/memory.limit_in_bytes": "2048"}, None),
    ({}, None),
])
def test_limits_read_the_cpus_the_worker_really_has(tmp_path, monkeypatch, files, cpus):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(8)), raising=False)
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    (tmp_path / "memory.max").write_text("4096\n")
    memory = 2048 if "memory/memory.limit_in_bytes" in files else 4096
    assert split._limits(tmp_path) == (cpus or 8, memory)


def test_limits_of_every_control_group_above_us_apply(tmp_path, monkeypatch):
    read = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *arguments, **options: (
        "0::/job/step\n" if self == Path("/proc/self/cgroup") else read(self, *arguments, **options)))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(8)), raising=False)
    (tmp_path / "job/step").mkdir(parents=True)
    (tmp_path / "memory.max").write_text("4096\n")
    (tmp_path / "job/memory.max").write_text("1024\n")
    (tmp_path / "job/step/cpu.max").write_text("300000 100000\n")
    assert split._limits(tmp_path) == (3, 1024)


def job(code, *arguments):
    return [sys.executable, "-c", code, *map(str, arguments)], dict(os.environ)


# Write our process ID in one step, then outlive the test unless somebody stops us.
SLEEP = """import os, sys, time
with open(sys.argv[1] + ".part", "w") as stream: stream.write(str(os.getpid()))
os.rename(sys.argv[1] + ".part", sys.argv[1])
time.sleep(600)"""
FAIL_AFTER = """import os, sys, time
while not os.path.exists(sys.argv[1]): time.sleep(0.01)
sys.exit(3)"""


def assert_gone(path):
    """The process that wrote its ID here has ended, and its parent has collected it."""
    pid = int(path.read_text())
    try:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def test_a_failed_part_stops_the_others(tmp_path):
    done, _ = split.launch({(1, 1): job("print('ok')"), (2, 1): job("print('ok')")}, 1)
    assert done == {(1, 1): "ok", (2, 1): "ok"}
    pid = tmp_path / "pid"
    with pytest.raises(split.Refused, match="part 2 of repeat 1 exited 3"):
        split.launch({(1, 1): job(SLEEP, pid), (1, 2): job(FAIL_AFTER, pid)}, 2)
    assert_gone(pid)


@pytest.mark.parametrize("limit", [1, 2])
def test_launch_keeps_its_limit(tmp_path, limit):
    # Each process counts the processes that run together with it.
    code = """import os, sys, time
name = os.path.join(sys.argv[1], str(os.getpid()))
open(name, "w").close(); time.sleep(0.3); print(len(os.listdir(sys.argv[1]))); os.remove(name)"""
    done, _ = split.launch({(1, i): job(code, tmp_path) for i in range(1, 6)}, limit)
    assert len(done) == 5 and max(map(int, done.values())) <= limit


@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
@pytest.mark.parametrize("starting", [False, True], ids=["running", "starting"])
def test_a_signal_to_the_command_stops_every_part(tmp_path, name, starting):
    code = """import json, os, signal, sys, time
from tools.verification import odaq_split as split
signal.signal(signal.SIGHUP, signal.SIG_DFL)  # A runner under nohup would ignore it.
popen = split.subprocess.Popen
def start(*arguments, **options):
    # Two signals arrive before launch() can keep the process that just started.
    child = popen(*arguments, **options)
    while not os.path.exists(sys.argv[2]): time.sleep(0.01)
    for _ in range(2): os.kill(os.getpid(), int(sys.argv[3]))
    return child
if sys.argv[3] != "0": split.subprocess.Popen = start
split.run = lambda args: split.launch({(1, 1): (json.loads(sys.argv[1]), None)}, 1)
split.main(["scorer", "stage", "pin", "new"])"""
    pid = tmp_path / "pid"
    command, _ = job(SLEEP, pid)
    number = getattr(signal, name)
    parent = subprocess.Popen([sys.executable, "-c", code, json.dumps(command), str(pid), str(number * starting)],
                              cwd=Path(split.__file__).parents[2])
    try:
        deadline = time.monotonic() + 120
        while not pid.exists():
            assert (parent.poll() is None or pid.exists()) and time.monotonic() < deadline
            time.sleep(0.01)
        if not starting:
            parent.send_signal(number)
        assert parent.wait(timeout=60) == 128 + number
        assert_gone(pid)
    finally:
        parent.kill()
        parent.wait()


@pytest.mark.parametrize("arguments, reason", [
    (["--cpus", "0"], "--cpus must be at least 1"), (["--parts", "0"], "--parts must be at least 1"),
    (["--repeats", "1"], "invalid choice"),
])
def test_command_refuses_invalid_choices(tmp_path, arguments, reason):
    command = [sys.executable, "-IB", split.__file__, odaq.__file__, tmp_path, MANIFEST,
               tmp_path / "new", *arguments]
    done = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert done.returncode == 2 and reason in done.stderr
    assert not (tmp_path / "new").exists()
