"""Tiny offline controls for the ODAQ reader, never listening-test evidence."""

import hashlib
import io
import json
import os
import re
import shlex
import signal
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks import odaq


def seal(stage, pairs):
    record = {"version": "odaq-v1-bsu", "sample_rate": 48000, "pairs": pairs}
    data = json.dumps(record).encode()
    (stage / "manifest.json").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def pairs(tmp_path):
    def encode(samples):
        raw = struct.pack(f"<{len(samples)}f", *samples)
        digest = hashlib.sha256(raw).hexdigest()
        (tmp_path / f"{digest}.f32le").write_bytes(raw)
        return digest

    cases = []
    for group in range(30):
        n = 32 + group % 2
        signal = [0.0] * (n - 1) + [1.0]
        reference = encode(signal * 2)
        estimates = [encode(signal + [0.0] * n), encode([0.0] * n + signal)]
        for condition in range(7):
            cases.append(
                {
                    "id": f"trial{group}/UN{condition}.5k.wav",
                    "reference_sha256": reference,
                    "estimate_sha256": estimates[condition % 2],
                    "samples_per_channel": n,
                    "channels": 2,
                    "ratings": 42,
                    "mos": 50.0,
                }
            )
    return cases


def test_complete_run_preserves_ids_and_channels(tmp_path, pairs, capsys):
    digest = seal(tmp_path, pairs)
    output = tmp_path / "result.json"
    odaq.main([str(tmp_path), digest, str(output)])
    assert capsys.readouterr() == ("", "")
    record = json.loads(output.read_bytes())
    rows = record.pop("rows")
    assert record == {"version": "odaq-v1-bsu", "manifest_sha256": digest, "profile": "torch", "device": "cpu"}
    assert [r["id"] for r in rows] == [p["id"] for p in pairs]
    for i, row in enumerate(rows):
        identical_channel = (i % 7) % 2
        distances = row["distances"]
        assert distances[identical_channel] < distances[1 - identical_channel]
    with pytest.raises(FileExistsError):
        odaq.run(tmp_path, digest, output, "cpu")


@pytest.mark.parametrize("tty", [True, False])
def test_scoring_progress(tmp_path, pairs, monkeypatch, capsys, tty):
    from torchzimtohrli import functional

    score = functional.zimtohrli
    elapsed = 0

    def timed_score(*args, **kwargs):
        nonlocal elapsed
        values = score(*args, **kwargs)
        elapsed += 64
        return values

    monkeypatch.setattr(functional, "zimtohrli", timed_score)
    monkeypatch.setattr(odaq, "monotonic", lambda: elapsed)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: tty)
    output = tmp_path / "private-results.json"
    args = [str(tmp_path), seal(tmp_path, pairs), str(output)]
    odaq.main(args if tty else [*args, "--progress"])
    stdout, stderr = capsys.readouterr()
    assert not stdout and stderr.endswith("\n") and ("\r" in stderr) == tty
    lines = [line.rstrip() for line in stderr.strip().splitlines()]
    for line in lines:
        assert re.fullmatch(r"ODAQ \d+/210 \[elapsed \d+:\d\d, ETA (?:--:--|\d+:\d\d)\]", line)
    assert lines[0] == "ODAQ 0/210 [elapsed 00:00, ETA --:--]"
    # After eight calls, 105 short pairs are done and 105 longer ones remain.
    # At the observed rate the remaining time is 512 * 33 / 32 seconds.
    assert lines[8] == "ODAQ 105/210 [elapsed 08:32, ETA 08:48]"
    assert lines[-1] == "ODAQ 210/210 [elapsed 17:04, ETA 00:00]"
    assert len(lines) == 17 and elapsed == 16 * 64
    assert len(json.loads(output.read_bytes())["rows"]) == 210


def test_timings_keep_progress_off_stderr_without_a_resource_report(tmp_path, pairs, capsys):
    output = tmp_path / "private-results.json"
    odaq.main([str(tmp_path), seal(tmp_path, pairs), str(output), "--timings", "--progress"])
    stdout, stderr = capsys.readouterr()
    assert not stdout
    # Any progress line would stop stderr from parsing as the one timing record.
    assert set(json.loads(stderr)) == {"preflight_ns", "import_ns", "range_scan_ns", "forward_ns"}
    assert len(json.loads(output.read_bytes())["rows"]) == 210


@pytest.mark.parametrize("fault", ["broken pipe", "closed"])
@pytest.mark.parametrize("tty", [True, False])
def test_broken_progress_stream_keeps_the_scores(tmp_path, pairs, monkeypatch, fault, tty):
    class Broken(io.StringIO):
        def isatty(self):
            return tty

        def write(self, text):
            raise BrokenPipeError

    if fault == "closed":
        from torchzimtohrli import functional

        stream = (tmp_path / "progress.log").open("w")
        monkeypatch.setattr(stream, "isatty", lambda: tty)
        score = functional.zimtohrli

        def close_during_scoring(*args, **kwargs):
            stream.close()
            return score(*args, **kwargs)

        monkeypatch.setattr(functional, "zimtohrli", close_during_scoring)
    else:
        stream = Broken()
    monkeypatch.setattr(sys, "stderr", stream)
    output = tmp_path / "private-results.json"
    odaq.main([str(tmp_path), seal(tmp_path, pairs), str(output), "--progress"])
    assert len(json.loads(output.read_bytes())["rows"]) == 210


def test_broken_progress_pipe_keeps_the_exit_status(tmp_path, pairs):
    output = tmp_path / "private-results.json"
    script = Path(odaq.__file__)
    args = [sys.executable, "-I", script, tmp_path, seal(tmp_path, pairs), output, "--progress"]
    read, write = os.pipe()
    os.close(read)
    try:
        done = subprocess.run(args, stderr=write, timeout=300)
    finally:
        os.close(write)
    assert done.returncode == 0
    assert len(json.loads(output.read_bytes())["rows"]) == 210


def test_exact_length_buckets(tmp_path, pairs):
    groups = list(odaq.batches(odaq.inventory(tmp_path, seal(tmp_path, pairs))))
    assert sum(map(len, groups)) == 210
    assert all(1 <= len(group) <= 14 for group in groups)
    assert all(len({p["samples_per_channel"] for p in group}) == 1 for group in groups)


def test_parts_of_the_plan_add_up_to_the_complete_run(tmp_path, pairs, capsys):
    digest = seal(tmp_path, pairs)
    whole, first, second = (tmp_path / name for name in ("whole", "first", "second"))
    odaq.main([str(tmp_path), digest, str(whole)])
    report = tmp_path / "report"
    odaq.main([str(tmp_path), digest, str(first), "--batches", "1,3,16", "--resource-report", str(report)])
    others = ",".join(str(n) for n in range(1, 17) if n not in (1, 3, 16))
    odaq.main([str(tmp_path), digest, str(second), "--batches", others])
    parts = [json.loads(path.read_bytes()) for path in (first, second)]
    assert parts[0].pop("batches") == [1, 3, 16] and len(parts[1].pop("batches")) == 13
    rows = {row["id"]: row for part in parts for row in part.pop("rows")}
    assert sum(len(batch) for i, batch in enumerate(odaq.batches(pairs), 1) if i in (1, 3, 16)) == 35
    record = json.loads(whole.read_bytes())
    assert record.pop("rows") == [rows[pair["id"]] for pair in pairs] and len(rows) == 210
    assert parts == [record, record]
    resources = json.loads(report.read_bytes())["resources"]
    assert resources["trial_rows"] == 210 and resources["scored_channels"] == 70
    assert [batch["pairs"] for batch in resources["batches"]] == [14, 14, 7]
    assert all(batch["forward_ns"] > 0 for batch in resources["batches"])
    capsys.readouterr()

    for numbers in ("0", "17", "2,1", "1,1", "-1"):
        with pytest.raises(SystemExit) as exc:
            odaq.main([str(tmp_path), digest, str(tmp_path / "bad"), f"--batches={numbers}"])
        assert exc.value.code == 2 and not (tmp_path / "bad").exists()
        assert "ODAQ blocked: expected increasing batch numbers from 1 to 16" in capsys.readouterr().err


def test_a_part_checks_the_range_of_its_recordings_before_scoring(tmp_path, pairs, monkeypatch, capsys):
    # The last row belongs to the last batch only.
    n = pairs[-1]["samples_per_channel"]
    raw = struct.pack(f"<{2 * n}f", 1.5, *[0.0] * (2 * n - 1))
    pairs[-1]["estimate_sha256"] = hashlib.sha256(raw).hexdigest()
    (tmp_path / f"{pairs[-1]['estimate_sha256']}.f32le").write_bytes(raw)
    digest = seal(tmp_path, pairs)
    odaq.main([str(tmp_path), digest, str(tmp_path / "first"), "--batches", "1"])
    monkeypatch.setattr(odaq, "score", lambda *_, **__: pytest.fail("scored before the check"))
    with pytest.raises(SystemExit) as exc:
        odaq.main([str(tmp_path), digest, str(tmp_path / "last"), "--batches", "1,16"])
    assert exc.value.code == 2 and not (tmp_path / "last").exists()
    assert "samples must be finite and in [-1, 1] at row 210" in capsys.readouterr().err


def test_long_plan_rejects_last_extent_before_reading_any_pcm(tmp_path, pairs, monkeypatch, capsys):
    from torchzimtohrli import _inputs
    from torchzimtohrli._perceptual import spectrogram_steps

    # Five interleaved trials of seven rows per length. Adjacent lengths
    # share frame counts but cannot share a waveform tensor. No long PCM.
    sizes = (384_000, 384_001, 782_946, 782_947, 815_999, 816_000)
    for left, right in zip(sizes[::2], sizes[1::2], strict=True):
        assert spectrogram_steps(left) == spectrogram_steps(right)
    for i, pair in enumerate(pairs):
        n = sizes[(i // 7) % len(sizes)]
        pair.update(
            samples_per_channel=n,
            reference_sha256=f"{2 * n:064x}",
            estimate_sha256=f"{2 * n + 1:064x}",
        )
    pin = seal(tmp_path, pairs)
    output, report = tmp_path / "scores", tmp_path / "report"
    args = [str(tmp_path), pin, str(output), "--resource-report", str(report)]
    check = _inputs.check_extent
    calls = []

    def stricter_scorer(lanes, samples):
        check(lanes, samples)
        calls.append((lanes, samples))
        if (lanes, samples) == (14, 816_000):
            raise ValueError("private scorer detail")

    with monkeypatch.context() as patch:
        patch.setattr(_inputs, "check_extent", stricter_scorer)
        with pytest.raises(SystemExit) as exc:
            odaq.main(args)
    assert exc.value.code == 2 and not output.exists() and not report.exists()
    assert capsys.readouterr() == ("", "ODAQ blocked: unsupported forward extent at batch 18\n")
    assert calls == [(lanes, n) for n in sizes for lanes in (28, 28, 14)]

    restored = odaq._checked_batches(odaq.inventory(tmp_path, pin), "cpu")
    assert [row for batch in restored for row in batch] == [
        row for n in sizes for row in pairs if row["samples_per_channel"] == n
    ]
    # Only after restoring the installed limits can the missing first file matter.
    with pytest.raises(ValueError, match="preflight: reference PCM at row 1:"):
        odaq.run(tmp_path, pin, output, "cpu")


def test_shared_digest_length_conflict_precedes_pcm_and_preserves_role(tmp_path, pairs):
    # The final estimate borrows a digest from a shorter reference.
    digest = pairs[0]["reference_sha256"]
    (tmp_path / f"{digest}.f32le").unlink()
    original = pairs[-1]["estimate_sha256"]
    pairs[-1]["estimate_sha256"] = digest
    output = tmp_path / "scores"
    with pytest.raises(ValueError, match="inconsistent PCM length at row 210"):
        odaq.run(tmp_path, seal(tmp_path, pairs), output, "cpu")
    pairs[-1]["estimate_sha256"] = original
    with pytest.raises(ValueError, match="preflight: reference PCM at row 1:"):
        odaq.run(tmp_path, seal(tmp_path, pairs), output, "cpu")
    assert not output.exists()


def test_unavailable_cuda_blocks_before_pcm(tmp_path, pairs, monkeypatch, capsys):
    import torch

    pin = seal(tmp_path, pairs)
    (tmp_path / (pairs[0]["reference_sha256"] + ".f32le")).unlink()
    output = tmp_path / "scores"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        odaq.main([str(tmp_path), pin, str(output), "--device", "cuda"])
    assert exc.value.code == 2 and not output.exists()
    assert capsys.readouterr() == ("", "ODAQ blocked: CUDA unavailable\n")
    with pytest.raises(ValueError, match="preflight: reference PCM at row 1:"):
        odaq.run(tmp_path, pin, output, "cpu")


def test_unsupported_api_device_blocks_before_pcm(tmp_path, pairs, monkeypatch):
    monkeypatch.setattr(odaq, "_pcm", lambda *args: pytest.fail("read PCM before device check"))
    with pytest.raises(ValueError, match="expected device cpu or cuda"):
        odaq.run(tmp_path, seal(tmp_path, pairs), tmp_path / "scores", "cpu:0")
    with pytest.raises(ValueError, match="expected device cpu or cuda"):
        odaq.score(tmp_path, pairs, "cpu:0")


def test_wrong_result_device_blocks_both_files_then_cpu_recovers(tmp_path, pairs, monkeypatch, capsys):
    from torchzimtohrli import functional

    pin = seal(tmp_path, pairs)
    output, report = tmp_path / "scores", tmp_path / "report"
    original = set(tmp_path.iterdir())
    score = functional.zimtohrli

    def misplaced(*args, **kwargs):
        return score(*args, **kwargs).to("meta")

    with monkeypatch.context() as patch:
        patch.setattr(functional, "zimtohrli", misplaced)
        with pytest.raises(ValueError, match="unexpected channel output shape or device"):
            odaq.run(tmp_path, pin, output, "cpu", resource_report=report)
    assert set(tmp_path.iterdir()) == original

    odaq.main([str(tmp_path), pin, str(output), "--resource-report", str(report), "--progress"])
    assert capsys.readouterr() == ("", "")
    assert len(json.loads(output.read_bytes())["rows"]) == 210
    assert json.loads(report.read_bytes())["resources"]["device"] == "cpu"


def test_packed_batches_preserve_role_channel_and_row_bytes(tmp_path, pairs):
    records = odaq.inventory(tmp_path, seal(tmp_path, pairs))
    numbers = {row["id"]: i for i, row in enumerate(records, 1)}
    for batch in odaq.batches(records):
        for role in ("reference", "estimate"):
            packed = odaq._packed(tmp_path, batch, role, numbers)
            assert isinstance(packed, bytearray)
            assert packed == b"".join(
                (tmp_path / (row[f"{role}_sha256"] + ".f32le")).read_bytes() for row in batch
            )


def test_workload_counts_ordered_pairs_and_partial_long_batches():
    def pair(a, b, n):
        return {"reference_sha256": a, "estimate_sha256": b, "samples_per_channel": n}

    # Plan calls at both limits without pretending to have measured either one.
    rows = [pair("a", "b", 816_000)] * 13 + [
        pair("x", "x", 384_000), pair("b", "a", 816_000), pair("b", "b", 816_000),
    ]
    report = odaq.workload(rows)
    assert report["trial_rows"] == 16
    assert report["channel_comparisons"] == 32
    assert report["distinct_references"] == 3
    assert report["distinct_ordered_pairs"] == 4
    assert report["identity_rows"] == 2
    assert report["batches"] == [
        {"pairs": 14, "samples_per_channel": 816_000, "input_bytes": 182_784_000},
        {"pairs": 1, "samples_per_channel": 816_000, "input_bytes": 13_056_000},
        {"pairs": 1, "samples_per_channel": 384_000, "input_bytes": 6_144_000},
    ]


def test_installed_extent_checked_before_loading_first_batch(tmp_path, pairs):
    # Exercise the scorer directly. Even a missing first-batch file should
    # remain untouched when the installed scorer rejects the last request.
    (tmp_path / (pairs[0]["estimate_sha256"] + ".f32le")).unlink()
    last = dict(pairs[-1], samples_per_channel=816_001)
    with pytest.raises(ValueError, match="unsupported forward extent at batch 2"):
        odaq.score(tmp_path, [pairs[0], last], "cpu")


@pytest.mark.parametrize("seconds", [8, 17])
def test_documented_resource_examples_use_allocated_frames(seconds):
    from torchzimtohrli._perceptual import spectrogram_steps

    n = seconds * 48_000
    pair = {"reference_sha256": "a", "estimate_sha256": "b", "samples_per_channel": n}
    batch, = odaq.workload([pair] * 14)["batches"]
    frames = spectrogram_steps(n)
    cells = 28 * (frames - 1) ** 2
    row = (seconds, n, batch["input_bytes"], frames, cells)
    doc = Path(odaq.__file__).resolve().parents[1] / "docs/odaq.md"
    assert "| " + " | ".join(f"{v:,}" for v in row) + " |" in doc.read_text()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_private_measurements_follow_scored_batches(tmp_path, pairs, device):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    # One trial crosses the first 564-sample block boundary. Its two frames
    # require one interior alignment cell on each of the 14 channel lanes.
    for role, value in (("reference", 0.25), ("estimate", -0.25)):
        raw = struct.pack("<f", value) * (2 * 565)
        digest = hashlib.sha256(raw).hexdigest()
        (tmp_path / (digest + ".f32le")).write_bytes(raw)
        for row in pairs[-7:]:
            row[f"{role}_sha256"] = digest
            row["samples_per_channel"] = 565
    pin = seal(tmp_path, pairs)
    output = tmp_path / "private.json"
    report = tmp_path / "report.json"
    # Exercise the documented invocation with this environment's interpreter.
    root = Path(odaq.__file__).resolve().parents[1]
    doc = (root / "docs/odaq.md").read_text().replace("\\\n", " ")
    example = next(line for line in doc.splitlines() if "--resource-report" in line)
    command = shlex.split(example)
    assert command[command.index("python") + 1:] == [
        "-I", "benchmarks/odaq.py", "$STAGE", "$MANIFEST_SHA256", "$OUTPUT",
        "--resource-report", "$REPORT",
    ]
    args = {"$STAGE": tmp_path, "$MANIFEST_SHA256": pin, "$OUTPUT": output, "$REPORT": report}
    invocation = [args.get(arg, arg) for arg in command[command.index("python") + 1:]]
    if device == "cuda":
        invocation.extend(["--device", "cuda"])
    proc = subprocess.run([sys.executable, *invocation], cwd=root, capture_output=True)
    assert (proc.returncode, proc.stdout, proc.stderr) == (0, b"", b"")
    assert all(path.stat().st_mode & 0o077 == 0 for path in (output, report))
    data = json.loads(report.read_bytes())
    assert set(data) == {"timings", "resources"}
    times, resources = data["timings"], data["resources"]
    assert set(times) == {"forward_ns", "import_ns", "preflight_ns", "range_scan_ns"}
    assert set(resources) == {
        "trial_rows", "channel_comparisons", "distinct_references",
        "distinct_ordered_pairs", "identity_rows", "batches",
        "device", "torch_version", "scored_rows", "scored_channels",
    }
    assert resources["device"] == ("cuda:0" if device == "cuda" else "cpu")
    assert resources["torch_version"] == torch.__version__
    assert resources["trial_rows"] == 210
    assert resources["channel_comparisons"] == 420
    assert resources["distinct_references"] == 3
    assert resources["distinct_ordered_pairs"] == 5
    assert resources["identity_rows"] == 0
    batches = resources["batches"]
    assert sum(item["forward_ns"] for item in batches) == times["forward_ns"]
    assert sum(item["pairs"] for item in batches) == 210
    assert batches[-1]["frames"] == 2 and batches[-1]["alignment_cells"] == 14
    assert all(item["frames"] == 1 and item["alignment_cells"] == 0 for item in batches[:-1])
    for item in batches:
        assert set(item) == {
            "pairs", "samples_per_channel", "input_bytes", "frames", "alignment_cells",
            "forward_ns", "process_peak_before_bytes", "process_peak_after_bytes",
            "cuda_peak_allocated_bytes",
        }
        if device == "cuda":
            assert item["cuda_peak_allocated_bytes"] >= item["input_bytes"]
        else:
            assert item["cuda_peak_allocated_bytes"] is None
        assert item["process_peak_after_bytes"] >= item["process_peak_before_bytes"] > 0
    scores = json.loads(output.read_bytes())
    assert resources["scored_rows"] == len(scores["rows"]) == 210
    assert resources["scored_channels"] == sum(len(r["distances"]) for r in scores["rows"]) == 420
    assert scores["device"] == device
    assert set(scores) == {"version", "manifest_sha256", "profile", "device", "rows"}
    assert [r["id"] for r in scores["rows"]] == [p["id"] for p in pairs]
    assert all(len(r["distances"]) == 2 for r in scores["rows"])


@pytest.mark.parametrize(
    "change",
    [
        {"id": "trial0/UN1.5k.wav"},  # duplicate
        {"id": "new_trial/UN0.5k.wav"},  # group mismatch
        {"id": "trial0/reference.wav"},
        {"id": "../escape.wav"},
        {"id": "trial0/REFERENCE.wav"},
        {"id": "trial0/.hidden.wav"},
        {"id": "trial0/nested/name.wav"},
        {"id": "trial0/C:drive.wav"},
        {"id": "trial0/bad\\name.wav"},
        {"reference_sha256": "0" * 64},
        {"estimate_sha256": "../escape"},
        {"samples_per_channel": True},
        {"channels": 1},
        {"channels": 2.0},
    ],
)
def test_invalid_inventory(tmp_path, pairs, change):
    pairs[0].update(change)
    with pytest.raises(ValueError):
        odaq.inventory(tmp_path, seal(tmp_path, pairs))


def test_manifest_and_pcm_checks(tmp_path, pairs):
    digest = seal(tmp_path, pairs)
    with pytest.raises(ValueError, match="SHA-256"):
        odaq.inventory(tmp_path, "0" * 64)
    output = tmp_path / "scores.json"
    path = tmp_path / (pairs[-1]["estimate_sha256"] + ".f32le")
    original = path.read_bytes()
    path.write_bytes(bytes(len(original)))
    with pytest.raises(ValueError, match="SHA-256"):
        odaq.run(tmp_path, digest, output, "cpu")
    assert not output.exists()
    path.write_bytes(original[:-4])
    with pytest.raises(ValueError, match="length"):
        odaq.checked(path, pairs[-1]["estimate_sha256"], len(original))
    other = path.rename(tmp_path / "elsewhere")
    path.symlink_to(other)
    with pytest.raises(ValueError, match="regular file"):
        odaq.checked(path, pairs[-1]["estimate_sha256"])


def test_out_of_range_estimate_preserves_operand_role(tmp_path, pairs):
    raw = struct.pack("<64f", *([0.0] * 63 + [1.5]))
    digest = hashlib.sha256(raw).hexdigest()
    (tmp_path / f"{digest}.f32le").write_bytes(raw)
    pairs[0]["estimate_sha256"] = digest
    output = tmp_path / "scores.json"
    pin = seal(tmp_path, pairs)
    with pytest.raises(ValueError, match="^estimate samples must be finite"):
        odaq.run(tmp_path, pin, output, "cpu")
    assert not output.exists()

    # Exercise the scorer itself, even though preflight rejects this stage.
    # Both diagnostics mention both roles, so require the leading operand.
    row = odaq.inventory(tmp_path, pin)[0]
    with pytest.raises(ValueError, match="^estimate samples must lie"):
        odaq.score(tmp_path, [row], "cpu")
    swapped = dict(row, estimate_sha256=row["reference_sha256"], reference_sha256=digest)
    with pytest.raises(ValueError, match="^reference samples must lie"):
        odaq.score(tmp_path, [swapped], "cpu")


@pytest.mark.parametrize("constant", [float("nan"), float("inf"), float("-inf")])
def test_reject_nonfinite_numbers_before_manifest_validation(tmp_path, pairs, constant):
    pairs[-1]["samples_per_channel"] = constant
    with pytest.raises(ValueError, match="^nonfinite JSON number"):
        odaq.inventory(tmp_path, seal(tmp_path, pairs))


@pytest.mark.parametrize("field", ["sample_rate", "estimate_sha256"])
def test_duplicate_json_fields_at_any_depth(tmp_path, pairs, field):
    seal(tmp_path, pairs)
    manifest = tmp_path / "manifest.json"
    text = manifest.read_text()
    # Duplicate the correct value, so an ordinary last-value-wins reader passes.
    value = 48_000 if field == "sample_rate" else pairs[-1][field]
    item = f'"{field}": {json.dumps(value)}'
    start, sep, end = text.rpartition(item)
    assert sep
    raw = (start + item + ", " + item + end).encode()
    manifest.write_bytes(raw)
    with pytest.raises(ValueError, match="duplicate JSON field"):
        odaq.inventory(tmp_path, hashlib.sha256(raw).hexdigest())


def test_staging_paths_and_manifest_pin(tmp_path, pairs):
    digest = seal(tmp_path, pairs)
    for wrong in (None, "../outside", "A" * 64, "0" * 63):
        with pytest.raises(ValueError, match="SHA-256"):
            odaq.inventory(tmp_path, wrong)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="staging directory"):
        odaq.inventory(alias, digest)
    manifest = tmp_path / "manifest.json"
    manifest.symlink_to(manifest.rename(tmp_path / "elsewhere"))
    with pytest.raises(ValueError, match="regular file"):
        odaq.inventory(tmp_path, digest)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("oversize", "816000"),
        ("conflicting_length", "inconsistent PCM length"),
        ("missing", "regular file"),
        ("symlink", "regular file"),
        ("directory", "regular file"),
        ("fifo", "regular file"),
        ("truncated", "PCM length"),
        ("corrupt", "SHA-256"),
        ("nan", "estimate samples"),
        ("infinite", "estimate samples"),
        ("outside", "estimate samples"),
    ],
)
def test_last_batch_defect_blocks_every_forward_call(tmp_path, pairs, fault, reason, monkeypatch):
    # Give only the final estimate a new payload, outside all earlier batches.
    n = pairs[-1]["samples_per_channel"]
    last = {"nan": float("nan"), "infinite": float("inf"), "outside": -1.01}.get(fault, 0.5)
    raw = struct.pack(f"<{2 * n}f", *([0.0] * (2 * n - 1) + [last]))
    digest = hashlib.sha256(raw).hexdigest()
    pairs[-1]["estimate_sha256"] = digest
    path = tmp_path / f"{digest}.f32le"
    if fault != "missing":
        path.write_bytes(raw)
    if fault == "oversize":
        for pair in pairs[-7:]:
            pair["samples_per_channel"] = 816_001
    elif fault == "conflicting_length":
        pairs[-1]["estimate_sha256"] = pairs[0]["estimate_sha256"]
    elif fault == "symlink":
        path.symlink_to(path.rename(tmp_path / "elsewhere"))
    elif fault in ("directory", "fifo"):
        # A FIFO without a writer must fail at once rather than block the open.
        path.unlink()
        path.mkdir() if fault == "directory" else os.mkfifo(path)
    elif fault == "truncated":
        path.write_bytes(raw[:-4])
    elif fault == "corrupt":
        path.write_bytes(bytes(len(raw)))

    def unexpected_score(*args, **kwargs):
        pytest.fail("scoring started before the final batch passed preflight")

    monkeypatch.setattr(odaq, "score", unexpected_score)
    output = tmp_path / "result.json"
    report = tmp_path / "report.json"
    with pytest.raises(ValueError, match=reason):
        odaq.run(tmp_path, seal(tmp_path, pairs), output, "cpu", resource_report=report)
    assert not output.exists() and not report.exists()


def test_estimate_identical_to_reference_keeps_its_trial_key(tmp_path, pairs, capsys):
    # The same two waveforms occur under different trial keys and in
    # different batches of the same length bucket.
    for i in (7, -1):
        pairs[i]["estimate_sha256"] = pairs[i]["reference_sha256"]
    assert pairs[7]["reference_sha256"] == pairs[-1]["reference_sha256"]
    pin = seal(tmp_path, pairs)
    records = odaq.inventory(tmp_path, pin)
    odaq.preflight(tmp_path, records)
    assert [p["id"] for batch in odaq.batches(records) for p in batch].count(pairs[-1]["id"]) == 1
    assert len(records) == 210

    output = tmp_path / "private-results.json"
    odaq.main([str(tmp_path), pin, str(output), "--timings"])
    stdout, stderr = capsys.readouterr()
    assert not stdout
    times = json.loads(stderr)
    assert set(times) == {"preflight_ns", "import_ns", "range_scan_ns", "forward_ns"}
    assert all(type(value) is int and value > 0 for value in times.values())
    assert times["range_scan_ns"] + times["import_ns"] <= times["preflight_ns"]
    record = json.loads(output.read_bytes())
    assert record["device"] == "cpu"
    assert set(record) == {"version", "manifest_sha256", "profile", "device", "rows"}
    rows = record["rows"]
    assert [row["id"] for row in rows] == [p["id"] for p in pairs]
    assert rows[7]["distances"] == rows[-1]["distances"]
    assert rows[7]["distances"] != rows[8]["distances"]


@pytest.mark.parametrize("lanes", [29, 64])
def test_eight_second_boundary_above_whole_trial_tier(lanes):
    import torch
    from torchzimtohrli._inputs import prepare_pair

    # Exercise the same input gate without allocating a long recording or
    # running the full recurrence. The two limits meet between 28 and 29 lanes.
    signal = torch.tensor(0.25).expand(lanes, 1, 384_000)
    ref, est = prepare_pair(signal, signal, batched=True, sample_rate=48_000, reduction="none")
    assert ref is signal and est is signal


def test_batch_recheck_identifies_original_row_without_private_values(tmp_path, pairs, monkeypatch, capsys):
    # Row 15 is the eighth member of the first length bucket. Give it a
    # unique estimate, then change that file after validating the whole stage.
    pair = pairs[14]
    raw = struct.pack("<64f", *([0.0] * 63 + [0.625]))
    digest = hashlib.sha256(raw).hexdigest()
    pair["estimate_sha256"] = digest
    path = tmp_path / f"{digest}.f32le"
    path.write_bytes(raw)
    preflight = odaq.preflight

    def change_after_scan(stage, records):
        elapsed = preflight(stage, records)
        path.write_bytes(bytes(len(raw)))
        return elapsed

    monkeypatch.setattr(odaq, "preflight", change_after_scan)
    output = tmp_path / "private-results.json"
    with pytest.raises(SystemExit) as exc:
        odaq.main([str(tmp_path), seal(tmp_path, pairs), str(output), "--timings"])
    assert exc.value.code == 2
    assert not output.exists()
    assert capsys.readouterr() == (
        "", "ODAQ blocked: batch recheck: estimate PCM at row 15: SHA-256 mismatch\n"
    )


@pytest.mark.parametrize("fault", ["short", "extra", "unbalanced", "votes", "mean"])
def test_bad_counts_and_ratings_block_both_files(tmp_path, pairs, fault, monkeypatch, capsys):
    if fault == "short":
        pairs.pop()
    elif fault == "extra":
        pairs.append(dict(pairs[-1], id="trial29/extra.wav"))
    elif fault == "unbalanced":
        pairs[-1]["id"] = "trial1/extra.wav"  # Same reference, still 210 rows.
    elif fault == "votes":
        pairs[-1]["ratings"] = 26
    else:
        pairs[-1]["mos"] = 101
    monkeypatch.setattr(odaq, "score", lambda *a, **kw: pytest.fail("scoring started"))
    output, report = tmp_path / "output", tmp_path / "report"
    pin = seal(tmp_path, pairs)
    original = set(tmp_path.iterdir())
    with pytest.raises(SystemExit) as exc:
        odaq.main([str(tmp_path), pin, str(output), "--resource-report", str(report)])
    assert exc.value.code == 2 and set(tmp_path.iterdir()) == original
    reason = {
        "short": "expected 210 ODAQ pairs", "extra": "expected 210 ODAQ pairs",
        "unbalanced": "expected 30 trials with seven estimates each",
        "votes": "expected 42 ratings at row 210", "mean": "invalid mean rating at row 210",
    }[fault]
    assert capsys.readouterr() == ("", f"ODAQ blocked: {reason}\n")


def test_private_output_path_not_in_diagnostic(tmp_path, pairs, capsys, monkeypatch):
    # The missing parent directory triggers a path-bearing filesystem error.
    monkeypatch.setattr(odaq, "score", lambda *a, **kw: pytest.fail("scoring started"))
    output = tmp_path / "private-name" / "result.json"
    with pytest.raises(SystemExit) as exc:
        odaq.main([str(tmp_path), seal(tmp_path, pairs), str(output), "--timings"])
    assert exc.value.code == 2
    assert capsys.readouterr() == ("", "ODAQ blocked: stage or result I/O failed\n")


@pytest.mark.parametrize("too_long", ["output", "report"])
def test_invalid_final_name_blocks_before_manifest_read(tmp_path, capsys, too_long):
    paths = {name: tmp_path / name for name in ("output", "report")}
    paths[too_long] = tmp_path / ("x" * 4096)
    # There is deliberately no manifest. Its diagnostic would reveal a late check.
    with pytest.raises(SystemExit) as exc:
        odaq.main([
            str(tmp_path), "0" * 64, str(paths["output"]), "--timings",
            "--resource-report", str(paths["report"]),
        ])
    assert exc.value.code == 2 and not list(tmp_path.iterdir())
    assert capsys.readouterr() == ("", "ODAQ blocked: stage or result I/O failed\n")


def test_refuse_existing_or_aliased_report_before_scoring(tmp_path, pairs, capsys, monkeypatch):
    monkeypatch.setattr(odaq, "score", lambda *a, **kw: pytest.fail("scoring started"))
    pin = seal(tmp_path, pairs)
    output, existing = tmp_path / "private-output", tmp_path / "private-report"
    existing.write_bytes(b"keep")
    dangling = tmp_path / "dangling"
    dangling.symlink_to(output)
    for report in (output, existing, dangling):
        with pytest.raises(SystemExit) as exc:
            odaq.main([str(tmp_path), pin, str(output), "--resource-report", str(report)])
        assert exc.value.code == 2 and not output.exists()
        assert capsys.readouterr() == ("", "ODAQ blocked: choose a new output file\n")
        assert existing.read_bytes() == b"keep" and dangling.is_symlink()


def test_late_score_collision_keeps_other_writer_and_rolls_back_report(tmp_path, pairs, monkeypatch):
    output, report = tmp_path / "scores", tmp_path / "report"
    link = odaq.os.link

    def competing_writer(src, dst):
        if dst == output:
            assert report.is_file()
            output.write_bytes(b"other writer")
        link(src, dst)

    monkeypatch.setattr(odaq.os, "link", competing_writer)
    with pytest.raises(FileExistsError):
        odaq.run(tmp_path, seal(tmp_path, pairs), output, "cpu", resource_report=report)
    assert output.read_bytes() == b"other writer"
    assert not report.exists()


def test_interrupted_publication_then_both_reports(tmp_path, pairs, monkeypatch, capsys):
    output, report = tmp_path / "scores", tmp_path / "report"
    pin = seal(tmp_path, pairs)
    args = [str(tmp_path), pin, str(output), "--timings", "--resource-report", str(report)]
    original = set(tmp_path.iterdir())
    link = odaq.os.link

    def interrupt_after_link(src, dst):
        link(src, dst)
        assert dst == report and report.is_file() and not output.exists()
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(odaq.os, "link", interrupt_after_link)
        with pytest.raises(SystemExit) as exc:
            odaq.main(args)
    assert exc.value.code == 130 and set(tmp_path.iterdir()) == original
    assert capsys.readouterr() == ("", "ODAQ interrupted\n")

    odaq.main([*args, "--progress"])
    stdout, stderr = capsys.readouterr()
    private = json.loads(report.read_bytes())
    assert not stdout and json.loads(stderr) == private["timings"]
    assert set(private["timings"]) == {"preflight_ns", "import_ns", "range_scan_ns", "forward_ns"}
    batches = private["resources"]["batches"]
    assert sum(batch["forward_ns"] for batch in batches) == private["timings"]["forward_ns"]
    assert len(json.loads(output.read_bytes())["rows"]) == 210
    assert set(tmp_path.iterdir()) == original | {output, report}


def test_sigterm_between_links_leaves_the_report_and_scratch_files(tmp_path, pairs):
    stage = tmp_path / "stage"
    stage.mkdir()
    for file in tmp_path.glob("*.f32le"):
        file.rename(stage / file.name)
    digest = seal(stage, pairs)
    results = tmp_path / "results"
    results.mkdir()
    code = (
        "import os, signal, sys\n"
        "from benchmarks import odaq\n"
        "link = os.link\n"
        "def terminate_after_link(src, dst):\n"
        "    link(src, dst)\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
        "os.link = terminate_after_link\n"
        "odaq.main(sys.argv[1:])\n"
    )
    child = subprocess.run(
        [sys.executable, "-c", code, str(stage), digest, str(results / "scores.json"),
         "--resource-report", str(results / "report.json")],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, timeout=300,
    )
    assert child.returncode == -signal.SIGTERM, child.stderr
    left = sorted(path.name for path in results.iterdir())
    assert "report.json" in left and "scores.json" not in left
    assert sum(name.startswith("tmp") for name in left) == 2


def test_no_follow_is_required(tmp_path, pairs, monkeypatch):
    pin = seal(tmp_path, pairs)
    monkeypatch.delattr(odaq.os, "O_NOFOLLOW")
    with pytest.raises(ValueError, match="POSIX O_NOFOLLOW"):
        odaq.inventory(tmp_path, pin)
