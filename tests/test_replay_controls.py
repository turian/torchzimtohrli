"""Check the replay wire contract with the existing one- and 31-sample controls."""

import hashlib
import json
import struct

import pytest

from tools import replay_controls as replay

# First two entries in the independent inventory, including their exact sample words.
ZERO = "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119"
POS = "9a8208635e00348ab64aac2b759e76391fd47089e9a749bbcec770d9eb5c6421"
NEG = "accdb4bb2acbc6f54c90bfd9199701013573082c919461ac70872e410a4bd44d"


def stage(tmp_path, monkeypatch, samples, *, stereo=False):
    def array(words):
        data = b"".join(bytes.fromhex(word)[::-1] for word in words)
        shape = [len(words) // samples, samples]
        return {
            "dtype": "f32", "axes": ["channel", "sample"], "origin": [0, 0],
            "shape": shape, "valid": shape,
            "sha256": hashlib.sha256(data).hexdigest(), "words": words,
        }

    directory = tmp_path / "inputs"
    directory.mkdir()
    inventory = tmp_path / "v1.json"
    cases = []
    silence = ["00000000"] * samples
    start, end = ["3f400000", *silence[1:]], [*silence[:-1], "bf400000"]
    controls = [(f"first-{samples}", start, silence), (f"final-{samples}", silence, end)]
    if stereo:
        controls[1:1] = [
            ("left", start + silence, silence + end),
            ("right", silence + start, end + silence),
            ("both", silence + silence, end + end),
        ]
    for name, reference, estimate in controls:
        ref, est = array(reference), array(estimate)
        cases.append({
            "id": name, "shape": ref["shape"],
            "reference_sha256": ref["sha256"], "estimate_sha256": est["sha256"],
        })
        fixture = {
            "recipe": "synthetic-v1/" + name, "sample_rate": 48000, "units": "normalized",
            "reference": ref, "estimate": est,
        }
        (directory / (name + ".json")).write_text(json.dumps(fixture))
    inventory.write_text(json.dumps(cases))
    monkeypatch.setattr(replay, "INVENTORY_SHA256", hashlib.sha256(inventory.read_bytes()).hexdigest())
    return inventory, directory


@pytest.fixture
def export(tmp_path, monkeypatch):
    return stage(tmp_path, monkeypatch, 1)


def test_order_and_bytes(export):
    first, final = replay.preflight(*export)
    assert first.channels[0]["reference_sha256"] == POS
    assert first.reference == struct.pack("<f", 0.75)
    assert final.estimate == struct.pack("<f", -0.75)
    assert first.estimate == final.reference == bytes(4)
    assert final.channels == [{
        "id": "final-1", "channel": 0, "samples": 1,
        "reference_sha256": ZERO, "estimate_sha256": NEG,
    }]


@pytest.mark.parametrize("damage", ["inventory", "missing", "extra", "link", "duplicate"])
def test_closed_inventory(export, damage):
    inventory, directory = export
    path = directory / "final-1.json"
    if damage == "inventory":
        inventory.write_text(json.dumps(json.loads(inventory.read_bytes())[::-1]))
    elif damage == "missing":
        path.unlink()
    elif damage == "extra":
        (directory / "extra.json").write_bytes(path.read_bytes())
    elif damage == "link":
        path.symlink_to(path.rename(directory.parent / path.name))
    else:
        path.write_text('{"units":"normalized",' + path.read_text()[1:])
    with pytest.raises(ValueError):
        replay.preflight(*export)


@pytest.mark.parametrize(
    "damage",
    [
        {"words": ["00000000"]},  # changed last sample
        {"words": ["00000000"], "sha256": ZERO},  # locally rehashed
        {"words": ["BF400000"]},
        {"words": ["bf400000", "bf400000"]},
        {"origin": [False, 0]},
        {"valid": [1, 0]},
        {"axes": ["sample", "channel"]},
    ],
)
def test_invalid_last_control_prevents_output(export, damage):
    inventory, directory = export
    path = directory / "final-1.json"
    fixture = json.loads(path.read_bytes())
    fixture["estimate"].update(damage)
    path.write_text(json.dumps(fixture))
    output = directory.parent / "candidate.json"
    with pytest.raises(ValueError, match="final-1 estimate"):
        replay.main([str(inventory), str(directory), str(output)])
    assert not output.exists()


def test_verifier_digest_vector():
    # Sentinel distances from score_digest("google_latest", rows) at
    # https://github.com/turian/verifyzimtohrli/blob/48eb2a1404e3ed3bf165b50dcc2f2b8c257cacb7/adapters/reference/repeat.py
    rows = [
        {"id": "first-1", "channel": 0, "distance": 0.0},
        {"id": "final-1", "channel": 0, "distance": -0.0},
    ]
    expected = "1448669172ffaacd900084da78b6e9ac751af5e8ce09d7dfb2fbc66be166e1a5"
    wire = (
        b'["synthetic-scores-v1","bfb6fba02f9cb89e24056236aeb1bb56ff3b5e3b26c291d0da29339f16042bee",'
        b'"google_latest",[["first-1",0,"scored","00000000"],["final-1",0,"scored","80000000"]]]'
    )
    assert hashlib.sha256(wire).hexdigest() == expected
    assert replay.score_digest(rows) == expected
    assert replay.score_digest(rows[::-1]) != expected
    rows[1]["distance"] = 0.0
    positive = "330604bd5387d8577ca6f731599853c139fdf02ee53c751eaf09ac6e86d3b7f3"
    assert hashlib.sha256(wire.replace(b'"80000000"', b'"00000000"')).hexdigest() == positive
    assert replay.score_digest(rows) == positive
    rows[1]["distance"] = -0.0
    assert replay.score_digest(rows) == expected


def test_native_join_and_one_ulp_change(export, monkeypatch):
    pairs = replay.preflight(*export)
    # This miniature inventory has its own digest and sentinel distances.
    wire = (
        f'["synthetic-scores-v1","{replay.INVENTORY_SHA256}","google_latest",'
        '[["first-1",0,"scored","00000000"],["final-1",0,"scored","3f800000"]]]'
    )
    monkeypatch.setattr(replay, "GOOGLE_SHA256", hashlib.sha256(wire.encode()).hexdigest())
    rows = [{**pair.channels[0], "distance": float(i)} for i, pair in enumerate(pairs)]
    profile = {"exit_status": 0, "rows": rows}
    report = {
        "schema": "native-smoke-v1", "dtype": "f32le", "sample_rate": 48000,
        "profiles": {"google_latest": profile},
    }
    native = replay.native_rows(report, pairs)
    assert replay.compare(rows, native)["channel_differences"] == []
    with pytest.raises(ValueError, match="candidate channel"):
        replay.compare(rows[::-1], native)
    changed = [rows[0], {**rows[1], "distance": 1.0 + 2**-23}]
    unlocalized = replay.compare(changed, None)
    assert not unlocalized["exact_digest_match"]
    assert unlocalized["channel_differences"] is None
    comparison = replay.compare(changed, native)
    assert not comparison["exact_digest_match"]
    assert comparison["channel_differences"] == [{
        "id": "final-1", "channel": 0, "candidate_word": "3f800001",
        "native_word": "3f800000", "absolute_error": 2**-23,
    }]
    for corrupt in (
        changed, rows[::-1], rows[:1], [rows[0], rows[0]],
        [rows[0], {**rows[1], "channel": False}],
        [rows[0], {**rows[1], "estimate_sha256": ZERO}],
    ):
        profile["rows"] = corrupt
        with pytest.raises(ValueError):
            replay.native_rows(report, pairs)


@pytest.mark.parametrize("value", [False, 0, float("nan"), float("inf"), 1e100, 1.0 + 2**-24])
def test_invalid_score(value):
    with pytest.raises(ValueError):
        replay.score_word(value)


def test_output_preflight_precedes_scoring(export, tmp_path, monkeypatch):
    def unexpected_score(pairs, **kwargs):
        pytest.fail("scoring started with an unavailable destination")

    monkeypatch.setattr(replay, "measure", unexpected_score)
    output = tmp_path / "candidate.json"
    output.write_bytes(b"existing")
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "absent")
    for path, error in (
        (output, FileExistsError),
        (dangling, FileExistsError),
        (tmp_path / "missing" / output.name, FileNotFoundError),
        (output / "child", NotADirectoryError),
    ):
        with pytest.raises(error):
            replay.main([*map(str, export), str(path)])
    assert output.read_bytes() == b"existing"
    assert dangling.is_symlink() and not dangling.exists()


def test_exclusive_publication_after_failure_and_race(tmp_path):
    output = tmp_path / "candidate.json"
    with pytest.raises(ValueError):
        with replay.private_output(output) as (stream, _):
            json.dump([1.0, float("nan")], stream, allow_nan=False)
    assert not list(tmp_path.iterdir())
    with pytest.raises(FileExistsError):
        with replay.private_output(output) as (stream, _):
            stream.write("in progress")
            assert not output.exists()
            output.write_bytes(b"winner")
    assert list(tmp_path.iterdir()) == [output]
    assert output.read_bytes() == b"winner"
    output.unlink()
    with replay.private_output(output) as (stream, _):
        stream.write("complete")
    assert output.read_bytes() == b"complete"
    assert output.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("replace_order", [False, True])
def test_batch_publication_rollback_and_retry(tmp_path, monkeypatch, replace_order):
    output = tmp_path / "candidate.json"
    receipt = tmp_path / "candidate.json.batch-order.json"
    link = replay.os.link

    def race(source, destination):
        if destination == output:
            assert receipt.read_bytes() == b"order"
            if replace_order:
                receipt.unlink()
                receipt.write_bytes(b"other order")
            output.write_bytes(b"winner")
        link(source, destination)

    def publish():
        with replay.private_output(output, receipt) as (stream, order):
            stream.write("report")
            order.write("order")

    with monkeypatch.context() as fault:
        fault.setattr(replay.os, "link", race)
        with pytest.raises(FileExistsError):
            publish()
    if replace_order:
        assert receipt.read_bytes() == b"other order"
        receipt.unlink()
    assert list(tmp_path.iterdir()) == [output]
    assert output.read_bytes() == b"winner"

    output.unlink()
    publish()
    assert output.read_bytes() == b"report"
    assert receipt.read_bytes() == b"order"


def test_public_cpu_replay(export, capsys):
    output = export[0].parent / "candidate.json"
    args = [*map(str, export), str(output)]
    replay.main(args)
    report = json.loads(output.read_bytes())
    assert [row["id"] for row in report["rows"]] == ["first-1", "final-1"]
    assert report["channels"] == report["pairs"] == 2
    assert report["benchmark_pairs"] == 0
    assert report["comparison"]["channel_differences"] is None
    assert output.stat().st_mode & 0o077 == 0
    logs = capsys.readouterr()
    assert "Differing channels UNMEASURED" in logs.out
    assert "distance" not in logs.out and "first-1" not in logs.out
    with pytest.raises(FileExistsError):
        replay.main(args)


def test_native_batch_channel_order_and_recovery(tmp_path, monkeypatch, capsys):
    from torchzimtohrli import functional

    export = stage(tmp_path, monkeypatch, 31, stereo=True)
    # Assemble channel expectations from the two published mono observations.
    first, final = replay.CPU_CONTROLS.values()
    layout = [
        ("first-31", [first]), ("left", [first, final]), ("right", [final, first]),
        ("both", [final, final]), ("final-31", [final]),
    ]
    native = [
        {
            "id": name, "channel": index, "samples": 31,
            "reference_sha256": ref, "estimate_sha256": est,
            "distance": struct.unpack(">f", bytes.fromhex(word))[0],
        }
        for name, channels in layout for index, (ref, est, word) in enumerate(channels)
    ]
    source = tmp_path / "native.json"
    source.write_text(json.dumps({
        "schema": "native-smoke-v1", "dtype": "f32le", "sample_rate": 48000,
        "profiles": {"google_latest": {"exit_status": 0, "rows": native}},
    }))
    monkeypatch.setattr(replay, "GOOGLE_SHA256", replay.score_digest(native))

    rotated = [
        {"shape": [2, 1, 31], "indices": [4, 0]},
        {"shape": [3, 2, 31], "indices": [2, 3, 1]},
    ]

    def run(name, mode="--native-batches", expected_calls=rotated):
        output = tmp_path / name
        replay.main([*map(str, export), str(output), mode, str(source)])
        report = json.loads(output.read_bytes())
        assert report["schema"] == "torch-cpu-controls-v1" and report["benchmark_pairs"] == 0
        assert (report["pairs"], report["channels"]) == (5, 8)
        assert report["comparison"] == replay.compare(report["rows"], native)
        receipt = tmp_path / (name + ".batch-order.json")
        if mode == "--native-batches":
            assert receipt.stat().st_mode & 0o077 == 0
            assert json.loads(receipt.read_bytes()) == {
                "schema": "torch-cpu-batch-order-v1",
                "inventory_sha256": replay.INVENTORY_SHA256,
                "candidate_score_sha256": replay.score_digest(report["rows"]),
                "calls": expected_calls,
            }
        else:
            assert not receipt.exists()
        return report

    blocked = tmp_path / "blocked.batch-order.json"
    blocked.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        run("blocked")
    assert blocked.read_bytes() == b"existing" and not (tmp_path / "blocked").exists()

    single = run("single", "--native")
    baseline = run("baseline")
    assert capsys.readouterr().out.count("Permuted CPU batches 2") == 1
    for report in (single, baseline):
        # CPU words can drift. The two native controls have distinct score order.
        d = [row["distance"] for row in report["rows"]]
        assert max(d[0], d[1], d[4]) < min(d[2], d[3], d[5], d[6], d[7])

    # Restored channel order alone cannot expose an omitted rotation.
    with monkeypatch.context() as fault:
        fault.setattr(replay, "permuted_batches", lambda pairs: [[0, 4], [1, 2, 3]])
        unrotated = run("unrotated", expected_calls=[
            {"shape": [2, 1, 31], "indices": [0, 4]},
            {"shape": [3, 2, 31], "indices": [1, 2, 3]},
        ])
    assert unrotated["rows"] == baseline["rows"]

    score = functional.zimtohrli
    calls = []

    def swap_channels(preds, target, fs):
        calls.append(tuple(preds.shape))
        result = score(preds, target, fs)
        if preds.shape[1] == 2:
            # The first pair after rotating [left, right, both] is right.
            assert preds[0, 0, -1] == -0.75 and target[0, 1, 0] == 0.75
            result[0] = result[0].flip(0)
        return result

    with monkeypatch.context() as fault:
        fault.setattr(functional, "zimtohrli", swap_channels)
        changed = run("changed")
    assert calls == [(2, 1, 31), (3, 2, 31)]
    differences = changed["comparison"]["channel_differences"]
    right = [row for row in differences if row["id"] == "right"]
    assert [(row["channel"], row["native_word"]) for row in right] == [
        (0, "3c6e37c0"), (1, "3b9dca00"),
    ]
    assert [row["candidate_word"] for row in right] == [
        replay.score_word(baseline["rows"][i]["distance"]) for i in (4, 3)
    ]
    restored = run("restored")
    assert restored["rows"] == baseline["rows"]
    assert restored["comparison"] == baseline["comparison"]


def test_cpu_identity_limits_free_form_text():
    info = [
        "processor : 0", "cpu family : 6", "model : 85", "model name : private",
        "serial : private", "", "model : 99",
    ]
    assert replay.cpu_identity("x86_64", "AVX512", "2.14.1+cpu", info) == {
        "machine": "x86_64", "cpu_dispatch": "AVX512", "torch": "2.14.1+cpu",
        "cpu_family": 6, "cpu_model": 85,
    }
    assert replay.cpu_identity("private", "AVX2 private", "2.14.1+private", [
        "cpu family : private", "model : 85 private",
    ]) == {
        "machine": "UNKNOWN", "cpu_dispatch": "UNKNOWN", "torch": "UNKNOWN",
        "cpu_family": None, "cpu_model": None,
    }


def test_published_cpu_differences_and_recovery(tmp_path, monkeypatch):
    inventory, directory = stage(tmp_path, monkeypatch, 31)
    path = directory / "final-31.json"
    original = path.read_bytes()
    path.write_bytes(original.replace(b"bf400000", b"3f400000"))
    output = tmp_path / "result.json"
    args = [str(inventory), str(directory), str(output), "--cpu-diagnostic"]
    with pytest.raises(ValueError, match="final-31 estimate SHA-256"):
        replay.main(args)
    assert not output.exists()
    path.write_bytes(original)
    with pytest.raises(SystemExit):
        replay.main([*args, "--native", "unused"])
    assert not output.exists()
    pairs = replay.preflight(inventory, directory, cpu_diagnostic=True)

    def rows(first, final):
        return [
            {**pair.channels[0], "distance": struct.unpack(">f", bytes.fromhex(word))[0]}
            for pair, word in zip(pairs, (first, final), strict=True)
        ]

    native = rows("3b9dca00", "3c6e37c0")
    assert all(row["exact_match"] for row in replay.diagnostic_rows(native))
    for changed, index, error in (
        (rows("3b9dc980", "3c6e37c0"), 0, -(2**-24)),
        (rows("3b9dca00", "3c6e3800"), 1, 2**-24),
    ):
        result = replay.diagnostic_rows(changed)
        assert result[index]["signed_error"] == error
        assert not result[index]["exact_match"] and result[1 - index]["exact_match"]
    for invalid in (native[::-1], native[:1], [{**native[0], "channel": False}, native[1]]):
        with pytest.raises(ValueError):
            replay.diagnostic_rows(invalid)
    assert all(row["exact_match"] for row in replay.diagnostic_rows(native))


def test_public_cpu_diagnostic(tmp_path, monkeypatch, capsys):
    inventory, directory = stage(tmp_path, monkeypatch, 31)
    monkeypatch.setenv("DIAGNOSTIC_PRIVATE_SENTINEL", "private-value")
    output = tmp_path / "diagnostic.json"
    replay.main([str(inventory), str(directory), str(output), "--cpu-diagnostic"])
    report = json.loads(output.read_bytes())
    assert capsys.readouterr() == ("", "")
    assert "private-value" not in output.read_text()
    assert report["schema"] == "torch-cpu-diagnostic-v1" and report["benchmark_pairs"] == 0
    assert report["settings"] == replay.cpu_settings()
    assert [row["id"] for row in report["rows"]] == ["first-31", "final-31"]
    assert [row["native_word"] for row in report["rows"]] == ["3b9dca00", "3c6e37c0"]
