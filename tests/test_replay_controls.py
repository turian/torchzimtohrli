"""Check the replay wire contract on two existing one-sample v1 controls."""

import hashlib
import json
import struct

import pytest

from tools import replay_controls as replay

# First two entries in the independent inventory, including their exact sample words.
ZERO = "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119"
POS = "9a8208635e00348ab64aac2b759e76391fd47089e9a749bbcec770d9eb5c6421"
NEG = "accdb4bb2acbc6f54c90bfd9199701013573082c919461ac70872e410a4bd44d"


@pytest.fixture
def export(tmp_path, monkeypatch):
    def array(word, digest):
        return {
            "dtype": "f32", "axes": ["channel", "sample"], "origin": [0, 0],
            "shape": [1, 1], "valid": [1, 1], "sha256": digest, "words": [word],
        }

    directory = tmp_path / "inputs"
    directory.mkdir()
    inventory = tmp_path / "v1.json"
    cases = []
    for name, ref, est in (
        ("first-1", array("3f400000", POS), array("00000000", ZERO)),
        ("final-1", array("00000000", ZERO), array("bf400000", NEG)),
    ):
        cases.append({
            "id": name, "shape": [1, 1],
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


def test_order_and_bytes(export):
    first, final = replay.preflight(*export)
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
    assert replay.score_digest(rows) == expected
    assert replay.score_digest(rows[::-1]) != expected
    rows[1]["distance"] = 0.0
    positive = "330604bd5387d8577ca6f731599853c139fdf02ee53c751eaf09ac6e86d3b7f3"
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
    def unexpected_score(pairs):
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
        with replay.private_output(output) as stream:
            json.dump([1.0, float("nan")], stream, allow_nan=False)
    assert not list(tmp_path.iterdir())
    with pytest.raises(FileExistsError):
        with replay.private_output(output) as stream:
            stream.write("in progress")
            assert not output.exists()
            output.write_bytes(b"winner")
    assert list(tmp_path.iterdir()) == [output]
    assert output.read_bytes() == b"winner"
    output.unlink()
    with replay.private_output(output) as stream:
        stream.write("complete")
    assert output.read_bytes() == b"complete"
    assert output.stat().st_mode & 0o077 == 0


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
