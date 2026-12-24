"""Reader and supplied-drive controls. Native measurements need the staged probe."""

import builtins
import hashlib
import json
import stat
import struct

import pytest

from tools import probe_resonator as probe


def _energy_trace():
    zero, one = "00000000", "3f800000"
    cases = [{
        "rows": [[564] + [zero] * 10],
        "observed_energy": [[zero] * 128 for _ in range(2)],
        "derived_energy": [[zero] * 128 for _ in range(2)],
        "observed_carry": [zero] * 128,
    } for _ in probe.CASES]
    delayed = cases[2]
    delayed["frames_sha256"] = "0" * 64
    for field in ("x_before", "drive"):
        delayed["rows"][0][probe.FIELDS.index(field)] = one
    delayed["observed_carry"][0] = one
    delayed["observed_energy"][1][0] = delayed["derived_energy"][1][0] = one
    return {
        "cases": cases,
        "reset_control": {
            "case": "delayed", "fault": "reset_resonator", "sample": 564, "field": "x_before",
            "expected": one, "observed": zero,
            "energy_sha256": hashlib.sha256(struct.pack("<512xf508x", 1.0)).hexdigest(),
        },
        "native_carry_control": {
            "case": "delayed", "fault": "drop_carry", "field": "observed_carry",
            "step": 0, "band": 0, "observed": zero, "predicted": one,
            "energy": {"step": 1, "band": 0, "observed": zero, "predicted": one},
            "altered_frames_sha256": "1" * 64,
        },
    }


def test_native_energy_needs_direct_observations_and_both_controls():
    trace = _energy_trace()
    cases, zero = trace["cases"], "00000000"
    delayed = cases[2]
    frames, carry = probe.energy_observations(trace)
    assert frames[2][1][0] == carry[2][0] == 1.0
    for target, field, bad in (
        (delayed, "observed_energy", []),
        (delayed, "derived_energy", cases[0]["derived_energy"]),
        (delayed, "observed_carry", [zero] * 127),
        (delayed, "observed_carry", ["7f800000"] * 128),
        (trace["reset_control"], "energy_sha256", "0" * 64),
        (trace["native_carry_control"], "band", False),
        (trace["native_carry_control"], "step", False),
        (trace["native_carry_control"]["energy"], "step", True),
        (trace["native_carry_control"]["energy"], "band", False),
        (trace["native_carry_control"]["energy"], "step", 0),
    ):
        saved = target[field]
        target[field] = bad
        with pytest.raises(ValueError):
            probe.energy_observations(trace)
        target[field] = saved
        assert probe.energy_observations(trace) == (frames, carry)


def test_supplied_drive_masks_last_sample_but_exposes_earlier_injection():
    # The upstream waveform is deliberately nonzero. Only the supplied drive
    # can predict zero energy until we inject the earlier sample.
    silent = (0.0,) * 7
    impulse = (*silent[:-1], 1.0)
    decoded = [([1.0] * 565, [silent] * 565) for _ in probe.CASES]
    delayed = decoded[2][1]
    delayed[-1] = impulse
    observations = ([[[0.0] * 128] * 2] * 5, [[0.0] * 128] * 5)
    original = probe.measure_energy(decoded, observations)
    assert original == ({
        "frames": 1280, "frames_different": 0, "frames_max_abs": 0.0,
        "carry": 640, "carry_different": 0, "carry_max_abs": 0.0,
    }, {"frames": None, "carry": None})
    delayed[0] = impulse
    summary, first = probe.measure_energy(decoded, observations)
    for field in ("frames", "carry"):
        assert summary[field + "_different"] > 0 and summary[field + "_max_abs"] > 0
        assert first[field]["case"] == "delayed" and first[field]["band"] == 0
        assert first[field]["native"] == "00000000" != first[field]["torch"]
    assert first["frames"]["step"] == 0
    delayed[0] = silent
    assert probe.measure_energy(decoded, observations) == original


def _reader_stage():
    # Synthetic CLI fixture only. Use the actual front end to reach the
    # energy export, with deliberately different placeholder energy words.
    import torch
    from torchzimtohrli._resonator import trace_drive

    stage = _energy_trace()
    stage.update(probe.PINS, fields=probe.FIELDS)
    signal = torch.zeros(len(probe.CASES), 565, dtype=torch.float32)
    for row, (_, index, gain) in zip(signal, probe.CASES, strict=True):
        row[index] = gain
    u, v, x, y, drive = trace_drive(signal)
    zero = torch.zeros_like(signal)
    values = torch.stack((
        signal, torch.cat((signal[:, 31:], zero[:, :31]), 1), u, v,
        torch.cat((zero[:, :1], x[:, :-1]), 1), torch.cat((zero[:, :1], y[:, :-1]), 1),
        x, y, drive, zero,
    ), dim=-1)
    for lane, (name, index, gain) in enumerate(probe.CASES):
        stage["cases"][lane].update(
            id=name, impulse=[index, gain],
            input_sha256=hashlib.sha256(struct.pack("<565f", *signal[lane].tolist())).hexdigest(),
            rows=[[i, *(struct.pack(">f", z).hex() for z in row)]
                  for i, row in enumerate(values[lane].tolist())],
        )
    stage["control"] = {
        "case": "delayed", "fault": "omit_linear", "sample": 0,
        "drive": drive[2, 0].item(), "altered_drive": x[2, 0].item(),
        "altered_frames_sha256": "1" * 64,
    }
    for key, lane in (("expected", 2), ("observed", 0)):
        stage["reset_control"][key] = stage["cases"][lane]["rows"][-1][probe.FIELDS.index("x_before")]
    return stage, drive


def test_private_energy_words_cli(tmp_path, capsys, monkeypatch):
    from torchzimtohrli import _filterbank as bank

    stage, drive = _reader_stage()
    words = tmp_path / "private-words"
    difference = tmp_path / "private-difference"
    args = [str(tmp_path), "--energy-words", str(words)]
    assert probe.main([*args, "--difference", str(words)]) == 2 and not words.exists()
    assert capsys.readouterr().out == "BLOCKED: private outputs need separate destinations\n"

    def save():
        raw = json.dumps(stage).encode()
        digest = hashlib.sha256(raw).hexdigest()
        (tmp_path / "v07-v08.json").write_bytes(raw)
        (tmp_path / "smoke.json").write_text(json.dumps({
            "schema": "native-smoke-v1", "build": {"google_dispatch": "Highway static SSE2"},
            "filter_sha256": digest,
        }))
        return digest

    stage["native_carry_control"]["band"] = False
    save()
    assert probe.main(args) == 2 and not words.exists()
    assert "invalid native filter stage" in capsys.readouterr().out
    stage["native_carry_control"]["band"] = 0

    row = stage["cases"][0]["rows"][0]
    row[probe.FIELDS.index("drive")] = "3f800000"
    save()
    assert probe.main([*args, "--difference", str(difference)]) == 1
    assert not words.exists() and json.loads(difference.read_bytes())["expected"] == "3f800000"
    assert capsys.readouterr().out == "FAIL whole silence 0 drive\n"
    row[probe.FIELDS.index("drive")] = "00000000"
    digest = save()
    frame_energy = bank.frame_energy
    with monkeypatch.context() as fault:
        fault.setattr(bank, "frame_energy", lambda *a, **kw: frame_energy(*a, **kw).double())
        assert probe.main(args) == 1 and not words.exists()
        assert capsys.readouterr().out.splitlines()[-1] == "FAIL supplied frames layout"
    assert probe.main([str(tmp_path)]) == 0
    baseline = capsys.readouterr().out.splitlines()
    assert len(baseline) == 2 and baseline[1].startswith("CPU_FRAME_ENERGY ")

    words.write_bytes(b"keep")
    assert probe.main(args) == 2 and words.read_bytes() == b"keep"
    # A taken destination blocks the run before any scoring.
    assert capsys.readouterr().out == "BLOCKED: could not publish the private energy record\n"
    words.unlink()
    difference.unlink()
    difference.write_bytes(b"keep")
    assert probe.main([*args, "--difference", str(difference)]) == 0
    assert difference.read_bytes() == b"keep"
    assert capsys.readouterr().out.startswith("WARN: could not save the private diagnostic\nPASS")
    words.unlink()
    assert probe.main([*args, "--difference", str(tmp_path / "PRIVATE-WORDS")]) == 2
    assert capsys.readouterr().out == "BLOCKED: private outputs need separate destinations\n"

    def fail(*args, **kwargs):
        raise ValueError("private detail")

    with monkeypatch.context() as fault:
        fault.setattr(bank, "frame_energy", fail)
        assert probe.main([str(tmp_path)]) == 1
        output = capsys.readouterr().out
        assert output.splitlines()[-1] == "FAIL scoring raised ValueError"
        assert "private detail" not in output

    for control, key in (("control", "sample"), ("reset_control", "sample")):
        value = stage[control][key]
        stage[control][key] = float(value)
        save()
        assert probe.main([str(tmp_path)]) == 2
        assert "invalid native filter stage" in capsys.readouterr().out
        stage[control][key] = value
    digest = save()
    measured = tmp_path / "private-observation"
    assert probe.main([*args, "--difference", str(measured)]) == 0
    assert json.loads(measured.read_bytes())["status"] == "MEASURED"
    raw = words.read_bytes()
    assert stat.S_IMODE(words.stat().st_mode) == 0o600
    assert capsys.readouterr().out.splitlines() == [
        *baseline, "CPU_ENERGY_SHA256 " + hashlib.sha256(raw).hexdigest(),
    ]
    coeff = bank._coefficients(drive.device)
    _, state = bank._process(drive[:, :564], bank._initial_state(drive, coeff), coeff)
    frames = bank.frame_energy(drive)

    def encode(row):
        return [struct.pack(">f", value).hex() for value in row.tolist()]

    assert json.loads(raw) == {
        "schema": "torch-supplied-energy-v1", "filter_sha256": digest,
        "cases": [
            {"id": case[0], "frames": [encode(row) for row in frames[i]],
             "carry": encode(state.current[i])}
            for i, case in enumerate(probe.CASES)
        ],
    }


def test_unavailable_environment_blocks_before_scoring(tmp_path, capsys, monkeypatch):
    stage, _ = _reader_stage()
    raw = json.dumps(stage).encode()
    (tmp_path / "v07-v08.json").write_bytes(raw)
    smoke = tmp_path / "smoke.json"
    smoke.write_text(json.dumps({
        "schema": "native-smoke-v1", "build": {"google_dispatch": "Highway static SSE2"},
        "filter_sha256": hashlib.sha256(raw).hexdigest(),
    }))
    blocked = "BLOCKED: native stage or Torch environment unavailable\n"
    real_import = builtins.__import__
    # A missing shared library makes `import torch` raise OSError.
    for kind in (ImportError, OSError, RuntimeError):
        def broken(name, *args, **kwargs):
            if name == "torch":
                raise kind("private library path")
            return real_import(name, *args, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(builtins, "__import__", broken)
            assert probe.main([str(tmp_path)]) == 2
        assert capsys.readouterr().out == blocked

    # Python 3.11 reports a symlink loop from resolve() as RuntimeError.
    def loop(self, *args, **kwargs):
        raise RuntimeError(f"Symlink loop from {self}")

    outputs = ["--difference", str(tmp_path / "a"), "--energy-words", str(tmp_path / "b")]
    with monkeypatch.context() as fault:
        fault.setattr(probe.Path, "resolve", loop)
        assert probe.main([str(tmp_path), *outputs]) == 2
    assert capsys.readouterr().out == blocked

    # Deep nesting is a bad stage on every Python, whether or not it parses.
    smoke.write_text("[" * 100_000 + "]" * 100_000)
    assert probe.main([str(tmp_path)]) == 2
    assert capsys.readouterr().out == "BLOCKED: invalid native filter stage or operands\n"
