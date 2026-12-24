"""Check the inputs-only replay observers against the installed functions they record."""

import hashlib
import importlib.util
import json
from pathlib import Path
import struct

import torch

from torchzimtohrli import _filterbank, _resonator, zimtohrli


def load(name):
    path = Path(__file__).resolve().parents[1] / f"tools/verification/{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encode(row):
    return [struct.pack(">f", x).hex() for x in row.tolist()]


def test_controls_keep_call_order_roles_and_input_bytes(tmp_path):
    observer = load("observe_controls")
    torch.manual_seed(0)
    pairs = {name: torch.rand(2, 2, 700) - 0.5 for name in ("a", "b")}
    for name, (reference, estimate) in pairs.items():
        (tmp_path / f"{name}.json").write_text(json.dumps({
            role: {"shape": [2, 700], "words": encode(wave.flatten())}
            for role, wave in (("reference", reference), ("estimate", estimate))
        }))

    def score(name):
        reference, estimate = pairs[name]
        return zimtohrli(estimate, reference, fs=48000).tolist()

    assert score("a") != score("b")
    single = observer.observe({"batched": False, "calls": [["a"], ["b"]]}, tmp_path)["calls"]
    assert [call["distances"] for call in single] == [score("a"), score("b")]
    assert single[0]["shape"] == [2, 700]
    for i, role in enumerate(("reference", "estimate")):
        lane = pairs["a"][i, 1]
        raw = struct.pack("<700f", *lane.tolist())
        assert single[0][role + "_sha256"][1] == hashlib.sha256(raw).hexdigest()

    (batch,) = observer.observe({"batched": True, "calls": [["b", "a"]]}, tmp_path)["calls"]
    assert batch["shape"] == [2, 2, 700]
    assert batch["output_shape"] == [2, 2]
    assert batch["distances"] == score("b") + score("a")


def test_resonator_records_each_operand_and_split():
    observer = load("observe_resonator")
    waves = torch.zeros(2, 565)
    waves[0, 31] = 1
    waves[1, 564] = -0.25
    trace = _resonator.trace_drive(waves)
    recipe = {"waveforms": [encode(w) for w in waves], "widths": [[565], [1, 30, 1, 531, 1, 1]]}
    expected = {
        "reso_fir": trace.resonator_fir, "linear_fir": trace.linear_fir,
        "x_after": trace.acc0, "y_after": trace.acc1, "drive": trace.drive,
    }
    for schedule in observer.observe(recipe):
        assert schedule == {field: observer.words(value) for field, value in expected.items()}

    drive = trace.drive
    changed = drive.clone()
    changed[:, -1] = 0
    recipe = {
        "drives": [encode(d) for d in drive], "widths": [1, 30, 1, 531, 1],
        "tails": [encode(drive[:, -1]), encode(changed[:, -1])],
    }
    result = observer.observe(recipe)
    frames = [observer.words(_filterbank.frame_energy(d)) for d in (drive, changed)]
    assert result["frames"] == frames[0]
    assert result["split_frames"] == frames
    assert len(result["carry"]) == 2 and len(result["carry"][0]) == 128
