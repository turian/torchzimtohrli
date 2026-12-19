"""Deterministic CPU checks for dense, cancelling, and chunk-crossing 32-tap FIR traces."""

import hashlib
import json
import math
import stat
import struct

import pytest
import torch

from tools import probe_resonator as probe
from torchzimtohrli import _resonator


def test_dense_fir_constants_match_resonator_module():
    assert probe._RESONATOR_TAPS == _resonator._RESONATOR
    assert probe._LINEAR_TAPS == _resonator._LINEAR
    assert probe._MUL0 == _resonator._MUL0
    assert probe._MUL1 == _resonator._MUL1
    assert probe._DEFAULT_CHUNK == _resonator._DEFAULT_CHUNK


def test_dense_fir_case_builders_cover_required_regimes():
    cases = probe.dense_fir_cases()
    ids = [c["id"] for c in cases]
    assert ids == [
        "two_term_cross_group",
        "dense_broadband",
        "alternating_sign_cancelling",
        "near_cancelling_final_reduction",
        "chunk_crossing",
    ]
    by_id = {c["id"]: c for c in cases}

    for case in cases:
        samples = case["samples"]
        assert len(samples) == case["length"]
        assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in samples)
        packed = struct.pack(f"<{len(samples)}f", *samples)
        assert case["input_sha256"] == hashlib.sha256(packed).hexdigest()
        # Every schedule sums to the exact case length.
        schedule_map = dict(case["schedules"])
        assert set(schedule_map) == {"whole", "default_chunk", "split"}
        for widths in schedule_map.values():
            assert sum(widths) == case["length"]
            assert all(w >= 1 for w in widths)

    assert by_id["two_term_cross_group"]["max_active_terms"] >= 2
    for dense_id in (
        "dense_broadband",
        "alternating_sign_cancelling",
        "near_cancelling_final_reduction",
        "chunk_crossing",
    ):
        assert by_id[dense_id]["max_active_terms"] == 32

    assert by_id["chunk_crossing"]["length"] == _resonator._DEFAULT_CHUNK + 64
    assert dict(by_id["chunk_crossing"]["schedules"])["default_chunk"] == [
        _resonator._DEFAULT_CHUNK,
        64,
    ]
    # Determinism across repeated calls.
    assert [c["input_sha256"] for c in probe.dense_fir_cases()] == [
        c["input_sha256"] for c in cases
    ]


def test_dense_fir_local_replay_and_reduction_tree_negative_control(monkeypatch):
    report = probe.compare_dense_fir_local()
    assert report["schema"] == probe.DENSE_FIR_SCHEMA
    assert report["observation_origin"] == "diagnostic_replay"
    assert report["reference_model_origin"] == "independent_reconstruction"
    assert report["native_cpp_comparison"] == "UNMEASURED"
    assert report["ok"] is True
    assert report["first_mismatch"] is None

    by_id = {row["id"]: row for row in report["cases"]}
    for row in report["cases"]:
        assert row["chunk_invariance_exact"] is True
        assert row["dot32_tree_exact"] is True
    # Near-cancelling final reduction stresses catastrophic cancellation.
    assert by_id["near_cancelling_final_reduction"]["max_cancellation_ratio"] > 1000.0

    # Prepare the 5 original sparse single-impulse cases to show their blind spot.
    sparse_waveforms = torch.zeros(len(probe.CASES), probe.SAMPLES, dtype=torch.float32)
    for lane, (_, idx, gain) in enumerate(probe.CASES):
        sparse_waveforms[lane, idx] = gain
    sparse_baseline = _resonator.trace_drive(sparse_waveforms)

    # Planted negative control 1: replace _dot32's 8-lane tree with sequential
    # left-to-right summation. Sparse single-impulse cases remain numerically
    # identical, while dense/cancelling cases immediately detect the mutation.
    def left_to_right_dot32(windows, taps):
        products = windows * taps
        acc = products[..., 0]
        for k in range(1, 32):
            acc = acc + products[..., k]
        return acc

    with monkeypatch.context() as patch:
        patch.setattr(_resonator, "_dot32", left_to_right_dot32)
        sparse_mutated = _resonator.trace_drive(sparse_waveforms)
        for base_field, mut_field in zip(sparse_baseline, sparse_mutated, strict=True):
            assert torch.equal(base_field, mut_field)

        mutated_report = probe.compare_dense_fir_local()
        assert mutated_report["ok"] is False
        assert mutated_report["first_mismatch"] is not None
        assert mutated_report["first_mismatch"]["kind"] == "dot32_tree_mismatch"
        mut_by_id = {row["id"]: row for row in mutated_report["cases"]}
        assert mut_by_id["near_cancelling_final_reduction"]["dot32_tree_exact"] is False

    # Planted negative control 2: corrupt chunked execution while keeping "whole" intact.
    orig_run = _resonator._run

    def drop_chunk_carry(chunks, template, traces):
        parts = list(chunks)
        if len(parts) > 1:
            parts[1] = parts[1].clone()
            parts[1][:, 0] = 0.0
        return orig_run(parts, template, traces)

    with monkeypatch.context() as patch:
        patch.setattr(_resonator, "_run", drop_chunk_carry)
        chunk_broken = probe.compare_dense_fir_local()
        assert chunk_broken["ok"] is False
        assert chunk_broken["first_mismatch"] is not None
        assert chunk_broken["first_mismatch"]["kind"] == "chunk_invariance"

    # Positive restoration control.
    restored = probe.compare_dense_fir_local()
    assert restored["ok"] is True
    assert restored["first_mismatch"] is None


def _synthetic_dense_fir_trace(model="sse2_4wide"):
    """Reconstruct the recorder layout with either reduction order."""
    trace = {
        **probe.DENSE_FIR_PINS,
        "fields": list(probe.DENSE_FIR_FIELDS),
        "cases": [],
    }
    for case in probe.dense_fir_cases():
        rows = probe.reference_fir_trace(case["samples"], model=model)
        trace["cases"].append({
            "id": case["id"],
            "length": case["length"],
            "input_sha256": case["input_sha256"],
            "rows": [
                [t, *(probe._f32_hex(val) for val in row)]
                for t, row in enumerate(rows)
            ],
        })
    trace["controls"] = [
        {"case": "two_term_cross_group", "fault": "omit_linear", "sample": 0,
         "field": "drive", "original": "3edc112b", "altered": "bc6dc493"},
        {"case": "two_term_cross_group", "fault": "reset_resonator", "sample": 1,
         "field": "x_after", "original": "bc221ce3", "altered": "3b7d40f0"},
    ]
    return trace


def _stage_dense(path, trace):
    raw = json.dumps(trace).encode()
    path.write_bytes(raw)
    smoke = {
        "schema": "native-smoke-v1",
        "build": {"google_dispatch": "Highway static SSE2"},
        "dense_fir_sha256": hashlib.sha256(raw).hexdigest(),
    }
    path.with_name("smoke.json").write_text(json.dumps(smoke), encoding="utf-8")


def test_dense_fir_reconstruction_matches_native_pins_and_exposes_first_ulp(tmp_path, capsys):
    path = tmp_path / "dense-fir.json"
    trace = _synthetic_dense_fir_trace()
    _stage_dense(path, trace)
    # The loader checks all five native hashes from the independent SSE2 run.
    loaded = probe.load_dense_fir_trace(path)
    report = probe.compare_dense_fir_trace(loaded)
    first = report["first_mismatch"]
    assert not report["ok"]
    assert first["case"] == "two_term_cross_group"
    assert first["sample"] == 9 and first["field"] == "linear_fir"
    assert (first["native"], first["torch"], first["ulp_diff"]) == ("3f9c16f8", "3f9c16f9", 1)
    assert probe.main(["--dense-fir-trace", str(path)]) == 1
    capsys.readouterr()

    # Even a new smoke receipt cannot turn the eager tree into a native result.
    _stage_dense(path, _synthetic_dense_fir_trace("dot32_tree"))
    with pytest.raises(ValueError, match="native words mismatch"):
        probe.load_dense_fir_trace(path)
    assert probe.main(["--dense-fir-trace", str(path)]) == 2


def test_dense_fir_native_trace_loader_comparison_and_controls(tmp_path, capsys, monkeypatch):
    # Isolate the ULP policy with a synthetic exact baseline and one planted
    # mutation. Only this test substitutes its own known word digests.
    def pin_fixture(fixture):
        for case in fixture["cases"]:
            words = b"".join(
                bytes.fromhex(word)[::-1] for row in case["rows"] for word in row[1:]
            )
            monkeypatch.setitem(
                probe.DENSE_FIR_WORDS_SHA256, case["id"], hashlib.sha256(words).hexdigest()
            )

    trace = _synthetic_dense_fir_trace("dot32_tree")
    pin_fixture(trace)
    trace_path = tmp_path / "dense-fir.json"
    _stage_dense(trace_path, trace)

    loaded = probe.load_dense_fir_trace(trace_path)
    result = probe.compare_dense_fir_trace(loaded, max_ulp_tol=0)
    assert result["ok"] is True
    assert result["observation_origin"] == "diagnostic_replay"
    assert result["native_cpp_comparison"] == "MEASURED"
    assert result["first_mismatch"] is None
    assert all(row["different_words"] == 0 and row["max_ulp_diff"] == 0 for row in result["cases"])

    # CLI --dense-fir-trace passes with rc == 0.
    assert probe.main(["--dense-fir-trace", str(trace_path)]) == 0
    cli_out = capsys.readouterr().out
    assert cli_out.startswith("DENSE_FIR_NATIVE ")
    assert json.loads(cli_out.removeprefix("DENSE_FIR_NATIVE "))["ok"] is True

    # Planted negative control A: 1-ULP mismatch in linear_fir on near_cancelling_final_reduction.
    mutated = json.loads(json.dumps(trace))
    target_case = next(
        c for c in mutated["cases"] if c["id"] == "near_cancelling_final_reduction"
    )
    orig_word = target_case["rows"][0][2]  # field index 2 = linear_fir
    bits = int(orig_word, 16)
    if bits in (0x00000000, 0x80000000):
        bumped_bits = 0x00000001
    elif bits & 0x80000000:
        bumped_bits = bits - 1
    else:
        bumped_bits = bits + 1
    bumped_word = f"{bumped_bits:08x}"
    assert bumped_word != orig_word
    target_case["rows"][0][2] = bumped_word
    bumped_path = tmp_path / "dense-fir-bumped.json"
    pin_fixture(mutated)
    _stage_dense(bumped_path, mutated)

    loaded_bumped = probe.load_dense_fir_trace(bumped_path)
    strict_res = probe.compare_dense_fir_trace(loaded_bumped, max_ulp_tol=0)
    assert strict_res["ok"] is False
    mismatch = strict_res["first_mismatch"]
    assert mismatch is not None
    assert mismatch["kind"] == "native_mismatch"
    assert mismatch["case"] == "near_cancelling_final_reduction"
    assert mismatch["sample"] == 0
    assert mismatch["field"] == "linear_fir"
    assert mismatch["ulp_diff"] == 1
    assert probe.main(["--dense-fir-trace", str(bumped_path)]) == 1
    capsys.readouterr()

    # With max_ulp_tol=1, a 1-ULP difference is accepted while still recorded in stats.
    tolerant_res = probe.compare_dense_fir_trace(loaded_bumped, max_ulp_tol=1)
    assert tolerant_res["ok"] is True
    assert probe.main(["--dense-fir-trace", str(bumped_path), "--max-ulp-tol", "1"]) == 0
    capsys.readouterr()

    # Planted negative controls B-D: bad provenance pin, bad input hash, nonfinite word.
    pin_fixture(trace)
    for mutator, pattern in (
        (lambda d: d.update(google_dispatch="AVX2"), "provenance pin"),
        (lambda d: d["cases"][0].update(input_sha256="0" * 64), "input mismatch"),
        (lambda d: d["cases"][0]["rows"][0].__setitem__(1, "7fc00000"), "nonfinite"),
    ):
        bad = json.loads(json.dumps(trace))
        mutator(bad)
        bad_path = tmp_path / "bad.json"
        _stage_dense(bad_path, bad)
        with pytest.raises(ValueError, match=pattern):
            probe.load_dense_fir_trace(bad_path)
        assert probe.main(["--dense-fir-trace", str(bad_path)]) == 2
        capsys.readouterr()


def test_dense_fir_blocks_malformed_or_unbound_traces(tmp_path, capsys):
    path = tmp_path / "dense-fir.json"
    receipt = tmp_path / "smoke.json"
    trace = _synthetic_dense_fir_trace()

    def blocked():
        assert probe.main(["--dense-fir-trace", str(path)]) == 2
        assert capsys.readouterr().out.startswith("BLOCKED:")

    for invalid in ([], None, "trace"):
        _stage_dense(path, invalid)
        blocked()
    for mutate in (
        *(lambda d, key=key: d.pop(key) for key in (
            "source_sha256", "header_sha256", "probe_sha256", "instrumented_sha256", "controls"
        )),
        lambda d: d.update(probe_sha256="0" * 64),
        lambda d: d["cases"].__setitem__(1, []),
        lambda d: d["controls"][0].update(altered="3edc112b"),
        lambda d: d["controls"][1].update(altered="00000000"),
        lambda d: d["controls"][1].update(sample=True),
        lambda d: d["cases"][0]["rows"][0].__setitem__(5, "3edc112c"),
    ):
        modified = json.loads(json.dumps(trace))
        mutate(modified)
        _stage_dense(path, modified)
        blocked()

    _stage_dense(path, trace)
    path.write_bytes(path.read_bytes() + b" ")
    blocked()
    _stage_dense(path, trace)
    receipt.unlink()
    blocked()
    for invalid in ("[]", '{"build": null}', '{"build": {}, "build": {}}', '{"x": NaN}'):
        receipt.write_text(invalid, encoding="utf-8")
        blocked()
    _stage_dense(path, trace)
    smoke = json.loads(receipt.read_bytes())
    smoke["build"]["google_dispatch"] = "AVX2"
    receipt.write_text(json.dumps(smoke), encoding="utf-8")
    blocked()
    _stage_dense(path, trace)
    loaded = probe.load_dense_fir_trace(path)
    assert loaded["smoke_sha256"] == hashlib.sha256(receipt.read_bytes()).hexdigest()


def test_dense_fir_cli_check_and_input_export(tmp_path, capsys):
    assert probe.main(["--dense-fir-check"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("DENSE_FIR_LOCAL ")
    parsed = json.loads(out.removeprefix("DENSE_FIR_LOCAL "))
    assert parsed["ok"] is True
    assert parsed["native_cpp_comparison"] == "UNMEASURED"
    assert parsed["observation_origin"] == "diagnostic_replay"

    dest = tmp_path / "dense-inputs.json"
    assert probe.main(["--dump-dense-fir-inputs", str(dest)]) == 0
    export_out = capsys.readouterr().out.strip()
    assert export_out.startswith("DENSE_FIR_INPUTS_SHA256 ")
    assert stat.S_IMODE(dest.stat().st_mode) == 0o600
    payload = json.loads(dest.read_bytes())
    assert payload["schema"] == probe.DENSE_FIR_INPUTS_SCHEMA
    assert payload["observation_origin"] == "independent_reconstruction"
    assert len(payload["cases"]) == 5

    # Refuses to overwrite existing destination.
    assert probe.main(["--dump-dense-fir-inputs", str(dest)]) == 2
    capsys.readouterr()
