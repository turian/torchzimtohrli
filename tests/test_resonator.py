"""Independent operand checks for the FIRs and carried two-state recurrence."""

import hashlib
import json
import stat
import struct

import pytest
import torch

from torchzimtohrli import _resonator
from torchzimtohrli._resonator import _resonate, _run, drive, trace_drive


def test_forward_lookahead_and_both_kernels():
    # An impulse at t=31 exposes taps 31 through 0 in that order. These
    # digests come from the pinned header. See docs/resonator.md#deriving-the-tap-digests.
    signal = torch.zeros(1, 32)
    signal[0, -1] = 1
    trace = trace_drive(signal, chunk_size=7)
    expected = (
        "d195a8464bb8e0ed2d4a6a69ad4506ca869ddda0ce6479cabf6b95d81cd21f4d",
        "4fcbf95db61ea7e0d053e86e0844e97546eee0ab7b516480122e1d6c91f7bed6",
    )
    for fir, digest in zip((trace.resonator_fir, trace.linear_fir), expected, strict=True):
        words = struct.pack("<32f", *fir[0].flip(0).tolist())
        assert hashlib.sha256(words).hexdigest() == digest


def test_first_impulse_and_isolated_state_replay():
    # Apply the published source coefficients to [1, 0, ...], rounding each
    # product and sum to binary32 separately. Only t=0 sees the linear FIR.
    signal = torch.tensor([[1.0, 0, 0, 0, 0, 0]])
    trace = trace_drive(signal, chunk_size=2)
    expected_x = torch.tensor([[
        -0.007624706719070673, -0.007228937931358814, -0.006685257889330387,
        -0.006010088603943586, -0.005222267005592585, -0.004342555999755859,
    ]])
    expected_y = torch.tensor([[
        -0.007624706719070673, -0.014853645116090775, -0.021538902074098587,
        -0.02754899114370346, -0.03277125954627991, -0.03711381554603577,
    ]])
    assert torch.equal(trace.acc0, expected_x)
    assert torch.equal(trace.acc1, expected_y)
    assert trace.drive[0, 0].item() == -0.20709627866744995
    assert torch.equal(trace.drive[:, 1:], expected_x[:, 1:])

    supplied = torch.tensor([[-0.007624706719070673, 0, 0, 0, 0, 0]])
    zero = torch.zeros(1)
    replay = list(_resonate(supplied, zero, zero))
    assert torch.equal(torch.stack([x for x, _ in replay], dim=1), expected_x)
    # Updating y with the old x leaves y=0 after t=0. The next x already differs.
    stale_x1 = 0.97018703367139569 * supplied[:, 0]
    assert not torch.equal(stale_x1, expected_x[:, 1])


def _predict_delayed_impulse(gain, length):
    """Predict the five trace fields from the header alone for an impulse at t=1."""
    def f32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    a, b = f32(0.97018703367139569), f32(-0.02209312182872265)
    # The first two windows see taps 1 then 0. Later windows see silence.
    r = (0.0039104155534537069, -0.0076247065632976318)
    linear = (0.020092596724127186, -0.19947158175459692)
    gain = f32(gain)
    x = y = 0.0
    rows = []
    for t in range(length):
        u = f32(gain * f32(r[t])) if t < 2 else 0.0
        v = f32(gain * f32(linear[t])) if t < 2 else 0.0
        x = f32(f32(f32(a * x) + f32(b * y)) + u)
        y = f32(y + x)
        rows.append((u, v, x, y, f32(x + v)))
    return rows


def test_gain_sweep_detects_reset_in_streaming_replay(monkeypatch):
    gains = (0.0, -1.0, 0.125, 0.3, 1.0)
    signal = torch.zeros(len(gains), 64)
    signal[:, 1] = torch.tensor(gains)
    expected = torch.tensor([_predict_delayed_impulse(g, 64) for g in gains])

    def replay():
        return torch.stack(trace_drive(signal, chunk_size=32), dim=-1)

    def reset(excitation, x, y):
        return _resonate(excitation, torch.zeros_like(x), torch.zeros_like(y))

    assert torch.equal(replay(), expected)
    with monkeypatch.context() as fault:
        fault.setattr(_resonator, "_resonate", reset)
        broken = replay()
    assert torch.equal(broken[..., :2], expected[..., :2])  # both FIRs survive
    # First mismatch in [sample, lane, field] order is acc0 after one update.
    assert (broken != expected).transpose(0, 1).nonzero()[0].tolist() == [1, 1, 2]
    assert torch.equal(replay(), expected)


@pytest.mark.parametrize("length", [1, 31, 32, 33, 67])
def test_one_final_flush_and_independent_lanes(length):
    base = torch.linspace(-0.75, 0.25, length)
    waveforms = torch.stack((base, -base, base * 0.25, base * 0))
    before = waveforms.clone()
    expected = trace_drive(waveforms, chunk_size=length + 1)
    for field in expected:
        assert field.shape == waveforms.shape
        assert torch.equal(field[1], -field[0])
        assert torch.equal(field[2], field[0] * 0.25)
        assert torch.count_nonzero(field[3]) == 0
    for size in (1, 2, 7, 16, 31, 64):
        actual = trace_drive(waveforms, chunk_size=size)
        for field, target in zip(actual, expected, strict=True):
            assert torch.equal(field, target)
    assert torch.equal(drive(waveforms[[2, 0]]), expected.drive[[2, 0]])
    assert torch.equal(drive(base[None]), expected.drive[:1])
    assert torch.equal(waveforms, before)


def test_irregular_carry_and_reset_control(monkeypatch):
    signal = torch.zeros(1, 80)
    signal[0, 0] = -1
    reference = drive(signal)
    parts = signal.split([3, 28, 1, 16, 31, 1], dim=1)
    assert torch.equal(_run(parts, signal, None), reference)
    # The template supplies metadata only. Poison its values while retaining
    # the real samples and the same 31-sample lookahead across every cut.
    template = torch.full_like(signal, torch.nan)
    assert torch.equal(_run(parts, template, None), reference)
    emitted = 0

    def reset_once(excitation, x, y):
        nonlocal emitted
        # After 48 input samples, 17 windows have already been processed.
        if emitted == 17:
            x, y = torch.zeros_like(x), torch.zeros_like(y)
        emitted += excitation.size(1)
        return _resonate(excitation, x, y)

    with monkeypatch.context() as fault:
        # The C loop does not call _resonate.
        fault.setattr(_resonator, "loops_for", lambda tensor: None)
        fault.setattr(_resonator, "_resonate", reset_once)
        broken = _run(parts, template, None)
    assert (reference != broken).nonzero()[0].tolist() == [0, 17]
    assert torch.equal(_run(parts, template, None), reference)
    # All lookahead samples at the cut are zero, so this isolates a state reset.
    reset = torch.cat((drive(signal[:, :40]), drive(signal[:, 40:])), dim=1)
    assert (reference != reset).nonzero()[0].tolist() == [0, 40]


def test_final_impulse_distinguishes_premature_flush_from_state_loss():
    signal = torch.zeros(1, 33)
    signal[0, 32] = -1
    blocks = []
    carried = _run(signal.split([3, 28, 1, 1], dim=1), signal, blocks)
    assert torch.equal(carried, drive(signal))
    assert [block.drive.size(1) for block in blocks] == [1, 1, 31]

    # Window 1 first sees the impulse at tap 31. Window 2 begins the flush.
    # Round each operation on the two pinned taps and coefficients to f32.
    first, onset, tail = blocks
    assert first.drive.item() == 0
    assert onset.resonator_fir.item() == -0.010964231565594673
    assert onset.linear_fir.item() == 0.4145253300666809
    assert tail.resonator_fir[0, 0].item() == 0.007273019291460514
    assert tail.acc0[0, 0].item() == -0.0031221015378832817

    # Flushing before the last sample loses lookahead at t=1. In contrast,
    # resetting just the recurrence at the flush preserves both FIR inputs.
    premature = torch.cat((drive(signal[:, :32]), drive(signal[:, 32:])), dim=1)
    assert (premature != carried).nonzero()[0].tolist() == [0, 1]
    zero = torch.zeros(1)
    reset_x, _ = next(_resonate(tail.resonator_fir, zero, zero))
    assert torch.equal(reset_x, tail.resonator_fir[:, 0])
    assert not torch.equal(reset_x, tail.acc0[:, 0])


def test_sustained_input_changes_windows_only_at_the_right_edge():
    signal = torch.full((1, 65), 0.5)
    trace = trace_drive(signal, chunk_size=16)
    for fir in (trace.resonator_fir, trace.linear_fir):
        # The 34 windows starting at t=0 through t=33 are fully occupied.
        assert torch.equal(fir[:, :34], fir[:, :1].expand(-1, 34))
        assert fir[0, 34] != fir[0, 33]
    assert trace.acc0[0, 1] != trace.acc0[0, 0]


def test_backward_reaches_earlier_chunk_and_stays_in_one_lane():
    signal = torch.zeros(2, 80, requires_grad=True)
    final = drive(signal, chunk_size=7)[0, -1]
    (grad,) = torch.autograd.grad(final, signal)
    assert torch.isfinite(grad).all()
    assert grad[0, 0] != 0
    assert torch.count_nonzero(grad[1]) == 0
    # A linear map's first column is its response to a unit first sample.
    impulse = torch.zeros_like(signal)
    impulse[0, 0] = 1
    torch.testing.assert_close(grad[0, 0], drive(impulse)[0, -1], atol=1e-8, rtol=1e-4)


def test_detached_state_preserves_output_but_removes_early_derivative():
    signal = torch.tensor([[1.0, 0, 0]], requires_grad=True)
    zero = torch.zeros(1)
    x, y = next(_resonate(signal[:, :1], zero, zero))
    carried = list(_resonate(signal[:, 1:], x, y))[-1][0]
    broken = list(_resonate(signal[:, 1:], x.detach(), y.detach()))[-1][0]
    assert torch.equal(carried, broken)
    assert torch.autograd.grad(carried.sum(), signal)[0][0, 0] != 0
    assert torch.autograd.grad(broken.sum(), signal)[0][0, 0] == 0


def test_trace_reports_first_nonfinite_window():
    samples = torch.zeros(2, 60)
    samples[1, 35] = torch.nan
    with pytest.raises(FloatingPointError, match="resonator_fir at sample 4, lane 1"):
        trace_drive(samples, chunk_size=7)


@pytest.mark.parametrize("size", [True, -1, 0, 2.5])
def test_invalid_chunk_size(size):
    with pytest.raises(ValueError, match="chunk_size"):
        drive(torch.ones(1, 4), chunk_size=size)


def test_filter_drive_reader_and_first_divergence(tmp_path, capsys):
    from tools.probe_resonator import CASES, compare, decode_case, report_failure

    # A synthetic reader control. Native evidence must come from the private stage.
    case = {
        "id": "silence",
        "impulse": [0, 0],
        "input_sha256": hashlib.sha256(bytes(565 * 4)).hexdigest(),
        "rows": [[i, *(["00000000"] * 9), "3f000000"] for i in range(565)],
    }
    case["rows"][0][9] = "80000000"  # sign of a silent drive
    assert compare([decode_case(case, CASES[0])]) is None
    case["rows"][564][7] = "00800000"  # smallest positive normal x_after
    mismatch = compare([decode_case(case, CASES[0])])
    assert mismatch == {
        "case": "silence", "schedule": "whole", "sample": 564, "field": "x_after",
        "expected": "00800000", "observed": "00000000",
    }
    private = tmp_path / "private.json"
    assert report_failure(mismatch, private) == 1
    assert stat.S_IMODE(private.stat().st_mode) == 0o600
    assert json.loads(private.read_text()) == mismatch
    # An existing destination must stay untouched and cannot undo the failure.
    private.write_text("preserve")
    assert report_failure(mismatch, private) == 1
    assert private.read_text() == "preserve"
    assert list(tmp_path.iterdir()) == [private]
    assert capsys.readouterr().out.splitlines() == [
        "FAIL whole silence 564 x_after",
        "FAIL whole silence 564 x_after",
        "WARN: could not save the private diagnostic",
    ]
    case["rows"][564][7] = "7fc00000"
    with pytest.raises(ValueError, match="nonfinite"):
        decode_case(case, CASES[0])
    case["rows"][564][0] = 563
    with pytest.raises(ValueError, match="order"):
        decode_case(case, CASES[0])


def test_failed_diagnostic_keeps_verdict_and_leaves_no_partial_file(tmp_path, capsys):
    from tools.probe_resonator import report_failure

    mismatch = {
        "schedule": "split", "field": "drive", "mismatch": "dtype",
        "expected": "torch.float32", "observed": "torch.float16",
    }
    private = tmp_path / "missing" / "private.json"
    # An absent parent fails even under a privileged test account.
    assert report_failure(mismatch, private) == 1
    private.parent.mkdir()
    # The final field cannot be serialized, after a valid prefix.
    assert report_failure({**mismatch, "observed": object()}, private) == 1
    assert not list(private.parent.iterdir())
    assert report_failure(mismatch, private) == 1
    assert json.loads(private.read_bytes()) == mismatch
    assert list(private.parent.iterdir()) == [private]
    fail = "FAIL split drive dtype"
    warn = "WARN: could not save the private diagnostic"
    assert capsys.readouterr().out.splitlines() == [fail, warn, fail, warn, fail]


def test_unsupported_temporary_file_option_is_not_a_serialization_failure(tmp_path, monkeypatch):
    from tools import probe_resonator as probe

    def unsupported(*args, **kwargs):
        raise TypeError("unexpected keyword argument")

    monkeypatch.setattr(probe.tempfile, "NamedTemporaryFile", unsupported)
    mismatch = {"schedule": "split", "field": "drive", "mismatch": "dtype"}
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        probe.report_failure(mismatch, tmp_path / "private.json")


@pytest.mark.parametrize("field", ["drive", "x_after"])
@pytest.mark.parametrize("fault", ["shape", "dtype", "type"])
def test_wrong_candidate_output_is_a_failure(monkeypatch, capsys, field, fault):
    from tools.probe_resonator import compare, report_failure

    def change(values):
        if fault == "type":
            return None
        return values[:, :-1] if fault == "shape" else values.half()

    def altered(chunks, template, blocks):
        output = _run(chunks, template, blocks)
        if field == "drive":
            return change(output)
        blocks[0] = blocks[0]._replace(acc0=change(blocks[0].acc0))
        return output

    # An all-zero trace would compare equal if mixed precision were promoted.
    decoded = [([0.0] * 565, [(0.0,) * 7] * 565)]
    with monkeypatch.context() as mutation:
        mutation.setattr(_resonator, "_run", altered)
        mismatch = compare(decoded)
    if fault == "type":
        assert (mismatch["expected"], mismatch["observed"]) == ("torch.Tensor", "NoneType")
    assert report_failure(mismatch, None) == 1
    assert capsys.readouterr().out == f"FAIL whole {field} {fault}\n"
    assert compare(decoded) is None


def test_filter_drive_rejects_a_trace_from_a_different_stage(tmp_path):
    from tools.probe_resonator import load_stage, main

    assert main([str(tmp_path)]) == 2
    smoke = {
        "schema": "native-smoke-v1",
        "build": {"google_dispatch": "Highway static SSE2"},
        "filter_sha256": hashlib.sha256(b"{}").hexdigest(),
    }
    (tmp_path / "smoke.json").write_text(json.dumps(smoke))
    (tmp_path / "v07-v08.json").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="stage provenance"):
        load_stage(tmp_path)
    assert main([str(tmp_path)]) == 2
