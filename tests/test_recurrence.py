"""Development controls for the bounded recurrence, outside benchmark timing."""

import hashlib
import json
import os
import platform
import struct
import subprocess
from functools import partial
from itertools import pairwise
from pathlib import Path

import pytest
import torch

from benchmarks import recurrence
from benchmarks.recurrence import blocked, compare, difference, replay
from torchzimtohrli import _filterbank as bank


def _dyadic():
    # A quarter turn and powers of two keep these short responses exact.
    unit = torch.ones(128)
    window = torch.full((564,), 0.25)
    return bank._Coefficients(unit / 2, unit, 0 * unit, -unit, window, 1 - window)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_direct_loop_preserves_carry_and_gradient_across_rollover(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    wave = torch.linspace(-0.5, 0.5, 2 * 568, device=device).reshape(2, 568)
    # Cut through the FIR lookahead and exercise a strided filterbank input.
    signal = recurrence.drive(wave, chunk_size=16).T.contiguous().T.requires_grad_()
    assert not difference(recurrence.drive(wave), signal)["changed"]
    coeff = bank._coefficients(signal.device)
    cuts = (1, 31, 563, 564, 565)
    baseline = replay(recurrence.original, signal, coeff, cuts)

    # Reversing the rotation conjugates the state but leaves all energies
    # unchanged. A comparison of only the final frames would accept it.
    with torch.no_grad():
        reversed_step = coeff._replace(negative_sine=-coeff.negative_sine)
        wrong = replay(bank._process, signal, reversed_step, cuts)
        assert not difference(baseline[0], wrong[0])["changed"]
        with pytest.raises(recurrence.measure.InvalidMeasurement, match="changed phase"):
            recurrence.check_direct(baseline, wrong)

    restored = replay(bank._process, signal, coeff, cuts)
    recurrence.check_direct(baseline, restored)
    before, after = [
        torch.autograd.grad(frames[-1, 0, 63], signal)[0] for frames, _ in (baseline, restored)
    ]
    assert before[0, 0] != 0 and not before[1].count_nonzero()
    assert not difference(before, after)["changed"]


def test_supplied_coefficients_carry_across_partial_and_complete_blocks():
    signal = torch.zeros(2, 568)
    signal[0, 560], signal[1, 564] = 1, -1
    coeff = _dyadic()
    expected, state = replay(bank._process, signal, coeff)
    # The isolated delayed second-lane impulse has three audible steps.
    assert expected[0, 1, 0] == 0
    assert expected[1, 1, 0] == (1 / 2) ** 2 + (3 / 4) ** 2 + (6 / 8) ** 2
    for cuts in ((), (1, 16, 31, 560, 561, 563, 564, 565)):
        actual, carry = replay(blocked, signal, coeff, cuts)
        assert torch.equal(actual, expected)
        assert carry.offset == state.offset == 4
        for left, right in zip(state[:-1], carry[:-1], strict=True):
            assert torch.equal(left, right)


def test_window_index_after_each_cut_including_overlap_rollover():
    # Unit decay and rotation give third = 0, 1, 1, ... for this supplied drive.
    signal = torch.zeros(1, 568)
    signal[0, :3] = torch.tensor([1, -2, 1])
    unit = torch.ones(128)
    window = torch.arange(1, 565, dtype=torch.float32) / 1024
    coeff = bank._Coefficients(unit, unit, unit, 0 * unit, window, 1 - window)
    shifted = coeff._replace(weight=window.roll(-1), complement=(1 - window).roll(-1))
    initial = bank._initial_state(signal, coeff)
    _, state = blocked(signal[:, :1], initial, coeff)
    _, direct = bank._process(signal[:, :1], initial, coeff)
    current = pending = 0
    for start, stop in pairwise((1, 2, 7, 16, 31, 64, 560, 561, 563, 564, 565, 568)):
        chunk = signal[:, start:stop]
        expected, direct = bank._process(chunk, direct, coeff)
        wrong_frames, wrong = blocked(chunk, state, shifted)
        # The shift telescopes to the difference between the endpoint weights.
        # At rollover current is emitted and pending becomes the new current.
        delta = (stop % 564 - start % 564) / 1024
        assert delta != 0
        if stop == 564:
            assert (wrong_frames[0] - expected[0] == delta).all()
            assert (wrong.current - direct.current == -delta).all()
            assert not wrong.pending.count_nonzero()
        else:
            assert (wrong.current - direct.current == delta).all()
            assert (wrong.pending - direct.pending == -delta).all()
        frames, state = blocked(chunk, state, coeff)
        # Count units of 1/1024 independently, before the flush can hide a shift.
        weight = sum(j % 564 + 1 for j in range(start, stop))
        current += weight
        pending += 1024 * (stop - start) - weight
        assert len(frames) == len(expected) == int(stop == 564)
        if stop == 564:
            assert torch.equal(frames[0], expected[0]) and (frames[0] == current / 1024).all()
            current, pending = pending, 0
        assert state.offset == direct.offset == stop % 564
        assert (state.current == current / 1024).all() and (state.pending == pending / 1024).all()
        for left, right in zip(state[:-1], direct[:-1], strict=True):
            assert torch.equal(left, right)


def test_wrong_injection_order_is_visible_in_the_first_frame():
    x = torch.ones(1, 1)
    coeff = _dyadic()
    correct = replay(blocked, x, coeff)
    wrong = replay(partial(blocked, inject_early=True), x, coeff)
    change = compare(correct, wrong)
    assert change["frames"]["first"] == {"index": (0, 0, 0), "words": ["00000000", "3f800000"]}
    assert change["frames"]["changed"] == 128
    assert not compare(correct, replay(blocked, x, coeff))["frames"]["changed"]


def test_checkpoint_catches_transient_reset_word_and_recovers(monkeypatch):
    signal = torch.ones(1, 565)
    coeff = _dyadic()
    process = bank._process
    direct = replay(process, signal, coeff)
    candidate = replay(blocked, signal, coeff)

    def negative_reset(*args):
        frames, state = process(*args)
        if state.offset == 0:
            state = state._replace(pending=-state.pending)
        return frames, state

    with monkeypatch.context() as patch:
        patch.setattr(bank, "_process", negative_reset)
        # The next positive contribution erases the sign of the reset zero.
        recurrence.check_direct(direct, replay(bank._process, signal, coeff, cuts=(564,)))
        fault = r"after 564 samples .*changed pending.*00000000.*80000000"
        with pytest.raises(recurrence.measure.InvalidMeasurement, match=fault):
            recurrence.checkpoint_drift(signal, coeff, direct, candidate)
    restored = recurrence.checkpoint_drift(signal, coeff, direct, candidate)
    assert restored[2]["samples"] == 564
    assert restored[2]["direct_vs_blocked"]["pending"]["changed"] == 0


def test_supplied_drive_records_drift_without_a_release_tolerance():
    signal = torch.zeros(5, 1129)
    signal[0, 0] = 1
    signal[1, 563] = -1
    signal[2].uniform_(-0.5, 0.5, generator=torch.Generator().manual_seed(7))
    signal[3] = torch.sin(torch.arange(1129) * (torch.pi * 2 * 440 / 48000))
    signal[4, 562:566] = torch.tensor([0.5, -1.0, 1.0, -0.5])
    coeff = bank._coefficients(signal.device)
    direct = replay(bank._process, signal, coeff)
    exact = recurrence.check_direct(replay(recurrence.original, signal, coeff), direct)
    candidate = replay(blocked, signal, coeff)
    cuts = (1, 31, 563, 565, 1127)
    split = replay(blocked, signal, coeff, cuts=cuts)
    report = {"direct_vs_blocked": compare(direct, candidate), "blocked_vs_split": compare(candidate, split)}
    rows = recurrence.checkpoint_drift(signal, coeff, direct, candidate)
    report["checkpoints"] = rows
    assert [row["samples"] for row in rows] == [16, 560, 564, 580, 1124, 1128, 1129]
    for row in rows:
        assert row["offset"] == row["samples"] % 564
        assert row is rows[-1] or row["offset"] % 16 == 0
        assert set(row["direct_vs_blocked"]) == set(bank._State._fields[:-1])
    # An independent prefix ending on the first rollover must give the same
    # unflushed state. A cut inside its four-sample tail could change rounding.
    prefix = signal[:, :564]
    rollover = compare(replay(bank._process, prefix, coeff), replay(blocked, prefix, coeff))
    del rollover["frames"]
    assert rows[2]["direct_vs_blocked"] == rollover
    assert report["direct_vs_blocked"]["frames"]["count"] == 3 * 5 * 128
    assert torch.all(candidate[0].sum((0, 2)) > 0)
    assert torch.equal(direct[0].transpose(0, 1), bank.frame_energy(signal))
    if os.environ.get("TORCHZIMTOHRLI_RECURRENCE") == "1":
        root = Path(__file__).resolve().parents[1]
        assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=root)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        report.update(
            commit=commit, python=platform.python_version(), original_vs_direct=exact,
            torch=torch.__version__, cpu_dispatch=torch.backends.cpu.get_cpu_capability(),
            threads=torch.get_num_threads(), cuts=cuts, drive_sha256=recurrence._hash(signal),
            coefficient_sha256=recurrence._hash(torch.cat(coeff)),
        )
        record = json.dumps(report, allow_nan=False, separators=(",", ":"))
        print("\nRECURRENCE_CONTROLS", record)
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as stream:
                print(f"### CPU recurrence drift at `{commit}`\n\n```json\n{record}\n```", file=stream)


def test_reject_invalid_cuts_and_nonfinite_drift():
    with pytest.raises(ValueError, match="cuts"):
        replay(blocked, torch.ones(1, 3), _dyadic(), cuts=(1, 1))
    with pytest.raises(FloatingPointError):
        difference(torch.zeros(1), torch.tensor([float("nan")]))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.25])
def test_invalid_external_pcm_blocks_before_trial(tmp_path, monkeypatch, capsys, bad):
    n = 48_000 + 1160
    raw = struct.pack("<f", bad) + bytes(8 * n - 4)  # Outside the excerpt.
    digest = hashlib.sha256(raw).hexdigest()
    (tmp_path / f"{digest}.f32le").write_bytes(raw)
    pair = {"samples_per_channel": n, "reference_sha256": digest}
    monkeypatch.setattr(recurrence.odaq, "inventory", lambda *_: [pair])
    with pytest.raises(SystemExit) as exc:
        recurrence.main([str(tmp_path), "0" * 64])
    assert exc.value.code == 2
    assert capsys.readouterr() == ("", "BLOCKED: invalid reference PCM\n")


def test_nonrepeatable_observation_fails_without_reporting_times(monkeypatch, capsys):
    monkeypatch.setattr(recurrence, "excerpt", lambda *_: torch.ones(1, 1))
    process = bank._process
    offsets = iter((0, 1))

    def changing_carry(*args):
        frames, state = process(*args)
        return frames, state._replace(current=state.current + next(offsets))

    monkeypatch.setattr(bank, "_process", changing_carry)
    with pytest.raises(SystemExit) as exc:
        recurrence.main([".", "0" * 64])
    assert exc.value.code == 1
    assert capsys.readouterr() == ("", "FAIL: direct recurrence changed on repeat\n")
