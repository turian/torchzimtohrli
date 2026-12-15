"""Development controls for the bounded recurrence, outside benchmark timing."""

import json
from functools import partial

import pytest
import torch

from benchmarks.recurrence import blocked, compare, difference, replay
from torchzimtohrli import _filterbank as bank


def _dyadic():
    # A quarter turn and powers of two keep these short responses exact.
    unit = torch.ones(128)
    window = torch.full((564,), 0.25)
    return bank._Coefficients(unit / 2, unit, 0 * unit, -unit, window, 1 - window)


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


def test_wrong_injection_order_is_visible_in_the_first_frame():
    x = torch.ones(1, 1)
    coeff = _dyadic()
    correct = replay(blocked, x, coeff)
    wrong = replay(partial(blocked, inject_early=True), x, coeff)
    change = compare(correct, wrong)
    assert change["frames"]["first"] == {"index": (0, 0, 0), "words": ["00000000", "3f800000"]}
    assert change["frames"]["changed"] == 128
    assert not compare(correct, replay(blocked, x, coeff))["frames"]["changed"]


def test_supplied_drive_records_drift_without_a_release_tolerance():
    signal = torch.zeros(5, 1129)
    signal[0, 0] = 1
    signal[1, 563] = -1
    signal[2].uniform_(-0.5, 0.5, generator=torch.Generator().manual_seed(7))
    signal[3] = torch.sin(torch.arange(1129) * (torch.pi * 2 * 440 / 48000))
    signal[4, 562:566] = torch.tensor([0.5, -1.0, 1.0, -0.5])
    coeff = bank._coefficients(signal.device)
    direct = replay(bank._process, signal, coeff)
    candidate = replay(blocked, signal, coeff)
    split = replay(blocked, signal, coeff, cuts=(1, 31, 563, 565, 1127))
    report = {"direct_vs_blocked": compare(direct, candidate), "blocked_vs_split": compare(candidate, split)}
    assert report["direct_vs_blocked"]["frames"]["count"] == 3 * 5 * 128
    assert torch.all(candidate[0].sum((0, 2)) > 0)
    assert torch.equal(direct[0].transpose(0, 1), bank.frame_energy(signal))
    print("RECURRENCE_CONTROLS", json.dumps(report, allow_nan=False))


def test_reject_invalid_cuts_and_nonfinite_drift():
    with pytest.raises(ValueError, match="cuts"):
        replay(blocked, torch.ones(1, 3), _dyadic(), cuts=(1, 1))
    with pytest.raises(FloatingPointError):
        difference(torch.zeros(1), torch.tensor([float("nan")]))
