"""Development controls for continuous gradients on a selected route."""

import pytest
import torch

from tools.probe_gradients import (
    difference_rows,
    gradient_at,
    observe,
    verdict,
    waveform_pair,
)
from torchzimtohrli import distance_batch
from torchzimtohrli._api import _diagnose
from torchzimtohrli._filterbank import _coefficients, _flush, _initial_state, _process


def test_directional_sweep_detects_a_missing_gradient_and_a_changed_branch():
    # The quieter estimate increases the projection above the binary32
    # resolution floor at both fine steps without changing the branch.
    a, x = waveform_pair(96)
    x = x / 8
    original, gradient = gradient_at(a, x)
    assert torch.isfinite(gradient).all() and gradient.abs().amax() > 0
    rows = difference_rows(a, x, x / x.abs().amax(), gradient)
    assert verdict(original, rows) == "AGREEMENT", rows
    assert verdict(original, [dict(row, projection=0) for row in rows]) == "MISMATCH"
    # Swapping the unequal inputs reverses the pair scale branch.
    altered = [dict(rows[0], minus=observe(x, a)), *rows[1:]]
    assert verdict(original, altered) == "BRANCH_UNSTABLE"
    with pytest.raises(ValueError, match="incomplete"):
        verdict(original, rows[:-1])


def test_public_vjp_stays_in_one_channel_across_batch_permutation_and_chunking():
    a, x = waveform_pair(96)
    silence = torch.zeros_like(a)
    reference = torch.stack((a, x, silence, a)).reshape(2, 2, -1)
    estimate = torch.stack((x, a, silence, a / 2)).reshape(2, 2, -1)
    _, alone = gradient_at(a, x)
    assert torch.isfinite(alone).all() and alone.abs().amax() > 0
    for order in ([0, 1], [1, 0]):
        lane = order.index(0)
        ref = reference[order]
        est = estimate[order].requires_grad_()
        scores = distance_batch(ref, est, reduction="none")
        (g,) = torch.autograd.grad(scores[lane, 0], est)
        assert torch.isfinite(g).all()
        assert not g[1 - lane].count_nonzero() and not g[lane, 1].count_nonzero()
        torch.testing.assert_close(g[lane, 0], alone)
        replay = _diagnose(ref, est, chunk_size=17)
        torch.testing.assert_close(replay.distances, scores)
        (chunked,) = torch.autograd.grad(replay.distances[lane, 0], est)
        torch.testing.assert_close(chunked, g)


def test_late_energy_sees_an_earlier_drive_unless_we_detach_state():
    # A supplied drive isolates rotator history from the parallel FIR and IIR.
    drive = torch.zeros(1, 568)
    drive[0, 511] = 0.5
    drive.requires_grad_()
    coeff = _coefficients(drive.device)
    _, state = _process(drive[:, :564], _initial_state(drive, coeff), coeff)
    broken = type(state)(*(v.detach() if torch.is_tensor(v) else v for v in state))

    def late(carry):
        _, tail = _process(drive[:, 564:], carry, coeff)
        return _flush(tail)[0][0, 63]

    baseline, detached = late(state), late(broken)
    assert baseline == detached and baseline > 0
    (connected,) = torch.autograd.grad(baseline, drive)
    (disconnected,) = torch.autograd.grad(detached, drive)
    # Energy is quadratic in the lone input. At x=0.5, dE/dx = 4E.
    torch.testing.assert_close(connected[0, 511], 4 * baseline, rtol=1e-4, atol=0)
    assert disconnected[0, 511] == 0
    _, restored = _process(drive[:, :564], _initial_state(drive, coeff), coeff)
    (replayed,) = torch.autograd.grad(late(restored), drive)
    assert torch.equal(replayed, connected)


def test_silence_is_a_tie_diagnostic():
    x = torch.zeros(32)
    result, g = gradient_at(x, x)
    assert not result["strict"]
    assert result["branch"]["scale"] == 0
    assert torch.isfinite(g).all()
