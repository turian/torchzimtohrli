"""Reject a stale accumulator and a forward-invisible break in the graph."""

import pytest
import torch

from benchmarks.resonator_products import check_states, paired, trace
from torchzimtohrli._resonator import _resonate


def stale_x(excitation, x, y):
    for u in excitation.unbind(1):
        new_x, _ = next(paired(u[:, None], x, y))
        x, y = new_x, y + x
        yield x, y


def detached_carry(excitation, x, y):
    return paired(excitation, x.detach(), y.detach())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_paired_products_preserve_both_states_and_cross_cut_gradient(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    signal = torch.zeros(2, 37, device=device)
    signal[0, 2], signal[1, 17] = 0.25, -0.5
    signal.requires_grad_()
    direct = trace(_resonate, signal)
    with pytest.raises(ValueError, match="acc1 at sample 2, lane 0"):
        check_states(direct, trace(stale_x, signal))

    def gradient(states):
        check_states(direct, states)
        return torch.autograd.grad(states[-1, 0, 0], signal)[0]

    expected = gradient(direct)
    assert expected[0, 2] != 0 and not expected[1].count_nonzero()
    broken = gradient(trace(detached_carry, signal, cut=17))
    assert not broken[:, :17].count_nonzero()
    restored = gradient(trace(paired, signal, cut=17))
    assert restored.isfinite().all() and torch.equal(restored, expected)
    check_states(direct.flip(2), trace(paired, signal.flip(0)))
