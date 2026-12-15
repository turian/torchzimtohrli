"""Check the resonator carry inside the public scorer, before the rotator bank."""

import torch

from tools.probe_gradients import waveform_pair
from torchzimtohrli import _api, _resonator
from torchzimtohrli.functional import zimtohrli


def test_detached_resonator_changes_late_energy_and_distance_gradients(monkeypatch):
    # The 32-tap FIR needs 31 samples of lookahead. A physical cut at 595
    # puts the first resumed drive at 564, the start of the second frame.
    target, _ = waveform_pair(595 + 32)
    preds = torch.zeros_like(target)
    preds[563] = 0.5
    preds.requires_grad_()
    monkeypatch.setattr(_resonator, "_DEFAULT_CHUNK", 595)
    frame_energy = _api.frame_energy
    late = []

    def observe_energy(*args, **kwargs):
        energy = frame_energy(*args, **kwargs)
        late.append(energy[1, 1, 49])  # prediction, second frame, 1134.58 Hz
        return energy

    monkeypatch.setattr(_api, "frame_energy", observe_energy)

    def readout():
        score = zimtohrli(preds, target)
        energy = late.pop()
        (de,) = torch.autograd.grad(energy, preds, retain_graph=True)
        (ds,) = torch.autograd.grad(score, preds)
        assert torch.isfinite(de).all() and torch.isfinite(ds).all()
        return energy.detach(), score.detach(), de, ds

    energy, score, de, ds = readout()
    # For an isolated impulse the linear filters give E(x) = k*x².
    assert energy > 0 and ds[563] != 0
    torch.testing.assert_close(de[563], 4 * energy, rtol=1e-4, atol=0)
    resonate = _resonator._resonate

    def disconnect(excitation, x, y):
        # Only the middle block. The final 31-sample flush stays connected.
        if excitation.size(1) == 32:
            x, y = x.detach(), y.detach()
        return resonate(excitation, x, y)

    with monkeypatch.context() as fault:
        fault.setattr(_resonator, "_resonate", disconnect)
        same_energy, same_score, broken_de, broken_ds = readout()
    assert same_energy == energy and same_score == score
    assert not torch.isclose(broken_de[563], 4 * energy, rtol=1e-4, atol=0)
    assert not torch.isclose(broken_ds[563], ds[563])
    # Samples physically after the cut could not have entered either carry.
    assert torch.equal(broken_de[595:], de[595:])
    assert torch.equal(broken_ds[595:], ds[595:])
    for restored, original in zip(readout(), (energy, score, de, ds), strict=True):
        assert torch.equal(restored, original)
