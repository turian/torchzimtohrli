"""Check the resonator carry inside the public scorer, before the rotator bank."""

import pytest
import torch
import torch.utils.checkpoint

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

    # An independent prediction for the detached derivative, from forward runs.
    # No FIR window at sample 564 or later reaches sample 563, so the second
    # frame hears it through two additive responses: the drive before the cut,
    # still ringing in the rotators, and the drive after it, which only the
    # resonator carry reaches. Keeping one at a time gives their energies.
    drive = _api.drive

    def energy_keeping(keep):
        def part(waveforms, **kwargs):
            signal = drive(waveforms, **kwargs)
            kept = torch.zeros_like(signal)
            kept[:, keep] = signal[:, keep]
            return kept

        with monkeypatch.context() as patch:
            patch.setattr(_api, "drive", part)
            zimtohrli(preds.detach(), target)
        return late.pop()

    early, carried = energy_keeping(slice(None, 564)), energy_keeping(slice(564, None))
    # With E = x²·sum((c + d)²), dropping the carried d from the derivative
    # leaves 2x·sum(c(c + d)) = (E + E_c - E_d) / x, and x is one half.
    predicted = 2 * (energy + early - carried)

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
    torch.testing.assert_close(broken_de[563], predicted, rtol=1e-4, atol=0)
    assert not torch.isclose(broken_ds[563], ds[563])
    # Samples physically after the cut could not have entered either carry.
    assert torch.equal(broken_de[595:], de[595:])
    assert torch.equal(broken_ds[595:], ds[595:])
    for restored, original in zip(readout(), (energy, score, de, ds), strict=True):
        assert torch.equal(restored, original)


def test_hook_detection_leaves_every_setting_alone():
    # The smoke tests run this file on the oldest PyTorch we support.
    active = _resonator._saved_tensors_hooks_active
    graph = torch.autograd.graph
    assert not active()
    outer, inner = [], []
    with graph.saved_tensors_hooks(lambda t: outer.append(1) or t, lambda t: t):
        with graph.saved_tensors_hooks(lambda t: inner.append(1) or t, lambda t: t):
            assert active() and active()
            torch.ones(2, requires_grad=True).exp()
        assert active() and inner and not outer
        torch.ones(2, requires_grad=True).exp()
        assert outer
    assert not active()
    with graph.save_on_cpu():
        assert active()
    with graph.disable_saved_tensors_hooks("caller's message"):
        assert not active()
        with pytest.raises(RuntimeError, match="caller's message"):
            with graph.save_on_cpu():
                pass
    # torch.func.grad disables hooks, and still does after we ask.
    def transformed(x):
        assert not active()
        with pytest.raises(RuntimeError, match="saved tensor hooks"):
            with graph.save_on_cpu():
                pass
        return x.sin()

    torch.func.grad(transformed)(torch.tensor(1.0))
    with graph.save_on_cpu():  # The check left hooks enabled.
        assert active()


@pytest.mark.parametrize("fault", [False, True])
def test_checkpointed_work_after_the_score_keeps_its_gradient(monkeypatch, fault):
    # Without hook detection the checkpoint sees what the front end saves. Its
    # recomputation inside vmap then saves different tensors from the forward,
    # and w silently receives a wrong gradient.
    if fault:
        monkeypatch.setattr(_resonator, "_saved_tensors_hooks_active", lambda: False)
    target, preds = waveform_pair(300)
    preds.requires_grad_()
    w, seeds = torch.tensor(0.8, requires_grad=True), torch.tensor([1.0, -2.0])
    loss = torch.utils.checkpoint.checkpoint(
        lambda p, w: zimtohrli(p, target) + w.sin(), preds, w,
        use_reentrant=False, determinism_check="none" if fault else "default",
    )
    try:
        grads = torch.func.vmap(lambda c: torch.autograd.grad(loss, w, c)[0])(seeds)
    except RuntimeError as error:
        if "transforms don't yet support saved tensor hooks" not in str(error):
            raise
        pytest.skip("this PyTorch refuses saved-tensor hooks inside torch.func.vmap")
    assert torch.allclose(grads, seeds * w.cos()) != fault
