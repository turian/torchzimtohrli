"""One-word intervention on the two public CPU controls, with exact restoration."""

import json
import os

import pytest
import torch

from test_coefficient_replay import _compare
from test_cpu_witness import _digest, _observe, _revision
from tools.replay_controls import CPU_CONTROLS, cpu_settings, score_word
from torchzimtohrli import _filterbank as bank
from torchzimtohrli._resonator import drive

# A one-ULP cosine difference was observed at this band on CPU and CUDA.
# https://github.com/turian/torchzimtohrli/issues/22#issuecomment-7727599518
# We perturb the local word. We do not assume either observed value here.
_BAND = 21


def _replay(signal, coeff):
    """Expose the phase after each real sample and the one partial frame."""
    state = bank._initial_state(signal, coeff)
    phases = []
    for sample in signal.split(1, dim=1):
        frames, state = bank._process(sample, state, coeff)
        assert not frames
        phases.append(state.phase[:, 0])
    assert state.offset == 31
    energy = torch.stack(bank._flush(state), dim=1)
    return torch.stack(phases), energy


@pytest.mark.parametrize("name,lane,index,amplitude", [
    ("first-31", 0, 0, 0.75),
    ("final-31", 1, 30, -0.75),
])
@torch.inference_mode()
def test_one_ulp_cosine_sensitivity(monkeypatch, name, lane, index, amplitude):
    settings = cpu_settings()
    pair = torch.zeros(2, 1, 31, dtype=torch.float32)
    pair[lane, 0, index] = amplitude
    assert tuple(map(_digest, pair)) == CPU_CONTROLS[name][:2]
    signal = drive(pair[:, 0])
    original = _observe(*pair)
    coeff = bank._coefficients(signal.device)
    phase, energy = _replay(signal, coeff)
    assert _digest(signal) == original["drive"]
    assert _digest(energy) == original["energy"]

    cosine = coeff.cosine.clone()
    cosine[_BAND] = torch.nextafter(cosine[_BAND], cosine.new_tensor(float("inf")))
    changed = coeff._replace(cosine=cosine)
    words = [score_word(c.cosine[_BAND].item()) for c in (coeff, changed)]
    assert int(words[1], 16) == int(words[0], 16) + 1
    assert (cosine.view(torch.int32) != coeff.cosine.view(torch.int32)).nonzero().tolist() == [[_BAND]]

    # Exercise both the public function and the stage trace on the substitution.
    calls = []

    def supply(device):
        calls.append(device)
        return changed

    with monkeypatch.context() as patch:
        patch.setattr(bank, "_coefficients", supply)
        observed = _observe(*pair, coefficient_calls=calls)
    # _observe checks the first lookup immediately after the public call.
    # The diagnostic replay must request the substituted coefficients once more.
    assert calls == [signal.device, signal.device]
    altered_phase, altered_energy = _replay(signal, changed)
    assert _digest(altered_energy) == observed["energy"]
    assert observed["drive"] == original["drive"] == _digest(signal)
    assert observed["path"] == original["path"] == [[0, 0]]

    # Even the first multiplication can round away the changed bit. Compare
    # the complete phase history before checking the summed frame and score.
    rotation = _compare(phase, altered_phase)
    changed_phase = phase.view(torch.int32) != altered_phase.view(torch.int32)
    assert changed_phase.any(dim=(0, 1)).nonzero().tolist() == [[_BAND]]
    frame = _compare(energy, altered_energy)
    assert frame["different"] in (0, 1)
    stages = [key for key in original if original[key] != observed[key]]
    if frame["different"]:
        assert frame["first"]["index"] == [lane, 0, _BAND]
        assert stages[0] == "energy"
    else:
        assert not stages

    restored = bank._coefficients(signal.device)
    assert _digest(*restored) == _digest(*coeff)
    assert _digest(*_replay(signal, restored)) == _digest(phase, energy)
    assert _observe(*pair) == original
    assert tuple(map(_digest, pair)) == CPU_CONTROLS[name][:2]
    assert cpu_settings() == settings
    record = {
        "case": name, "settings": settings, "benchmark_pairs": 0,
        "coefficients": _digest(*coeff), "coefficient_calls": len(calls),
        "cosine_band": _BAND, "cosine_words": words, "first_phase": rotation["first"],
        "first_energy": frame["first"], "changed_stages": stages,
        "distance_masked": original["candidate_word"] == observed["candidate_word"],
        "distance_words": [original["candidate_word"], observed["candidate_word"]],
        "restored": True,
    }
    if os.environ.get("TORCHZIMTOHRLI_CPU_WITNESS") == "1":
        record["revision"] = _revision()
    print("\nCOEFFICIENT_SENSITIVITY", json.dumps(record, allow_nan=False, separators=(",", ":")))
