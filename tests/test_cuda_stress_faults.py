"""Negative controls for test_cuda_stress: each injected fault must fail its check.

Kept on a separate branch; not part of the pull request.
"""

from contextlib import contextmanager

import pytest
import torch

import test_cuda_stress as s
from torchzimtohrli import _alignment, _api, _cuda_fused, _inputs, functional
from torchzimtohrli.metric import Zimtohrli

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def _fails(test, *args):
    with pytest.raises(AssertionError):
        test(*args)


def test_dispatch_fault(monkeypatch):  # C1
    original = _api._forward_backend
    monkeypatch.setattr(_api, "_forward_backend",
                        lambda pcm, c: "torch" if pcm.shape[-1] == 4096 else original(pcm, c))
    _fails(s.test_automatic_dispatch_records_the_backend_that_ran, 4096, "plain", "cuda_fused")


def test_estimate_energy_fault(monkeypatch):  # C2 and C3
    frontend = _cuda_fused.frontend

    def skewed(pcm):
        drive, energy = frontend(pcm)
        energy[energy.shape[0] // 2 :] *= 1.001
        return drive, energy

    monkeypatch.setattr(_cuda_fused, "frontend", skewed)
    _fails(s.test_delay_sweep_decisions_agree_across_devices)
    _fails(s.test_fused_and_eager_agree_on_the_same_device)


def test_halved_cuda_gradient_fault(monkeypatch):  # C4
    original = _api.nsim

    def halved(a, b, *args, **kwargs):
        b = 0.5 * b + 0.5 * b.detach() if b.is_cuda else b
        return original(a, b, *args, **kwargs)

    monkeypatch.setattr(_api, "nsim", halved)
    _fails(s.test_gradients_match_cpu_on_the_known_gradient_findings, "route-216")


def test_flicker_fault(monkeypatch):  # C5
    original, calls = _api.nsim, [0]

    def flicker(*args, **kwargs):
        calls[0] += 1
        out = original(*args, **kwargs)
        return out if calls[0] % 2 else torch.nextafter(out, torch.zeros_like(out))

    monkeypatch.setattr(_api, "nsim", flicker)
    _fails(s.test_repeated_calls_are_bitwise_identical, "cuda_fused", False)


def test_setting_dependence_fault(monkeypatch):  # C6
    original = _api.perceptual
    monkeypatch.setattr(_api, "perceptual", lambda e, n: original(e, n) * (
        1 + 2**-10 * torch.backends.cudnn.benchmark))
    _fails(s.test_training_loop_settings_leave_the_cuda_score_unchanged, "cudnn-benchmark")


def test_no_restore_fault(monkeypatch):  # C7 and C8
    @contextmanager
    def nothing(self):
        yield

    monkeypatch.setattr(Zimtohrli, "_restore_on_error", nothing)
    _fails(s.test_out_of_memory_releases_memory_and_leaves_the_metric_intact)


def test_extra_grid_fault(monkeypatch):  # C8
    walk = _alignment._cuda_walk
    monkeypatch.setattr(_alignment, "_cuda_walk", lambda local, **k: walk(local.clone(), **k))
    _fails(s.test_walk_peak_memory_matches_the_documented_grid, 8, 681)


def test_device_message_fault(monkeypatch):  # C10 invalid
    original = _inputs._check_samples

    def tagged(name, signal):
        try:
            original(name, signal)
        except ValueError as error:
            raise ValueError(f"{error} on {signal.device.type}") from None

    monkeypatch.setattr(_inputs, "_check_samples", tagged)
    _fails(s.test_device_rejects_invalid_input_like_cpu, "nan")


def test_device_view_fault(monkeypatch):  # C10 views
    original = functional._prepare_waveforms
    monkeypatch.setattr(functional, "_prepare_waveforms",
                        lambda p, t, fs: original(p.abs() if p.is_cuda else p, t, fs))
    _fails(s.test_device_scores_views_like_contiguous_cpu_copies)
