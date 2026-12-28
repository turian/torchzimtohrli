# SPDX-License-Identifier: Apache-2.0
"""The C sample loops must give the bits of the PyTorch loops, and run only where nothing can notice."""

import os

import pytest
import torch

from torchzimtohrli import _cpu_loops, _filterbank, _resonator, zimtohrli

LOOPS = _cpu_loops._load()
if LOOPS is None and os.environ.get("TORCHZIMTOHRLI_REQUIRE_CPU_LOOPS") == "1":
    raise RuntimeError("this environment must run the C loops")
needs_loops = pytest.mark.skipif(LOOPS is None, reason="no C loops for this system: make cpu-loops")


def _noise(lanes, samples, seed=0):
    return torch.rand((lanes, samples), generator=torch.Generator().manual_seed(seed)) - 0.5


def _click(lanes, samples):
    signal = torch.zeros(lanes, samples)
    signal[:, samples // 3] = 0.9
    return signal


def _tone(lanes, samples):
    time = torch.arange(samples) / 48_000
    return torch.stack([0.5 * torch.sin(6283.185 * (0.2 + lane) * time) for lane in range(lanes)])


# Whole and partial frames, one sample, silence with subnormal decay, and enough
# lanes for PyTorch to split one operation between threads.
SIGNALS = {
    "noise": _noise(3, 1700), "whole frames": _noise(2, 1128, 1), "one sample": _noise(2, 1, 2),
    "click": _click(2, 3000), "tones": _tone(2, 2000), "silence": torch.zeros(2, 700),
    "loud": 40 * _noise(2, 700, 3), "many lanes": _noise(301, 40, 4),
}


@pytest.fixture
def pytorch_loops(monkeypatch):
    def run(function, *args):
        with monkeypatch.context() as patch:
            for module in (_resonator, _filterbank):
                patch.setattr(module, "loops_for", lambda tensor: None)
            return function(*args)
    return run


@needs_loops
@pytest.mark.parametrize("name", SIGNALS)
def test_same_bits_as_the_pytorch_loops(name, pytorch_loops):
    signal = SIGNALS[name]
    drive = _resonator.drive(signal)
    assert torch.equal(drive, pytorch_loops(_resonator.drive, signal))
    # A transposed drive is not contiguous in memory.
    for layout in (drive, drive.T.contiguous().T):
        assert torch.equal(_filterbank.frame_energy(layout), pytorch_loops(_filterbank.frame_energy, drive))
    assert torch.equal(_resonator.drive(signal, chunk_size=37), drive)


@needs_loops
def test_the_public_score_runs_the_c_loops_only_without_gradients(monkeypatch):
    calls = []
    # A named tuple has no settable methods, so we count at the loader.
    monkeypatch.setattr(_cpu_loops, "_load", lambda: calls.append(1) or LOOPS)
    target = _noise(2, 1500)
    preds = target * 0.8
    plain = zimtohrli(preds, target)
    assert len(calls) >= 2
    calls.clear()
    recorded = zimtohrli(preds.clone().requires_grad_(), target)
    assert not calls and torch.equal(recorded, plain)
    recorded.sum().backward()


@needs_loops
def test_transforms_modes_and_other_tensors_keep_pytorch_operations():
    class Subclass(torch.Tensor):
        pass

    class Mode(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    x = _noise(1, 8)
    assert _cpu_loops.loops_for(x) is not None
    assert _cpu_loops.loops_for(x.as_subclass(Subclass)) is None
    assert _cpu_loops.loops_for(x.double()) is None
    assert _cpu_loops.loops_for(x.to("meta")) is None
    assert _cpu_loops.loops_for(x.clone().requires_grad_()) is None
    with torch.no_grad():
        assert _cpu_loops.loops_for(x.clone().requires_grad_()) is not None
    with Mode():
        assert _cpu_loops.loops_for(x) is None
    with torch.autograd.forward_ad.dual_level():
        assert _cpu_loops.loops_for(torch.autograd.forward_ad.make_dual(x, x)) is None
    seen = []
    torch.func.vmap(lambda row: seen.append(_cpu_loops.loops_for(row)) or row)(x)
    assert seen == [None]


@needs_loops
def test_the_other_rounding_is_refused():
    import ctypes
    from pathlib import Path
    import platform
    import sys

    name = _cpu_loops.LIBRARIES[sys.platform, platform.machine()]
    library = ctypes.CDLL(str(Path(_cpu_loops.__file__).parent / "libs" / name))
    fused_is_safe = platform.machine() in ("arm64", "aarch64") or torch.backends.cpu.get_cpu_capability() != "DEFAULT"
    matches = []
    for rounding in ("two_roundings", "one_rounding")[: 2 if fused_is_safe else 1]:
        muladd = getattr(library, f"muladd_{rounding}")
        muladd.argtypes, muladd.restype = [ctypes.c_void_p] * 3 + [ctypes.c_longlong, ctypes.c_void_p], None
        matches.append(_cpu_loops._matches_addcmul(muladd))
    assert sum(matches) == 1


def test_without_a_library_the_pytorch_loops_score(monkeypatch):
    target = _noise(1, 700)
    expected = zimtohrli(target * 0.8, target)
    monkeypatch.setattr(_cpu_loops, "LIBRARIES", {})
    _cpu_loops._load.cache_clear()
    try:
        assert _cpu_loops._load() is None
        assert torch.equal(zimtohrli(target * 0.8, target), expected)
    finally:
        _cpu_loops._load.cache_clear()
