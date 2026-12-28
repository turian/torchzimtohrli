# SPDX-License-Identifier: Apache-2.0
"""The C sample loops must give the bits of the PyTorch loops, and run only where nothing can notice."""

from collections import Counter
import os

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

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
# lanes for PyTorch to split one operation between threads. On ARM the lanes at such a
# split can round differently, so we compare with PyTorch on one thread. A public call
# has at most 128 lanes, which PyTorch does not split.
SIGNALS = {
    "noise": _noise(3, 1700), "whole frames": _noise(2, 1128, 1), "one sample": _noise(2, 1, 2),
    "click": _click(2, 3000), "tones": _tone(2, 2000), "silence": torch.zeros(2, 700),
    "loud": 40 * _noise(2, 700, 3), "many lanes": _noise(301, 40, 4),
}


@pytest.fixture
def calls(monkeypatch):
    """Count the calls of both C functions. A long drive takes several resonator calls per lane."""
    calls = Counter()

    def counted(name):
        def run(*args):
            calls[name] += 1
            getattr(LOOPS, name)(*args)
        return run

    counting = _cpu_loops._Loops(counted("resonator"), counted("filterbank"))
    monkeypatch.setattr(_cpu_loops, "_load", lambda: counting)
    return calls


@needs_loops
@pytest.mark.parametrize("name", SIGNALS)
def test_same_bits_as_the_pytorch_loops(name, calls):
    signal, threads = SIGNALS[name], torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        expected = _resonator.drive(signal)
        energy = _filterbank.frame_energy(expected)
        assert not calls
        for count in (1, 3):
            torch.set_num_threads(count)
            drive = _resonator.drive(signal, compiled=True)
            assert torch.equal(drive, expected)
            assert calls["resonator"] >= len(signal) and not calls["filterbank"]
            calls.clear()
            # A transposed drive is not contiguous in memory.
            for layout in (drive, drive.T.contiguous().T):
                assert torch.equal(_filterbank.frame_energy(layout, compiled=True), energy)
                assert calls == {"filterbank": len(signal)}
                calls.clear()
        assert torch.equal(_resonator.drive(signal, chunk_size=37, compiled=True), expected)
    finally:
        torch.set_num_threads(threads)


@needs_loops
def test_the_public_score_runs_the_c_loops_only_with_auto_and_without_gradients(calls):
    target = _noise(2, 1500)
    preds = target * 0.8
    plain = zimtohrli(preds, target)
    assert calls["resonator"] >= 4 and calls["filterbank"] == 4
    calls.clear()
    assert torch.equal(zimtohrli(preds, target, backend="torch"), plain) and not calls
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

    class DispatchMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    x = _noise(1, 8)
    assert _cpu_loops.loops_for(x) is not None
    assert _cpu_loops.loops_for(x.as_subclass(Subclass)) is None
    assert _cpu_loops.loops_for(x.double()) is None
    assert _cpu_loops.loops_for(x.to("meta")) is None
    assert _cpu_loops.loops_for(x.clone().requires_grad_()) is None
    with torch.no_grad():
        assert _cpu_loops.loops_for(x.clone().requires_grad_()) is not None
    for mode in (Mode, DispatchMode):
        with mode():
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
    library = ctypes.CDLL(str(Path(_cpu_loops.__file__).with_name(name)))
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
