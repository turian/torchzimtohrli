"""Replay two filterbank frames with controlled coefficient substitutions."""

import hashlib
import json
import math
import os
from pathlib import Path

import pytest
import torch

from benchmarks.measure import cuda_runtime_version, nvidia_driver, scorer_digest
from test_batch import _checkpoint_inputs
from torchzimtohrli import _filterbank as bank
from torchzimtohrli._resonator import drive


_GROUPS = {
    "rotations": ("cosine", "negative_sine"),
    "window": ("weight", "complement"),
    "decay_gain": ("decay", "gain"),
    "all": bank._Coefficients._fields,
}


def _digest(x):
    return hashlib.sha256(x.numpy().astype("<f4", copy=False).tobytes()).hexdigest()


def _compare(left, right, *, keep_changes=False):
    """Count unequal binary32 words in logical row order, including signed zero."""
    a, b = left.cpu().contiguous(), right.cpu().contiguous()
    assert a.shape == b.shape and a.numel()
    assert a.dtype == b.dtype == torch.float32
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    changes = (a.view(torch.int32) != b.view(torch.int32)).nonzero()
    record = {
        "shape": list(a.shape), "different": len(changes), "first": None,
        "max_abs": (a.double() - b.double()).abs().amax().item(),
        "left_sha256": _digest(a), "right_sha256": _digest(b),
    }
    if len(changes):
        index = tuple(changes[0].tolist())
        record["first"] = {
            "index": list(index), "values": [a[index].item(), b[index].item()],
            "words": [f"{t.view(torch.int32)[index].item() & 0xffffffff:08x}" for t in (a, b)],
        }
    if keep_changes:
        assert a.ndim == 1
        record["changes"] = [
            [i, f"{x & 0xffffffff:08x}", f"{y & 0xffffffff:08x}"]
            for i, x, y in zip(
                changes[:, 0].tolist(),
                a.view(torch.int32)[changes[:, 0]].tolist(),
                b.view(torch.int32)[changes[:, 0]].tolist(),
                strict=True,
            )
        ]
    return record


def _terms(device):
    # Reconstruct the arguments to the elementary functions independently
    # on each device. The replay itself consumes the package's coefficients.
    hz = torch.tensor(bank.FREQUENCIES_HZ, device=device, dtype=torch.float32)
    product = hz[1:] * hz[:-1]
    edges = product.double().sqrt().float()
    position = torch.arange(564, device=device, dtype=torch.float32) + 0.5
    exponent = 8.0246040186567118 * ((2.0 / 564) * position - 1.0)
    return {
        "hz": hz, "product": product, "edges": edges, "bandwidth": edges[1:] - edges[:-1],
        "angle": hz[1:-1] * (math.tau / 48000), "exponent": exponent,
        "exp": exponent.double().exp().float(),
    }


def _energies(samples, coeff):
    assert all(t.device == samples.device for t in coeff)
    frames, state = bank._process(samples, bank._initial_state(samples, coeff), coeff)
    assert len(frames) == 2 and state.offset == 0
    result = torch.stack(frames, dim=1)
    assert result.device == samples.device and result.shape == (samples.size(0), 2, 128)
    return result


def _replay(samples, cpu, local, report):
    device = local.gain.device
    supplied = bank._Coefficients(*(x.to(device, copy=True) for x in cpu))
    assert samples.device.type == "cpu" and samples.shape[1] == 1128
    target = samples.to(device, copy=True)
    report["drive"] = _compare(samples, target)
    assert not report["drive"]["different"]
    fields = report["coefficients"] = {}
    for name in cpu._fields:
        original = getattr(cpu, name)
        assert not _compare(original, getattr(supplied, name))["different"], name
        fields[name] = _compare(original, getattr(local, name), keep_changes=True)

    host = _energies(samples, cpu)
    baseline = _energies(target, local)
    results = report["frames"] = {"independent": _compare(host, baseline)}
    for group, names in _GROUPS.items():
        variant = local._replace(**{name: getattr(supplied, name) for name in names})
        results[group] = _compare(host, _energies(target, variant))
    restored = _energies(target, local)
    results["restored"] = _compare(host, restored)
    report["restoration"] = _compare(baseline, restored)
    assert not report["restoration"]["different"], report["restoration"]
    assert _compare(samples, target) == report["drive"]


def test_compare_signed_zero_and_nonfinite():
    result = _compare(torch.tensor([0.0]), torch.tensor([-0.0]), keep_changes=True)
    assert result["different"] == 1 and result["max_abs"] == 0
    assert result["first"]["words"] == ["00000000", "80000000"]
    assert result["changes"] == [[0, "00000000", "80000000"]]
    with pytest.raises(AssertionError):
        _compare(torch.zeros(1), torch.tensor([float("nan")]))


@pytest.mark.parametrize("group", ["rotations", "window"])
def test_one_corrupted_group_is_repaired_by_its_own_operands(group):
    samples = torch.zeros(1, 1128)
    samples[0, [0, 1, 563, 565]] = torch.tensor([0.5, -1.0, -0.5, 1.0])
    cpu = bank._coefficients(samples.device)
    corrupted = cpu._replace(**{k: getattr(cpu, k).flip(0) for k in _GROUPS[group]})
    report = {}
    _replay(samples, cpu, corrupted, report)
    outcomes = report["frames"]
    assert outcomes["independent"]["different"] > 0
    for name in _GROUPS:
        if name in (group, "all"):
            assert outcomes[name]["different"] == 0
        else:
            assert outcomes[name] == outcomes["independent"]


@torch.no_grad()
def test_checkpoint_coefficient_replay():
    requested = os.environ.get("TORCHZIMTOHRLI_COEFFICIENTS")
    if requested is None:
        pytest.skip("opt in with TORCHZIMTOHRLI_COEFFICIENTS=cpu or cuda")
    assert requested in {"cpu", "cuda"}
    cpu = torch.device("cpu")
    device = cpu
    report = {
        "check": "coefficient-replay-v1", "device": requested, "status": "FAIL",
        "torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
        "scorer_sha256": scorer_digest(Path(bank.__file__).parent),
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cpu_dispatch": torch.backends.cpu.get_cpu_capability(), "threads": torch.get_num_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "fp32_precision": getattr(torch.backends, "fp32_precision", None),
    }
    try:
        if requested == "cuda":
            if not torch.cuda.is_available():
                report.update(status="BLOCKED", reason="CUDA unavailable")
                pytest.fail("requested CUDA replay cannot run")
            device = torch.device("cuda", torch.cuda.current_device())
            report.update(
                gpu=torch.cuda.get_device_name(device), capability=torch.cuda.get_device_capability(device),
                driver=nvidia_driver(), cuda_runtime_version=cuda_runtime_version(torch),
            )
            torch.cuda.synchronize(device)
        x, y = _terms(cpu), _terms(device)
        report["terms"] = {k: _compare(x[k], y[k]) for k in x}
        ref, est = _checkpoint_inputs(2, cpu, 384_000).unbind(-1)
        prefix = torch.cat([t.flatten(0, 1)[:, :1159] for t in (ref, est)])
        report["waveform_prefix_sha256"] = _digest(prefix)
        samples = drive(prefix)[:, :1128]
        assert samples.shape == (56, 1128)
        host, local = bank._coefficients(cpu), bank._coefficients(device)
        assert all(t.device == cpu for t in host)
        assert all(t.device == device for t in local)
        _replay(samples, host, local, report)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        report["status"] = "MEASURED"
    finally:
        print("\nCOEFFICIENT_REPLAY " + json.dumps(report, allow_nan=False), flush=True)
