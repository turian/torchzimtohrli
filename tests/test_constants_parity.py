"""Device-independent bitwise parity for every buffer and constant tensor."""

from __future__ import annotations

import importlib
import importlib.util
import pkgutil
import re
import struct
import sys
from typing import Any

import pytest
import torch
from torch import Tensor

import torchzimtohrli
from torchzimtohrli import _alignment, _filterbank, _resonator

_FLOAT64_SCALAR_MODULES = frozenset({"torchzimtohrli._alignment"})


def _iter_package_modules():
    """Import every submodule of torchzimtohrli, skipping optional metric when absent."""
    has_torchmetrics = importlib.util.find_spec("torchmetrics") is not None
    modules = [torchzimtohrli]
    for info in sorted(
        pkgutil.walk_packages(torchzimtohrli.__path__, torchzimtohrli.__name__ + "."),
        key=lambda item: item.name,
    ):
        if info.name == "torchzimtohrli.metric" and not has_torchmetrics:
            continue
        modules.append(importlib.import_module(info.name))
    return modules


def _is_numeric_sequence(value: Any) -> bool:
    return (
        isinstance(value, (tuple, list))
        and len(value) > 0
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value)
    )


def collect_device_constants(device: torch.device) -> dict[str, Tensor]:
    """Programmatically collect every registered buffer and constant tensor on device."""
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())

    collected: dict[str, Tensor] = {}

    for mod in _iter_package_modules():
        mod_name = mod.__name__
        for attr, value in sorted(vars(mod).items()):
            if attr.startswith("__"):
                continue
            if (
                isinstance(value, type)
                and issubclass(value, torch.nn.Module)
                and value.__module__ == mod_name
            ):
                instance = value().to(target)
                for buf_name, buf in instance.named_buffers():
                    collected[f"{mod_name}.{value.__name__}.buffer.{buf_name}"] = buf.detach()
                for param_name, param in instance.named_parameters():
                    collected[f"{mod_name}.{value.__name__}.param.{param_name}"] = param.detach()
                for state_name, state_val in instance.state_dict().items():
                    if isinstance(state_val, Tensor):
                        key = f"{mod_name}.{value.__name__}.state.{state_name}"
                        collected[key] = state_val.detach()
                metric_state = getattr(instance, "metric_state", None)
                if isinstance(metric_state, dict):
                    for state_name, state_val in metric_state.items():
                        if isinstance(state_val, Tensor):
                            key = f"{mod_name}.{value.__name__}.metric_state.{state_name}"
                            collected[key] = state_val.detach()
            elif isinstance(value, Tensor):
                collected[f"{mod_name}.{attr}"] = value.detach().to(device=target)
            elif _is_numeric_sequence(value):
                collected[f"{mod_name}.{attr}"] = torch.tensor(
                    value, device=target, dtype=torch.float32
                )
            elif isinstance(value, float):
                dtype = torch.float64 if mod_name in _FLOAT64_SCALAR_MODULES else torch.float32
                collected[f"{mod_name}.{attr}"] = torch.tensor(value, device=target, dtype=dtype)

    # Device-computed tables and runtime parameter layouts.
    coeff = _filterbank._coefficients(target)
    for field in coeff._fields:
        collected[f"torchzimtohrli._filterbank._coefficients.{field}"] = getattr(coeff, field)

    zero_drive = torch.zeros((1, 1), device=target, dtype=torch.float32)
    initial_state = _filterbank._initial_state(zero_drive, coeff)
    collected["torchzimtohrli._filterbank._initial_state.phase"] = initial_state.phase

    collected["torchzimtohrli._resonator.taps"] = torch.tensor(
        (_resonator._RESONATOR, _resonator._LINEAR), device=target, dtype=torch.float32
    )
    collected["torchzimtohrli._resonator.feedback"] = torch.tensor(
        (_resonator._MUL0, _resonator._MUL1), device=target, dtype=torch.float32
    )

    return {key: collected[key] for key in sorted(collected)}


def _ordered_ieee_int(bits: int, width: int) -> int:
    sign_mask = 1 << (width - 1)
    if bits & sign_mask:
        return (~bits) & ((1 << width) - 1)
    return bits | sign_mask


def _raw_view(tensor: Tensor) -> tuple[Tensor, int]:
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    size = flat.element_size()
    if size == 4:
        return flat.view(torch.uint32), 32
    if size == 8:
        return flat.view(torch.uint64), 64
    return flat.view(torch.uint8), 8


def bitwise_diff(lhs: Tensor, rhs: Tensor) -> dict[str, Any] | None:
    """Return None when lhs and rhs are 0-ULP bitwise identical, else mismatch details."""
    if lhs.shape != rhs.shape or lhs.dtype != rhs.dtype:
        return {
            "reason": "metadata_mismatch",
            "lhs_shape": tuple(lhs.shape),
            "rhs_shape": tuple(rhs.shape),
            "lhs_dtype": str(lhs.dtype),
            "rhs_dtype": str(rhs.dtype),
        }

    lhs_raw, width = _raw_view(lhs)
    rhs_raw, _ = _raw_view(rhs)
    if torch.equal(lhs_raw, rhs_raw):
        return None

    mismatch = (lhs_raw != rhs_raw).nonzero(as_tuple=False).reshape(-1).tolist()
    lhs_flat = lhs.detach().cpu().contiguous().reshape(-1)
    rhs_flat = rhs.detach().cpu().contiguous().reshape(-1)

    is_float = lhs.is_floating_point() and width in (32, 64)
    hex_digits = width // 4
    max_ulp = -1
    max_abs = 0.0
    worst_idx = mismatch[0]
    worst_lhs_bits = 0
    worst_rhs_bits = 0

    for idx in mismatch:
        lb = int(lhs_raw[idx].item())
        rb = int(rhs_raw[idx].item())
        if is_float:
            ulp = abs(_ordered_ieee_int(lb, width) - _ordered_ieee_int(rb, width))
            diff_abs = abs(float(lhs_flat[idx].item()) - float(rhs_flat[idx].item()))
        else:
            ulp = abs(lb - rb)
            diff_abs = float(ulp)
        if ulp > max_ulp:
            max_ulp = ulp
            worst_idx = idx
            worst_lhs_bits = lb
            worst_rhs_bits = rb
        if diff_abs > max_abs:
            max_abs = diff_abs

    first_idx = mismatch[0]
    first_lb = int(lhs_raw[first_idx].item())
    first_rb = int(rhs_raw[first_idx].item())
    return {
        "reason": "bit_mismatch",
        "dtype": str(lhs.dtype),
        "shape": tuple(lhs.shape),
        "mismatch_count": len(mismatch),
        "max_ulp": max_ulp,
        "max_abs": max_abs,
        "first_index": first_idx,
        "first_lhs_hex": f"0x{first_lb:0{hex_digits}x}",
        "first_rhs_hex": f"0x{first_rb:0{hex_digits}x}",
        "worst_index": worst_idx,
        "worst_lhs_hex": f"0x{worst_lhs_bits:0{hex_digits}x}",
        "worst_rhs_hex": f"0x{worst_rhs_bits:0{hex_digits}x}",
    }


def compare_device_constants(
    reference_device: torch.device, target_device: torch.device
) -> tuple[dict[str, Tensor], dict[str, dict[str, Any]]]:
    """Collect and bitwise-compare every constant/buffer across two devices."""
    ref = collect_device_constants(reference_device)
    tgt = collect_device_constants(target_device)
    if ref.keys() != tgt.keys():
        missing = sorted(ref.keys() - tgt.keys())
        extra = sorted(tgt.keys() - ref.keys())
        raise AssertionError(
            f"constant inventory keys differ between {reference_device} and {target_device}: "
            f"missing={missing}, extra={extra}"
        )
    mismatches: dict[str, dict[str, Any]] = {}
    for key in ref:
        diff = bitwise_diff(ref[key], tgt[key])
        if diff is not None:
            mismatches[key] = diff
    return ref, mismatches


def test_constants_inventory_is_complete_and_deterministic_on_cpu():
    cpu = torch.device("cpu")
    first, mismatches = compare_device_constants(cpu, cpu)
    assert mismatches == {}, f"CPU constant collection is not deterministic: {mismatches}"

    required = {
        "torchzimtohrli._filterbank.FREQUENCIES_HZ",
        "torchzimtohrli._filterbank._coefficients.decay",
        "torchzimtohrli._filterbank._coefficients.gain",
        "torchzimtohrli._filterbank._coefficients.cosine",
        "torchzimtohrli._filterbank._coefficients.negative_sine",
        "torchzimtohrli._filterbank._coefficients.weight",
        "torchzimtohrli._filterbank._coefficients.complement",
        "torchzimtohrli._filterbank._initial_state.phase",
        "torchzimtohrli._resonator._RESONATOR",
        "torchzimtohrli._resonator._LINEAR",
        "torchzimtohrli._resonator._MUL0",
        "torchzimtohrli._resonator._MUL1",
        "torchzimtohrli._resonator.taps",
        "torchzimtohrli._resonator.feedback",
        "torchzimtohrli._perceptual._GAIN",
        "torchzimtohrli._perceptual._SLOPE",
        "torchzimtohrli._perceptual._NOISE",
        "torchzimtohrli._perceptual._FRAME_RATE",
        "torchzimtohrli._perceptual._DOWN",
        "torchzimtohrli._perceptual._UP",
        "torchzimtohrli._alignment._POWER",
        "torchzimtohrli._alignment._DISCOUNT",
        "torchzimtohrli._alignment._BORDER",
        "torchzimtohrli._nsim.STRUCTURE_FLOOR",
    }
    if importlib.util.find_spec("torchmetrics") is not None:
        required.update(
            {
                "torchzimtohrli.metric.Zimtohrli.metric_state.sum_distance",
                "torchzimtohrli.metric.Zimtohrli.metric_state.total",
            }
        )
    missing = sorted(required - first.keys())
    assert not missing, f"missing expected constants/buffers: {missing}"

    for name, tensor in first.items():
        assert tensor.device.type == "cpu", name
        if tensor.is_floating_point():
            assert torch.isfinite(tensor).all(), f"nonfinite constant {name}"


def test_bitwise_comparator_catches_one_ulp_and_signed_zero():
    base32 = torch.tensor([0.0, 1.0, 0.990283012], dtype=torch.float32)
    shifted32 = base32.clone()
    shifted32[2] = torch.nextafter(shifted32[2], torch.tensor(0.0, dtype=torch.float32))
    diff32 = bitwise_diff(base32, shifted32)
    assert diff32 is not None
    assert diff32["mismatch_count"] == 1
    assert diff32["max_ulp"] == 1
    assert diff32["first_index"] == 2

    neg_zero = torch.tensor([-0.0, 1.0, 0.990283012], dtype=torch.float32)
    diff_sign = bitwise_diff(base32, neg_zero)
    assert diff_sign is not None
    assert diff_sign["mismatch_count"] == 1
    assert diff_sign["first_index"] == 0
    assert diff_sign["first_lhs_hex"] == "0x00000000"
    assert diff_sign["first_rhs_hex"] == "0x80000000"

    base64 = torch.tensor([0.90394786214451761], dtype=torch.float64)
    bits64 = struct.unpack("<Q", struct.pack("<d", base64.item()))[0] ^ 1
    shifted64 = torch.tensor([struct.unpack("<d", struct.pack("<Q", bits64))[0]], dtype=torch.float64)
    diff64 = bitwise_diff(base64, shifted64)
    assert diff64 is not None
    assert diff64["max_ulp"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.no_grad()
def test_cuda_constants_and_buffers_match_cpu_bitwise():
    cpu = torch.device("cpu")
    cuda = torch.device("cuda", torch.cuda.current_device())
    _, mismatches = compare_device_constants(cpu, cuda)
    if mismatches:
        pytest.fail(f"CPU-vs-CUDA constant/buffer mismatches: {mismatches}")


def _walk_literals(source: str) -> set[str]:
    """Hex words of every floating literal in the CUDA walk source. An f suffix rounds to float32."""
    literals = re.findall(r"(?<![\w.])(\d+\.\d+(?:[eE][+-]?\d+)?)([fF]?)", source)
    return {(torch.tensor(float(text)).item() if suffix else float(text)).hex() for text, suffix in literals}


def test_cuda_walk_literals_match_independent_authorities():
    """The walk has no tables to compare at run time, so check its literals here."""
    expected = {
        (0.0).hex(),  # the origin of the cumulative grid
        # std::numeric_limits<double>::max(), the border cost of Google's DTW.
        sys.float_info.max.hex(),
        # `static const double kMul00 = 0.90394786214451761;` in cpp/zimt/zimtohrli.cc at
        # google/zimtohrli bca3c9cd, written here as its binary64 value.
        "0x1.ced24112664ecp-1",
    }
    assert _walk_literals(_alignment._WALK_SOURCE) == expected
    # One changed digit of the discount must not pass, nor one rounded to float32.
    for changed in ("0.90394786214451772", "0.90394786214451761f"):
        planted = _alignment._WALK_SOURCE.replace("0.90394786214451761", changed)
        assert planted != _alignment._WALK_SOURCE
        assert _walk_literals(planted) != expected
