"""Check the independent observer's format and binary32 input distinctions."""

import torch

from tools.verification.gpu_loader import binary_format, operands


def test_module_format_uses_actual_bytes():
    assert binary_format(b"\x7fELF\x00") == "cubin"
    assert binary_format(b".version 8.7\n.target sm_89\n.visible .entry fir") == "ptx"
    assert binary_format(b"nvrtcGetCUBIN") == "unknown"
    assert binary_format(b".version 8.7") == "unknown"


def test_three_lanes_for_uneven_replicas():
    preds, target = operands()
    assert preds.dtype == target.dtype == torch.float32
    assert preds.shape == target.shape == (3, 5640)
    assert torch.equal(preds[0], target[0] / 2)
    assert torch.equal(preds[1], target[1])
    assert not torch.equal(preds[2], target[2])
