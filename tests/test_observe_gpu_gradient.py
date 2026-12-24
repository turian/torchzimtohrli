"""Check on CPU that the GPU gradient observer counts only kernels that ran.

Stand-in kernels replace the compiled ones, so no gradient value is checked here.
"""

from contextlib import nullcontext
from hashlib import sha256

import pytest
import torch
import torch.cuda._utils as cuda_utils

from tools.verification.gpu_loader import binary_format
from tools.verification.observe_front_end_gradient import _nodes
from tools.verification.observe_gpu_gradient import KERNELS, launches, watched
from torchzimtohrli import _cuda_fused, _filterbank, _resonator

GRADIENT = ["resonate_adjoint", "bank_adjoint"]
CUBIN = b"\x7fELF gradient"


def _none():
    return dict.fromkeys(KERNELS, 0)


def test_launches_belong_to_the_case_that_completed_them(monkeypatch):
    def fails(**launch):
        raise RuntimeError("launch failed")

    kernels = {"fir": lambda **launch: None, "bank": fails}
    monkeypatch.setattr(cuda_utils, "_cuda_load_module", lambda binary, names: kernels)
    synchronized = []
    with watched(binary_format) as (modules, counts):
        loaded = cuda_utils._cuda_load_module(CUBIN, ["fir", "bank"])

        def run(times):
            for _ in range(times):
                loaded["fir"]()
            with pytest.raises(RuntimeError):
                loaded["bank"]()
            return times

        results, completed = launches([2, 0, 1], run, lambda: synchronized.append(1), counts)
    assert results == [2, 0, 1] and len(synchronized) == 3
    assert completed == [_none() | {"fir": n} for n in (2, 0, 1)]
    assert modules == [{
        "names": ["fir", "bank"], "sha256": sha256(CUBIN).hexdigest(), "artifact_format": "cubin",
    }]


def test_a_fallback_inside_the_hand_written_node_records_no_launch(monkeypatch):
    stand_ins = {
        "bank_adjoint": lambda *, args, **launch: args[2].zero_(),
        "resonate_adjoint": lambda *, args, **launch: args[1].zero_(),
    }

    def recorded(pcm):
        drive = _resonator.drive(pcm)
        return drive, _filterbank.frame_energy(drive)

    def kernels(device, **options):
        module = cuda_utils._cuda_load_module(CUBIN, GRADIENT)
        return tuple(module[name] for name in GRADIENT)

    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(cuda_utils, "_cuda_load_module", lambda binary, names: stand_ins)
    monkeypatch.setattr(_cuda_fused, "frontend", recorded)
    monkeypatch.setattr(_cuda_fused, "_kernels", kernels)

    def run(create_graph):
        pcm = (torch.arange(1200.0).reshape(2, 600) / 1200).requires_grad_()
        outputs = _cuda_fused._Frontend.apply(pcm)
        torch.autograd.grad(outputs, pcm, [x.detach() for x in outputs], create_graph=create_graph)
        return _nodes(outputs)

    with watched(binary_format) as (_, counts):
        nodes, completed = launches([False, True], run, lambda: None, counts)
    # create_graph=True differentiates the recorded operations inside the same node,
    # so the node's name alone would report kernels that never ran.
    assert all("_FrontendBackward" in names for names in nodes)
    assert completed == [_none() | dict.fromkeys(GRADIENT, 1), _none()]
