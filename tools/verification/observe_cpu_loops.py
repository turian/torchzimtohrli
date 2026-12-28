"""Score waveforms with the installed C sample loops and with the PyTorch loops, without verdicts.

We count each call of the compiled functions, and take a digest of the frame energies
that the scorer itself reads.
"""

import hashlib
import json
import platform
import sys
from unittest.mock import patch

import torch
from torchzimtohrli import _api, _cpu_loops, zimtohrli


def _bytes(tensor):
    return bytes(tensor.contiguous().view(torch.uint8).flatten().tolist())


def _score(case, backend):
    calls, energies = {"resonator": 0, "filterbank": 0}, []
    loops, frame_energy = _cpu_loops._load(), _api.frame_energy

    def counted(name):
        def run(*args):
            calls[name] += 1
            return getattr(loops, name)(*args)
        return run

    def recorded(*args, **kwargs):
        energies.append(frame_energy(*args, **kwargs))
        return energies[-1]

    counting = None if loops is None else type(loops)(counted("resonator"), counted("filterbank"))
    with patch.object(_cpu_loops, "_load", lambda: counting), patch.object(_api, "frame_energy", recorded):
        scores = zimtohrli(*(torch.tensor(case[name], dtype=torch.float32) for name in ("preds", "target")),
                           backend=backend)
    return calls | {
        "score_bits": scores.flatten().view(torch.int32).tolist(),
        "energy_shapes": [list(energy.shape) for energy in energies],
        "energy_sha256": [hashlib.sha256(_bytes(energy)).hexdigest() for energy in energies],
    }


@torch.no_grad()
def observe(raw):
    recipe = json.loads(raw)
    return {
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "system": [sys.platform, platform.machine()],
        "torch": torch.__version__,
        "dispatch": torch.backends.cpu.get_cpu_capability(),
        "cases": [{backend: _score(case, backend) for backend in ("auto", "torch")} for case in recipe["cases"]],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    json.dump(observe(sys.stdin.buffer.read()), sys.stdout, allow_nan=False)
