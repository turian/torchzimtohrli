"""Return the CPU paths that an installed wheel picks on supplied inputs, without verdicts.

`pairs` are single matrices of frames and bands, and their lengths may differ.
`waves` go through the public scorer, and we record what it passes to alignment.
"""

import hashlib
import json
import sys
from unittest.mock import patch

import torch
from torchzimtohrli import _alignment, _api, zimtohrli


def _tensor(values):
    return torch.tensor(values, dtype=torch.float32)


def _route(paths, lengths):
    return paths[0, : lengths[0]].tolist()


def _wave(pair):
    calls = []

    def record(reference, estimate, **options):
        result = _alignment.align(reference, estimate, **options)
        calls.append((reference, estimate, result))
        return result

    with patch.object(_api, "align", record):
        distance = zimtohrli(_tensor(pair["estimate"]), _tensor(pair["reference"]))
    ((reference, estimate, route),) = calls
    return {
        "distance": distance.item(),
        "reference": reference[0].tolist(),
        "estimate": estimate[0].tolist(),
        "path": _route(*route),
    }


@torch.no_grad()
def observe(raw):
    recipe = json.loads(raw)
    return {
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "cpu_dispatch": torch.backends.cpu.get_cpu_capability(),
        "paths": [
            _route(*_alignment.align(_tensor([p["reference"]]), _tensor([p["estimate"]])))
            for p in recipe["pairs"]
        ],
        # Repeated frames, so every interior cell of one matrix has the same distance.
        "equal_costs": [
            _alignment.alignment_trace(
                torch.full((1, rows, 1), value), torch.zeros(1, cols, 1)
            ).deltas[0, 1:, 1:].tolist()
            for value, rows, cols in recipe["equal_costs"]
        ],
        "waves": [_wave(pair) for pair in recipe["waves"]],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    json.dump(observe(sys.stdin.buffer.read()), sys.stdout, allow_nan=False)
