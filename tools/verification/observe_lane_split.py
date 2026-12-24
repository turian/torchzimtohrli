"""Observe supplied lanes scored in a batch and alone, at supplied CPU thread counts."""

import hashlib
import json
import struct
import sys

import torch

from torchzimtohrli import _nsim, zimtohrli


def _floats(bits):
    # The verifier sends exact binary32 words.
    return torch.tensor(bits, dtype=torch.int64).to(torch.int32).view(torch.float32)


def _digest(tensor):
    words = tensor.contiguous().view(torch.int32).flatten().tolist()
    return hashlib.sha256(struct.pack(f"<{len(words)}i", *words)).hexdigest()


def _lanes(reference, estimate, paths):
    """One internal NSIM call. Return each lane's intermediate and final bits."""
    lanes, steps = reference.shape[0], paths.shape[0]
    trace = {}
    similarity = _nsim.nsim(
        reference,
        estimate,
        paths.expand(lanes, -1, -1),
        torch.full((lanes,), steps),
        trace=trace,
    )
    return [
        {
            "intensity": _digest(trace["intensity"][lane]),
            "structure": _digest(trace["structure"][lane]),
            "similarity": _digest(similarity[lane : lane + 1]),
        }
        for lane in range(lanes)
    ]


@torch.no_grad()
def observe(raw):
    recipe = json.loads(raw)
    features, waves = recipe["features"], recipe["waves"]
    shape = (features["lanes"], features["steps"], features["bins"])
    reference = _floats(features["reference_bits"]).view(shape)
    estimate = _floats(features["estimate_bits"]).view(shape)
    paths = torch.tensor(features["paths"])
    target = _floats(waves["reference_bits"])
    preds = _floats(waves["estimate_bits"])
    runs = []
    for threads in recipe["threads"]:
        torch.set_num_threads(threads)
        alone = [
            _lanes(reference[row : row + 1], estimate[row : row + 1], paths)[0]
            for row in range(shape[0])
        ]
        runs.append(
            {
                "threads": torch.get_num_threads(),
                "nsim_batch": _lanes(reference, estimate, paths),
                "nsim_alone": alone,
                "score_batch": [_digest(x) for x in zimtohrli(preds, target).split(1)],
                "score_alone": [
                    _digest(zimtohrli(pred, one).reshape(1))
                    for pred, one in zip(preds, target)
                ],
            }
        )
    return {
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "torch": torch.__version__,
        "cpu": torch.backends.cpu.get_cpu_capability(),
        "runs": runs,
    }


if __name__ == "__main__":
    json.dump(observe(sys.stdin.buffer.read()), sys.stdout, allow_nan=False)
