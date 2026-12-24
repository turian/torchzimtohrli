"""Score supplied waveform files through the installed public CPU API, in the supplied call order."""

import hashlib
import json
import platform
import sys
from pathlib import Path

import torch
import torchzimtohrli
from torchzimtohrli.functional import zimtohrli


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read(directory, name, role):
    array = json.loads((directory / f"{name}.json").read_bytes())[role]
    # Each word is the big-endian hexadecimal form of one binary32 sample.
    data = bytearray(b"".join(bytes.fromhex(word)[::-1] for word in array["words"]))
    return torch.frombuffer(data, dtype=torch.float32).reshape(array["shape"])


def digests(batch):
    lanes = batch.reshape(-1, batch.shape[-1])
    return [sha256(bytes(lane.contiguous().view(torch.uint8).tolist())) for lane in lanes]


@torch.inference_mode()
def observe(recipe, directory):
    calls = []
    for names in recipe["calls"]:
        batches = {}
        for role in ("reference", "estimate"):
            waves = [read(directory, name, role) for name in names]
            batches[role] = torch.stack(waves) if recipe["batched"] else waves[0]
        scores = zimtohrli(batches["estimate"], batches["reference"], fs=48000)
        if scores.dtype != torch.float32 or scores.device.type != "cpu":
            raise ValueError("unexpected channel output")
        calls.append({
            "shape": list(batches["estimate"].shape),
            "output_shape": list(scores.shape),
            "reference_sha256": digests(batches["reference"]),
            "estimate_sha256": digests(batches["estimate"]),
            "distances": scores.flatten().tolist(),
        })
    package = Path(torchzimtohrli.__file__).parent
    return {
        "environment": {
            "module_sha256": {p.name: sha256(p.read_bytes()) for p in sorted(package.glob("*.py"))},
            "python": platform.python_version(),
            "torch": torch.__version__,
            "machine": platform.machine(),
            "cpu_dispatch": torch.backends.cpu.get_cpu_capability(),
            "threads": torch.get_num_threads(),
        },
        "calls": calls,
    }


if __name__ == "__main__":
    recipe, directory = map(Path, sys.argv[1:])
    print(json.dumps(observe(json.loads(recipe.read_bytes()), directory), allow_nan=False))
