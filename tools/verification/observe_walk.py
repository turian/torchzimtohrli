"""Measure installed alignment on supplied pairs of feature matrices."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torchzimtohrli import _alignment


def tensor(value):
    return {"device": str(value.device), "dtype": str(value.dtype), "values": value.tolist()}


def observe(pair, device):
    reference, estimate = torch.tensor(pair, device=device, dtype=torch.float32).split(1)
    grids = []
    if reference.is_cuda:
        # Audit the grid actually passed to the fused kernel.
        with patch.object(_alignment, "_cuda_walk", wraps=_alignment._cuda_walk) as walk:
            paths, lengths = _alignment.align(reference, estimate, fused=True)
        grids = [call.args[0] for call in walk.call_args_list]
    else:
        paths, lengths = _alignment.align(reference, estimate)
    if grids:
        audit_paths, audit_lengths, costs = _alignment._cuda_walk(grids[0], audit=True)
    else:
        trace = _alignment.alignment_trace(reference, estimate)
        audit_paths, audit_lengths, costs = trace.paths, trace.lengths, trace.costs
    return {
        "fused_calls": len(grids),
        "paths": tensor(paths),
        "lengths": tensor(lengths),
        "audit_paths": tensor(audit_paths),
        "audit_lengths": tensor(audit_lengths),
        "costs": tensor(costs),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    pairs = json.loads(args.inputs.read_bytes())
    print(json.dumps([observe(pair, args.device) for pair in pairs], allow_nan=False))
