"""Return the alignment paths that CUDA takes on supplied frames.

The input is a JSON list of grids. Each grid holds a palette of frames, as 128
binary32 words of eight hex digits, and the palette index of every reference
and estimate frame. For each grid we return only the paths of the fused and
rolling routes.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torchzimtohrli import _alignment


def frames(grid, side):
    palette = torch.tensor(
        [[int(word[k:k + 8], 16) for k in range(0, 1024, 8)] for word in grid["palette"]],
        dtype=torch.int64,
    ).to(torch.int32).view(torch.float32)
    return palette[grid[side]][None].cuda()


def observe(grid):
    reference, estimate = frames(grid, "reference"), frames(grid, "estimate")
    observed = {}
    for route, fused in (("fused", True), ("rolling", False)):
        with patch.object(_alignment, "_cuda_walk", wraps=_alignment._cuda_walk) as walk:
            paths, lengths = _alignment.align(reference, estimate, fused=fused)
        if walk.call_count != int(fused):
            raise RuntimeError(f"the {route} route did not run")
        observed[route] = paths[0, : lengths[0]].tolist()
    return observed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    print(json.dumps([observe(grid) for grid in json.loads(args.inputs.read_bytes())]))
