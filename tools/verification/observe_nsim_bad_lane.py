"""Record mapped nsim derivatives on a batch with one bad lane, without verdicts."""

import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from torchzimtohrli import _nsim

_PATH = [[0, 0], [1, 1]]


def _values(tensor):
    return [x if math.isfinite(x) else str(x) for x in tensor.detach().flatten().tolist()]


def _operands(case):
    # [lanes, 1, frames, bins]: vmap maps the lanes and nsim sees one lane at a time.
    a, b = (
        torch.tensor(case[k], dtype=torch.float32).unsqueeze(1) for k in ("reference", "estimate")
    )
    lanes = a.size(0)
    paths = torch.tensor(_PATH).repeat(lanes, 1, 1, 1)
    lengths = torch.full((lanes, 1), len(_PATH))
    return a, b, paths, lengths


def _total(a, b, paths, lengths):
    return _nsim.nsim(a, b, paths, lengths).sum()


def _derivatives():
    both = (0, 1)
    jacrev = torch.func.jacrev
    return {
        "gradient": torch.func.grad(_total, argnums=both),
        "hessian": torch.func.hessian(_total, argnums=both),
        "jacrev_jacrev": jacrev(jacrev(_total, argnums=both), argnums=both),
        "third": torch.func.jacfwd(torch.func.hessian(_total)),
    }


def _blocks(result):
    if isinstance(result, torch.Tensor):
        return [result]
    return [block for item in result for block in _blocks(item)]


def _case(case):
    a, b, paths, lengths = _operands(case)
    good = case["good_lane"]
    alone = [x[good] for x in (a, b, paths, lengths)]
    expected = {name: f(*alone) for name, f in _derivatives().items()}
    lane = case["bad_lane"]
    if case["fault"] == "length":
        lengths[lane] = 99
    else:
        paths[lane, 0, 1, 0] = 99
    mapped = {name: torch.func.vmap(f)(a, b, paths, lengths) for name, f in _derivatives().items()}
    return {
        name: {
            "bad": [_values(x[lane]) for x in _blocks(mapped[name])],
            "good": [_values(x[good]) for x in _blocks(mapped[name])],
            "alone": [_values(x) for x in _blocks(expected[name])],
        }
        for name in mapped
    }


def observe(raw):
    recipe = json.loads(raw)
    return {
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "nsim_sha256": hashlib.sha256(Path(_nsim.__file__).read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "cases": [_case(case) for case in recipe["cases"]],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    json.dump(observe(sys.stdin.buffer.read()), sys.stdout, allow_nan=False, separators=(",", ":"))
