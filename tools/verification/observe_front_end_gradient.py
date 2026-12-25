"""Return the installed front end's waveform gradients for supplied cotangents, without verdicts.

The front end maps a waveform to its filter drive and its frame energies. For each
case we return the gradient of the two weighted sums, computed by ordinary reverse
mode and again under a non-reentrant checkpoint, and the names of the graph nodes.

That checkpoint stands alone: no other hook surrounds it. On main it uses PyTorch's
recorded graph. The checkpoint-adjoint branch, which is not on main yet, gives such a
checkpoint the hand-written backward pass. The node names show which one ran.

The CUDA front end takes lanes in pairs. On CUDA we send each case as the first of
two lanes and report only that lane. On CPU we send the case alone.
"""

import hashlib
import json
import sys

import torch
from torch.utils.checkpoint import checkpoint
from torchzimtohrli import _filterbank, _resonator


def _tensor(values, device):
    return torch.tensor(values, dtype=torch.float32, device=device)


def _front_end(waveform):
    if waveform.is_cuda:
        from torchzimtohrli._cuda_fused import differentiable_frontend, reverse_only

        # The public scorer asks the same question, but also requires 256 samples.
        # We take the kernels at any length, so that short cases check them too.
        if reverse_only(waveform):
            return differentiable_frontend(waveform)
    drive = _resonator.drive(waveform)
    return drive, _filterbank.frame_energy(drive)


def _nodes(outputs):
    names, queue = set(), [output.grad_fn for output in outputs]
    seen = set(queue)
    while queue:
        node = queue.pop()
        names.add(node.name())
        fresh = {child for child, _ in node.next_functions if child is not None} - seen
        seen |= fresh
        queue.extend(fresh)
    return sorted(name for name in names if "torch::autograd" not in name)


def _takes_pairs(device):
    """Whether the front end on this device refuses an odd number of lanes."""
    return torch.device(device).type == "cuda"


def _lanes(values, device):
    """Return the case's lane, followed where needed by its reversal in time."""
    lane = _tensor(values, device)
    return torch.stack((lane, lane.flip(0))) if _takes_pairs(device) else lane[None]


def lane_gradients(case, device):
    """Run one case both ways and keep every lane."""
    waveforms = _lanes(case["waveform"], device)
    cotangents = (_lanes(case["drive"], device), _lanes(case["energy"], device))
    lanes = [{} for _ in waveforms]
    for name, run in (
        ("plain", _front_end),
        ("checkpointed", lambda x: checkpoint(_front_end, x, use_reentrant=False)),
    ):
        leaf = waveforms.clone().requires_grad_()
        outputs = run(leaf)
        nodes = _nodes(outputs)
        (gradient,) = torch.autograd.grad(outputs, leaf, cotangents)
        for lane, values in zip(lanes, gradient.tolist(), strict=True):
            lane[name] = {"gradient": values, "nodes": nodes}
    return lanes


def _case(case, device):
    return lane_gradients(case, device)[0]


def observe(raw, device):
    recipe = json.loads(raw)
    return {
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(device) if device != "cpu" else "cpu",
        "cases": [_case(case, device) for case in recipe["cases"]],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    json.dump(observe(sys.stdin.buffer.read(), device), sys.stdout, allow_nan=False)
