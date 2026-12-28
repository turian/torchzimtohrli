"""Return the installed front end's waveform gradients for supplied cotangents, without verdicts.

The front end maps a waveform to its filter drive and its frame energies. For each
case we return the gradient of the two weighted sums, computed by ordinary reverse
mode and again under a non-reentrant checkpoint, and the names of the graph nodes.

That checkpoint stands alone: no other hook surrounds it. Up to 0.9.7 it uses PyTorch's
recorded graph. Later versions give it the hand-written backward pass on CPU with
PyTorch 2.12 or later. The node names show which one ran.

On CPU we also scale the cotangents by c, take the gradient with create_graph=True and
return its torch.func.jvp in c, or the name of the error. The gradient is linear in c,
so a right derivative equals the gradient itself.

On CPU a last checkpoint makes its own leaf from the waveform, takes the same gradient
there without create_graph and returns its sum under a set of weights. The derivative of
that sum in the weights is the gradient. We read it with torch.func.jvp over the backward
pass, which wraps the leaf in the recomputation but not in the forward pass.

On CPU we also checkpoint a public score of the waveform, followed by the sines of one or
two ramps. We return the ramps and their gradient, or the name of the error, first with the
same operations in both passes and then with an extra score in the recomputation only.

The CUDA front end takes lanes in pairs. On CUDA we send each case as the first of
two lanes and report only that lane. On CPU we send the case alone.
"""

import hashlib
import json
import sys

import torch
from torch.utils.checkpoint import checkpoint
from torchzimtohrli import _filterbank, _resonator
from torchzimtohrli.functional import zimtohrli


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


ROUTES = {
    "plain": lambda x: _front_end(x),
    "checkpointed": lambda x: checkpoint(_front_end, x, use_reentrant=False),
}


def lane_gradients(case, device):
    """Run one case both ways and keep every lane."""
    waveforms = _lanes(case["waveform"], device)
    cotangents = (_lanes(case["drive"], device), _lanes(case["energy"], device))
    lanes = [{} for _ in waveforms]
    for name, run in ROUTES.items():
        leaf = waveforms.clone().requires_grad_()
        outputs = run(leaf)
        nodes = _nodes(outputs)
        (gradient,) = torch.autograd.grad(outputs, leaf, cotangents)
        for lane, values in zip(lanes, gradient.tolist(), strict=True):
            lane[name] = {"gradient": values, "nodes": nodes}
    return lanes


def _by_jvp(pull_back):
    one = torch.tensor(1.0)
    try:
        return {"gradient": torch.func.jvp(pull_back, (one,), (one,))[1][0].tolist()}
    except RuntimeError as error:
        return {"error": type(error).__name__}


def _gradient_at_own_leaf(case):
    waveform = _lanes(case["waveform"], "cpu").requires_grad_()
    weights = torch.ones_like(waveform, requires_grad=True)
    cotangents = (_lanes(case["drive"], "cpu"), _lanes(case["energy"], "cpu"))

    def region(x, weights):
        leaf = x.detach()
        leaf.requires_grad = True
        return (weights * torch.autograd.grad(_front_end(leaf), leaf, cotangents)[0]).sum()

    total = checkpoint(region, waveform, weights, use_reentrant=False)
    return _by_jvp(lambda c: torch.autograd.grad(total, weights, c)[0])


def _gradient_after_an_extra_score(case, terms, extra):
    waveform = _lanes(case["waveform"], "cpu").requires_grad_()
    # An extra score first saves the 32 taps of each FIR, so the ramps have that shape.
    ramps = [(torch.arange(32.0) + 32 * i).div(64).requires_grad_() for i in range(terms)]
    passes = []

    def region(x, *ramps):
        passes.append(None)
        total = zimtohrli(x, x.detach() / 2).sum()
        if extra and len(passes) > 1:
            zimtohrli(x, x.detach() / 2)
        return total + sum(ramp.sin().sum() for ramp in ramps)

    record = {"ramps": torch.cat(ramps).tolist()}
    try:
        total = checkpoint(region, waveform, *ramps, use_reentrant=False)
        record["gradient"] = torch.cat(torch.autograd.grad(total, ramps)).tolist()
    except RuntimeError as error:
        record["error"] = type(error).__name__
    return record


def _derivative_of_backward(run, case):
    leaf = _lanes(case["waveform"], "cpu").requires_grad_()
    outputs = run(leaf)
    cotangents = (_lanes(case["drive"], "cpu"), _lanes(case["energy"], "cpu"))

    def pull_back(c):
        return torch.autograd.grad(outputs, leaf, [c * t for t in cotangents], create_graph=True)[0]

    return _by_jvp(pull_back)


def _case(case, device):
    observed = lane_gradients(case, device)[0]
    if device == "cpu":
        for name, run in ROUTES.items():
            observed[name]["derivative_of_backward"] = _derivative_of_backward(run, case)
        observed["own_leaf"] = _gradient_at_own_leaf(case)
        observed["extra_score"] = {
            name: [_gradient_after_an_extra_score(case, terms, extra) for terms in (1, 2)]
            for name, extra in (("same_passes", False), ("extra_in_recomputation", True))
        }
    return observed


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
