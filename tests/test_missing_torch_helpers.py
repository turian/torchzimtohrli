"""Scoring without the private PyTorch helpers that detect torch.func transforms and modes.

A fresh process hides them before it imports the package, because the package
looks them up once. We compare its results with those of this process.
"""

import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import test_fast_backward as transforms
from tools.probe_gradients import waveform_pair
import torchzimtohrli
from torchzimtohrli import _cpu_loops, _filterbank, _nsim, _resonator, zimtohrli, zimtohrli_details, zimtohrli_to_mos
from torchzimtohrli._api import distance, distance_batch

ACTIVE = "_are_functorch_transforms_active"
WRAPPED = "is_functorch_wrapped_tensor"
BATCHED = "is_batchedtensor"
UNWRAP = "get_unwrapped"
HELPERS = (ACTIVE, WRAPPED, BATCHED, UNWRAP)
# These two count the active modes. Without one of them we do not run the C loops.
MODES = ("_len_torch_dispatch_stack", "_len_torch_function_stack")
SAMPLES = _filterbank._BLOCK + 40
OUR_REFUSAL = "torch.func.vmap is not supported"
PYTORCH_REFUSAL = "data-dependent control flow|_local_scalar_dense"


def _details(reference, estimate):
    return zimtohrli_details(reference=reference, degraded=estimate).distance


SCORERS = {
    "zimtohrli": lambda r, e: zimtohrli(e, r),
    "zimtohrli_details": _details,
    "distance": distance,
    "distance_batch": lambda r, e: distance_batch(r[None, None], e[None, None]),
}


def _checkpoint_in_vmap(reference, estimate, v):
    # PR 433 found silent wrong gradients here when the two passes took different paths.
    e, w = estimate.clone().requires_grad_(), torch.tensor(0.2, requires_grad=True)
    out = checkpoint(lambda e, w: distance(reference, e) + w.sin(), e, w,
                     use_reentrant=False)
    seeds = torch.tensor([1.0, -2.0])
    try:
        return torch.func.vmap(lambda c: torch.autograd.grad(out, (e, w), c))(seeds)
    except RuntimeError as error:
        # Torch 2.4 cannot recompute a checkpoint inside vmap, with or without the helpers.
        refused = "transforms don't yet support saved tensor hooks" in str(error)
        if not (refused and torch.__version__.startswith("2.4.")):
            raise
        return ()


def _score_and_gradients(score):
    def call(reference, estimate, v):
        r, e = reference.clone().requires_grad_(), estimate.clone().requires_grad_()
        value = score(r, e)
        return value.detach(), *torch.autograd.grad(value.sum(), (r, e))
    return call


DERIVATIVES = {
    **{name: _score_and_gradients(score) for name, score in SCORERS.items()},
    **{f.__name__: f for f in (
        transforms._forward_mode, transforms._forward_over_reverse, transforms._closed_over,
        transforms._batched_rows, transforms._dual_cotangent, transforms._twice,
        transforms._recomputed, transforms._offloaded, _checkpoint_in_vmap,
    )},
}


def _observe(derivatives):
    a, x = waveform_pair(SAMPLES)
    v = torch.where(torch.arange(SAMPLES) % 3 == 0, 1.0, -1.0)
    results = {name: tuple(call(a, x, v)) for name, call in derivatives.items()}
    results |= {f"{name}, no gradient": (score(a, x),) for name, score in SCORERS.items()}
    results["_hessian_product"] = transforms._hessian_product(a, x, v)
    results["zimtohrli_to_mos"] = (zimtohrli_to_mos(torch.tensor([0.0, 0.1, 2.0])),)
    return results


def _nsim_operands():
    gen = torch.Generator().manual_seed(11)
    a, b = torch.rand(2, 2, 1, 5, 4, generator=gen) + 0.5
    return a, b, torch.arange(5).repeat(2, 1, 2, 1).transpose(2, 3), torch.tensor([[3], [5]])


def _mapped():
    """Yield mapped calls as (name, function, operands, whether it scores a waveform)."""
    a, x = waveform_pair(SAMPLES)
    aa, xx = torch.stack((a, a / 2)), torch.stack((x, -x))
    for name, score in SCORERS.items():
        yield f"{name}: estimate", lambda e, score=score: score(a, e), (xx,), True
        yield f"{name}: reference", lambda r, score=score: score(r, x), (aa,), True
        yield f"{name}: both", score, (aa, xx), True
        yield f"{name}: one row", lambda e, score=score: score(a, e), (xx[:1],), True
        yield f"{name}: grad", torch.func.grad(lambda e, score=score: score(a, e).sum()), (xx,), True
    mos = torch.tensor([[0.1, 0.3], [0.2, 2.0]])
    yield "zimtohrli_to_mos", zimtohrli_to_mos, (mos,), False
    yield "zimtohrli_to_mos: grad", torch.func.grad(lambda d: zimtohrli_to_mos(d).sum()), (mos,), False
    a, b, paths, lengths = _nsim_operands()
    yield "nsim", _nsim.nsim, (a, b, paths, lengths), False
    yield "nsim: features only", lambda a, b: _nsim.nsim(a, b, paths[0], lengths[0]), (a, b), False
    yield "nsim: grad", torch.func.grad(
        lambda a, b, p, n: _nsim.nsim(a, b, p, n).sum()), (a, b, paths, lengths), False
    yield "front end", lambda w: _filterbank.frame_energy(_resonator.drive(w[None])), (xx,), False
    yield "front end: grad", torch.func.grad(
        lambda w: _filterbank.frame_energy(_resonator.drive(w[None])).square().sum()), (xx,), False


def _check_mapped():
    """Map each call. It must refuse, or match the same rows computed one at a time.

    Return each refused call, and whether the refusal has our message or PyTorch's.
    """
    refused = {}
    for name, function, operands, scores in _mapped():
        try:
            actual = torch.func.vmap(function)(*operands)
        except (RuntimeError, ValueError) as error:
            refused[name] = OUR_REFUSAL in str(error)
            assert refused[name] or re.search(PYTORCH_REFUSAL, str(error)), (name, error)
        else:
            assert not scores, f"{name} did not refuse a mapped waveform"
            rows = torch.stack([function(*row) for row in zip(*operands)])
            # vmap may choose another kernel, so compare within float32 rounding.
            assert rows.any() and torch.allclose(actual, rows, rtol=1e-5, atol=1e-7), name
    return refused


def _expected_refusals(missing):
    """Name the calls that _check_mapped must refuse, in the same form."""
    refused = {}
    if BATCHED in missing:
        refused["nsim"] = False
    if {WRAPPED, BATCHED, UNWRAP} & set(missing):
        refused["nsim: grad"] = False  # We cannot see the mapped lengths under torch.func.grad.
    for name, _, _, scores in _mapped():
        # We look inside the wrapper that torch.func.grad adds to find the mapped tensor.
        needed = {WRAPPED, BATCHED, UNWRAP} if name.endswith(": grad") else {WRAPPED, BATCHED}
        recognized = not needed & set(missing)
        # A waveform is always refused. zimtohrli_to_mos supports vmap if we recognize it.
        if scores or (name.startswith("zimtohrli_to_mos") and not recognized):
            refused[name] = recognized
    return refused


def test_mapped_calls_refuse_or_match_with_the_helpers():
    assert _check_mapped() == _expected_refusals(())


@pytest.fixture(scope="module")
def expected(tmp_path_factory):
    path = tmp_path_factory.mktemp("helpers") / "expected.pt"
    torch.save(_observe(DERIVATIVES), path)
    return str(path)


def _start(expected, missing):
    """Start a fresh process that checks the package without the missing helpers."""
    script = f"""
import sys
sys.path[:0] = {[str(Path(__file__).parent), str(Path(__file__).parents[1]), *sys.path]!r}
import torch

def guarded(name, original):
    # PyTorch itself still needs these. The package must not call them. It may look for a count
    # of modes inside a checkpoint, if it handles the error that a missing name raises.
    def call(*args):
        if sys._getframe(1).f_globals["__name__"].startswith("torchzimtohrli"):
            raise (AttributeError if name in {MODES!r} else AssertionError)(name)
        return original(*args)
    return call

homes = {{name: torch._C if name in {(ACTIVE, *MODES)!r} else torch._C._functorch for name in {missing!r}}}
originals = {{name: getattr(home, name) for name, home in homes.items()}}
for name, home in homes.items():
    delattr(home, name)
import torchzimtohrli.functional
for name, home in homes.items():
    setattr(home, name, guarded(name, originals[name]))
import test_missing_torch_helpers as checks
checks._check_without({missing!r}, {expected!r})
"""
    return subprocess.Popen([sys.executable, "-I", "-W", "ignore", "-c", script],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


@pytest.fixture(scope="module")
def processes(request, expected):
    """Start the processes of all selected cases together, so idle cores can run them."""
    started = {}

    def process(missing):
        if missing not in started:
            started[missing] = _start(expected, missing)
        return started[missing]

    # A pytest-xdist worker collects every case but runs only some, so it starts each when asked.
    if "PYTEST_XDIST_WORKER" not in os.environ:
        for item in request.session.items:
            if getattr(item, "originalname", None) == test_scores_and_gradients_match_without_the_helpers.__name__:
                process(item.callspec.params["missing"])
    yield process
    for run in started.values():
        run.kill()  # Does nothing to a process whose test has waited for it.
        run.communicate()


@pytest.mark.parametrize("missing", [*((name,) for name in (*HELPERS, *MODES)), HELPERS], ids="+".join)
def test_scores_and_gradients_match_without_the_helpers(processes, missing):
    run = processes(missing)
    stdout, stderr = run.communicate()
    assert run.returncode == 0, stderr
    assert "checked" in stdout


def _check_without(missing, expected):
    x = torch.ones(3, requires_grad=True)
    # Only these two helpers choose the gradient path. Without either we record it.
    recorded = bool({ACTIVE, WRAPPED} & set(missing))
    assert _resonator._plain_reverse(x) == (not recorded)
    if {ACTIVE, *MODES} & set(missing):
        assert _cpu_loops.loops_for(x.detach()) is None
    expected = torch.load(expected)
    observed = _observe(DERIVATIVES)
    for name, actual in observed.items():
        for got, right in zip(actual, expected[name], strict=True):
            assert right.any() and right.isfinite().all(), name
            if name == "_hessian_product":
                # The two paths sum in a different order, as test_fast_backward.py explains.
                assert (got - right).norm() < 1e-5 * right.norm(), name
            else:
                assert torch.equal(got, right), name
    if importlib.util.find_spec("torchmetrics") is not None:
        metric = torchzimtohrli.Zimtohrli()
        metric.load_state_dict({"sum_distance": torch.tensor(0.5, dtype=torch.float64), "total": torch.tensor(1)})
        assert metric.compute() == 0.5
    assert _check_mapped() == _expected_refusals(missing)
    print("checked", len(observed))


@pytest.mark.parametrize("transform", [torch.func.grad, torch.func.jacfwd])
def test_metric_refuses_a_transform_it_cannot_suspend(monkeypatch, transform):
    pytest.importorskip("torchmetrics")
    from torch._functorch import pyfunctorch

    monkeypatch.delattr(pyfunctorch, "temporarily_clear_interpreter_stack")

    def build(x):
        torchzimtohrli.Zimtohrli()
        return x.sum()

    with pytest.raises(RuntimeError, match="outside torch.func transforms"):
        transform(build)(torch.ones(3))
    assert torchzimtohrli.Zimtohrli().total == 0  # Outside a transform we do not need the helper.
