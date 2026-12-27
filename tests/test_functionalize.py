"""Score inside torch.func.functionalize, and never hand a kernel a tensor without memory.

A kernel that reads a null pointer ends all CUDA work in its process, so each CUDA case
runs in a fresh one.
"""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch.func import functionalize, grad, jvp, vjp, vmap

from torchzimtohrli import _cuda_fused, zimtohrli, zimtohrli_details
from torchzimtohrli._api import distance, distance_batch
from torchzimtohrli._inputs import _is_functorch_wrapped

ROOT = Path(__file__).resolve().parents[1]
REFUSAL = "torchzimtohrli cannot use a tensor that torch.func.functionalize"
NO_MEMORY = "cannot read a tensor without memory of its own"


def _pair(device, samples):
    generator = torch.Generator().manual_seed(samples)
    target = torch.rand(samples, generator=generator) - 0.5
    preds = target + 0.1 * (torch.rand(samples, generator=generator) - 0.5)
    return preds.to(device), target.to(device), torch.ones((), device=device)


def _gradient(preds, target):
    leaf = preds.clone().requires_grad_()
    return torch.autograd.grad(zimtohrli(leaf, target), leaf)[0]


def _through(f, one, transform):
    """Differentiate or map y times a score, which gives the score."""
    if transform is grad:
        return grad(f)(one)
    if transform is vjp:
        return vjp(f, one)[1](one)[0]
    if transform is jvp:
        return jvp(f, (one,), (one,))[1]
    return vmap(f)(one[None])[0]


SCORERS = {
    "zimtohrli": zimtohrli,
    "details": lambda p, t: zimtohrli_details(reference=t, degraded=p, return_alignment=True)[0].distance,
    "distance": lambda p, t: distance(t, p),
    "distance_batch": lambda p, t: distance_batch(t[None, None], p[None, None])[0],
}


def check_scores(device, samples):
    preds, target, one = _pair(device, samples)
    for score in SCORERS.values():
        # The first call of a process builds its tables and kernels inside.
        actual = functionalize(lambda y: y * score(preds, target))(one)
        assert torch.equal(actual, zimtohrli(preds, target)) and actual > 0
    expected = zimtohrli(preds, target)
    for remove in ("mutations", "mutations_and_views"):
        assert torch.equal(functionalize(lambda y: y * zimtohrli(preds, target), remove=remove)(one), expected)


def check_nested(device, samples):
    preds, target, one = _pair(device, samples)
    expected = zimtohrli(preds, target)

    def scaled(y):
        return y * zimtohrli(preds, target)

    for transform in (grad, vjp, jvp, vmap):
        assert torch.equal(functionalize(lambda y: _through(scaled, y, transform))(one), expected)
        assert torch.equal(_through(functionalize(scaled), one, transform), expected)


def check_backward(device, samples):
    preds, target, one = _pair(device, samples)
    expected = _gradient(preds, target)
    assert expected.any()
    for transform in (functionalize, lambda f: grad(functionalize(f)), lambda f: functionalize(grad(f))):
        leaf = preds.clone().requires_grad_()
        loss = transform(lambda y: y * zimtohrli(leaf, target))(one)
        assert torch.equal(torch.autograd.grad(loss, leaf)[0], expected)
    # PyTorch wraps the cotangent here. The CPU adjoint uses its operations, and a kernel cannot.
    for length, backend in ((samples, "auto"), (samples, "torch"), (255, "auto")):
        leaf, reference = preds[:length].clone().requires_grad_(), target[:length]
        score = zimtohrli(leaf, reference, backend=backend)

        def backward(y):
            return torch.autograd.grad(score, leaf, y, retain_graph=True)[0]

        if (device, length, backend) == ("cuda", samples, "auto"):
            for call in (lambda: functionalize(backward)(one), lambda: functionalize(vmap(backward))(one[None])):
                with pytest.raises(RuntimeError, match=REFUSAL):
                    call()
        else:
            assert torch.equal(functionalize(backward)(one), backward(one))


def check_metric(device, samples):
    from torchzimtohrli import Zimtohrli

    preds, target, one = _pair(device, samples)
    expected, metric, seen = zimtohrli(preds, target), Zimtohrli().to(device), []
    calls = (
        lambda: metric.update(preds, target), lambda: seen.append(metric(preds, target)),
        lambda: seen.append(metric.compute()),
    )
    for call in calls:
        functionalize(lambda y: (call(), y * 2)[1])(one)
    # Here PyTorch wraps every tensor that TorchMetrics makes while the transforms are active.
    grad(functionalize(lambda y: (seen.append(metric(preds, target)), y * 2)[1]))(one)
    values = {"sum": metric.sum_distance, "total": metric.total, "forward": seen[0], "compute": seen[1],
              "forward in grad": seen[2]}
    assert [name for name, value in values.items() if _is_functorch_wrapped(value)] == []
    assert metric.total.item() == 3
    assert all(torch.equal(value, expected) for value in (metric.compute(), *seen))

    # A refused batch leaves the totals alone.
    for call in (metric.update, metric.forward):
        with pytest.raises(RuntimeError, match=REFUSAL):
            functionalize(lambda p: call(p, target))(preds)
        assert metric.total.item() == 3 and torch.equal(metric.compute(), expected)

    # A rank counts a refused batch, so that the next synchronization finds the ranks out of step.
    metric = Zimtohrli(dist_sync_on_step=True, distributed_available_fn=lambda: True).to(device)
    with pytest.raises(RuntimeError, match=REFUSAL):
        functionalize(lambda p: metric(p, target))(preds)
    assert metric._forward_calls == 1
    with pytest.raises(ValueError, match="vmap is not supported"):
        functionalize(vmap(lambda p: metric(p, target)))(preds[None])
    assert metric._forward_calls == 2


def check_wrapped_waveforms(device, samples):
    preds, target, one = _pair(device, samples)
    for call in (
        lambda: functionalize(zimtohrli)(preds, target),
        lambda: functionalize(lambda p: zimtohrli(p, target))(preds),
        lambda: grad(functionalize(lambda p: zimtohrli(p, target)))(preds),
        lambda: functionalize(grad(lambda p: zimtohrli(p, target)))(preds),
        lambda: grad(lambda p: functionalize(lambda y: y * zimtohrli(p, target))(one))(preds),
    ):
        with pytest.raises(RuntimeError, match=REFUSAL):
            call()


def check_mapped_waveforms(device, samples):
    preds, target, one = _pair(device, samples)
    # The channel axis moves before we validate the waveforms.
    preds, target = preds.expand(2, 2, samples), target.expand(2, samples)
    calls = [lambda p: zimtohrli(p, target, channel_dim=-2), lambda p: zimtohrli(p[0], target[0]),
             lambda p: zimtohrli_details(reference=target, degraded=p, channel_dim=-2).distance]
    if importlib.util.find_spec("torchmetrics"):
        from torchzimtohrli import Zimtohrli

        metric = Zimtohrli(channel_dim=-2).to(device)
        calls += [lambda p: metric(p, target), lambda p: (metric.update(p, target), p.sum())[1]]
    for call in calls:
        for run in (
            lambda: functionalize(vmap(call))(preds), lambda: vmap(functionalize(call))(preds),
            lambda: functionalize(lambda y: y * vmap(call)(preds))(one),
        ):
            with pytest.raises(ValueError, match="vmap is not supported"):
                run()
    # An argument of the functionalized function is wrapped, but the mapped waveform decides.
    with pytest.raises(ValueError, match="vmap is not supported"):
        functionalize(lambda p: vmap(lambda t: zimtohrli(p, t))(target))(preds[0, 0])


def check_explicit_kernels(device, samples):
    preds, target, one = _pair(device, samples)
    actual = functionalize(lambda y: y * zimtohrli(preds, target, backend="cuda_fused"))(one)
    assert torch.equal(actual, zimtohrli(preds, target))


def check_wrapper_subclass(device, samples):
    from torch.testing._internal.two_tensor import TwoTensor

    preds, target, _ = _pair(device, samples)
    score = zimtohrli(TwoTensor(preds, preds.clone()), target)
    assert torch.equal(getattr(score, "a", score), zimtohrli(preds, target))
    if device == "cuda":
        with pytest.raises(RuntimeError, match=NO_MEMORY):
            zimtohrli(TwoTensor(preds, preds.clone()), target, backend="cuda_fused")


CHECKS = {name.removeprefix("check_"): value for name, value in list(globals().items())
          if name.startswith("check_")}
# On CUDA these expect our kernels, which a default install has from PyTorch 2.10.
NEEDS_KERNELS = {"backward", "explicit_kernels", "wrapper_subclass"}


@pytest.mark.parametrize("case", sorted(CHECKS.keys() - {"explicit_kernels"}))
def test_on_cpu(case):
    if case == "metric":
        pytest.importorskip("torchmetrics")
    CHECKS[case]("cpu", 600)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("case", sorted(CHECKS))
def test_on_cuda(case):
    if case == "metric":
        pytest.importorskip("torchmetrics")
    if case in NEEDS_KERNELS and (reason := _cuda_fused._unavailable_reason(torch.device("cuda"))):
        pytest.skip(reason)
    path = os.pathsep.join((str(ROOT / "src"), os.environ.get("PYTHONPATH", "")))
    run = subprocess.run([sys.executable, __file__, case], env={**os.environ, "PYTHONPATH": path},
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-3000:]


@pytest.mark.skipif(sys.version_info >= (3, 15), reason="torch.compile does not support Python 3.15")
@pytest.mark.parametrize("how", ["compile", "export"])
def test_a_full_graph_still_reads_the_mean(how):
    """An instance's compute stays out of compiled code. The class's own function can be traced."""
    pytest.importorskip("torchmetrics")
    from torchzimtohrli import Zimtohrli

    class Mean(torch.nn.Module):
        def forward(self, offset):
            return offset + Zimtohrli.compute(metric)

    preds, target, _ = _pair("cpu", 600)
    metric, offset = Zimtohrli(), torch.ones(())
    metric.update(preds, target)
    torch.compiler.reset()
    if how == "compile":
        run = torch.compile(Mean(), backend="eager", fullgraph=True)
    else:
        run = torch.export.export(Mean(), (offset,), strict=True).module()
    assert torch.equal(run(offset), offset + zimtohrli(preds, target))


def test_eager_code_during_export_refuses_wrapped_waveforms(monkeypatch):
    # Non-strict export runs us eagerly while this returns true.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    preds, target, _ = _pair("cpu", 600)
    with pytest.raises(RuntimeError, match=REFUSAL):
        functionalize(zimtohrli)(preds, target)


def test_a_kernel_never_starts_with_a_tensor_without_memory():
    from torch.testing._internal.two_tensor import TwoTensor

    plain = torch.ones(8)
    freed = torch.ones(8)
    tail = freed[4:]  # Its address is the storage's null pointer plus an offset.
    freed.untyped_storage().resize_(0)
    launches = []
    launch = _cuda_fused._checked_launch(lambda **options: launches.append(options))
    for bad in (freed, tail, torch._to_functional_tensor(plain), TwoTensor(plain, plain.clone()),
                torch.ones(8, device="meta")):
        with pytest.raises(RuntimeError, match=NO_MEMORY):
            launch(grid=(1, 1, 1), block=(1, 1, 1), args=[plain, bad, 8])
    for transform in (grad, vmap):
        with pytest.raises(RuntimeError, match=NO_MEMORY):
            transform(lambda x: launch(args=[x]))(plain)
    assert launches == []
    options = {"grid": (1, 1, 1), "block": (2, 1, 1), "args": [plain, plain[4:], 8]}
    launch(**options)
    assert launches == [options]


if __name__ == "__main__":
    # The shortest clip whose score without gradients uses the kernels.
    CHECKS[sys.argv[1]]("cuda", 4096)
    assert torch.ones(2, device="cuda").sum().item() == 2
