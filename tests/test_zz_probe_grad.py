"""Temporary probe of derivative compositions; not for merge."""

import torch
from torch.autograd import forward_ad

from torchzimtohrli import zimtohrli, zimtohrli_details
from torchzimtohrli._api import distance, distance_batch


def _pair(shape, seed=3):
    gen = torch.Generator().manual_seed(seed)
    reference = torch.rand(shape, generator=gen) * 1.6 - 0.8
    estimate = reference * 0.5 + 0.3 * (torch.rand(shape, generator=gen) - 0.5)
    v = torch.rand(shape, generator=gen) - 0.5
    return reference, estimate, v


def _report(name, fn, expected, out):
    try:
        got = fn()
    except Exception as exc:
        out.append(f"{name}: RAISED {type(exc).__name__}: {str(exc)[:200]}")
        return
    if got is None:
        out.append(f"{name}: None")
        return
    scale = expected.abs().amax().clamp_min(1e-30)
    err = ((got - expected).abs().amax() / scale).item()
    out.append(f"{name}: rel {err:.3e} |got| {got.abs().amax().item():.3e} |exp| {scale.item():.3e}")


def test_probe():
    out = []
    jvp, grad, jacrev, jacfwd = torch.func.jvp, torch.func.grad, torch.func.jacrev, torch.func.jacfwd
    for shape in [(600,), (2, 600), (1, 1, 1201)]:
        r, e, v = _pair(shape)
        batched = len(shape) == 3
        score = distance_batch if batched else distance
        f = lambda x: score(r, x).sum()

        def hvp_rr():
            x = e.clone().requires_grad_()
            (g,) = torch.autograd.grad(f(x), x, create_graph=True)
            return torch.autograd.grad(g, x, v)[0]

        h = hvp_rr()
        g0 = grad(f)(e)

        x = e.clone().requires_grad_()
        (plain,) = torch.autograd.grad(f(x), x)
        _report(f"{shape} first func.grad vs adjoint", lambda: g0, plain, out)

        def fd(step):
            return (grad(f)(e + step * v) - grad(f)(e - step * v)) / (2 * step)

        for step in (1e-3, 1e-4):
            _report(f"{shape} hvp fd {step}", lambda: fd(step), h, out)

        # Reverse over forward.
        _report(f"{shape} grad(jvp)", lambda: grad(lambda x: jvp(f, (x,), (v,))[1])(e), h, out)
        _report(f"{shape} vjp(jvp)", lambda: torch.func.vjp(
            lambda x: jvp(f, (x,), (v,))[1], e)[1](torch.tensor(1.0))[0], h, out)

        def dual_then_backward():
            x = e.clone().requires_grad_()
            with forward_ad.dual_level():
                t = forward_ad.unpack_dual(f(forward_ad.make_dual(x, v))).tangent
                return torch.autograd.grad(t, x)[0]

        _report(f"{shape} dual then backward", dual_then_backward, h, out)

        def backward_dual_of_primal():
            x = e.clone().requires_grad_()
            with forward_ad.dual_level():
                y = f(forward_ad.make_dual(x, v))
                (g,) = torch.autograd.grad(y, x)
                return forward_ad.unpack_dual(g).tangent

        _report(f"{shape} backward under dual", backward_dual_of_primal, h, out)

        def double_under_dual():
            x = e.clone().requires_grad_()
            with forward_ad.dual_level():
                y = f(forward_ad.make_dual(x, v))
                (g,) = torch.autograd.grad(y, x, create_graph=True)
                return forward_ad.unpack_dual(g).tangent

        _report(f"{shape} create_graph under dual", double_under_dual, h, out)
        _report(f"{shape} autograd.functional.hvp",
                lambda: torch.autograd.functional.hvp(f, e, v)[1], h, out)
        _report(f"{shape} autograd.functional.vhp",
                lambda: torch.autograd.functional.vhp(f, e, v)[1], h, out)

        def batched_create_graph():
            x = e.clone().requires_grad_()
            (g,) = torch.autograd.grad(f(x), x, create_graph=True)
            seeds = torch.stack((v, -2 * v))
            rows = torch.autograd.grad(g, x, seeds, is_grads_batched=True)[0]
            return rows[0]

        _report(f"{shape} batched second", batched_create_graph, h, out)

        def batched_first_create_graph():
            x = e.clone().requires_grad_()
            y = f(x)
            seeds = torch.tensor([1.0, -2.0])
            rows = torch.autograd.grad(y, x, seeds, is_grads_batched=True, create_graph=True)[0]
            a = torch.autograd.grad(rows[0], x, v, retain_graph=True)[0]
            b = torch.autograd.grad(rows[1], x, v)[0]
            torch.testing.assert_close(b, -2 * a, rtol=1e-4, atol=1e-6)
            return a

        _report(f"{shape} batched first create_graph", batched_first_create_graph, h, out)

        def backward_in_vmap_create_graph():
            x = e.clone().requires_grad_()
            y = f(x)
            rows = torch.func.vmap(
                lambda c: torch.autograd.grad(y, x, c, create_graph=True)[0]
            )(torch.tensor([1.0, -2.0]))
            return torch.autograd.grad(rows[0], x, v)[0]

        _report(f"{shape} vmap backward create_graph", backward_in_vmap_create_graph, h, out)

        def jvp_over_late_backward():
            x = e.clone().requires_grad_()
            (g,) = torch.autograd.grad(f(x), x, create_graph=True)
            with forward_ad.dual_level():
                c = forward_ad.make_dual(torch.tensor(1.0), torch.tensor(1.0))
                (k,) = torch.autograd.grad(g, x, v * c)
                return forward_ad.unpack_dual(k).tangent

        _report(f"{shape} dual cotangent on second", jvp_over_late_backward, h, out)

        # Settings that must not change the first derivative.
        def under(context):
            def run():
                with context():
                    x = e.clone().requires_grad_()
                    return torch.autograd.grad(f(x), x)[0]
            return run

        _report(f"{shape} autocast bf16", under(lambda: torch.autocast("cpu", dtype=torch.bfloat16)), plain, out)
        _report(f"{shape} anomaly", under(torch.autograd.detect_anomaly), plain, out)
        torch.set_default_dtype(torch.float64)
        _report(f"{shape} default f64", under(torch.enable_grad), plain, out)
        _report(f"{shape} default f64 hvp", hvp_rr, h, out)
        torch.set_default_dtype(torch.float32)

        def func_hvp(outer):
            return lambda: outer(f)(e)

        if len(shape) == 1:
            full = torch.func.hessian(f)(e)
            _report(f"{shape} func.hessian", lambda: full @ v, h, out)
            _report(f"{shape} jacrev(jacfwd)", lambda: jacrev(jacfwd(f))(e), full, out)
            _report(f"{shape} jacrev(jacrev)", lambda: jacrev(jacrev(f))(e), full, out)
            _report(f"{shape} functional.hessian", lambda: torch.autograd.functional.hessian(f, e), full, out)
            _report(f"{shape} functional.hessian vectorize", lambda: torch.autograd.functional.hessian(f, e, vectorize=True), full, out)
            _report(f"{shape} functional.hessian fwd", lambda: torch.autograd.functional.hessian(
                f, e, vectorize=True, outer_jacobian_strategy="forward-mode"), full, out)
            _report(f"{shape} functional.jacobian fwd", lambda: torch.autograd.functional.jacobian(
                f, e, vectorize=True, strategy="forward-mode"), plain, out)

            def linearized():
                _, lin = torch.func.linearize(grad(f), e)
                return lin(v)

            _report(f"{shape} linearize(grad)", linearized, h, out)

    r, e, v = _pair((2, 2, 700))
    for reduction in ("mean", "rms"):
        f = lambda x: zimtohrli(x, r, channel_dim=-2, channel_reduction=reduction).sum()
        x = e.clone().requires_grad_()
        (g,) = torch.autograd.grad(f(x), x, create_graph=True)
        h = torch.autograd.grad(g, x, v)[0]
        _report(f"{reduction} grad(jvp)", lambda: grad(lambda z: jvp(f, (z,), (v,))[1])(e), h, out)
        mos = lambda z: zimtohrli_details(reference=r, degraded=z, channel_dim=-2, channel_reduction=reduction).mos.sum()
        x = e.clone().requires_grad_()
        (g,) = torch.autograd.grad(mos(x), x, create_graph=True)
        hm = torch.autograd.grad(g, x, v)[0]
        _report(f"{reduction} mos jvp", lambda: jvp(mos, (e,), (v,))[1], (g * v).sum().detach(), out)
        _report(f"{reduction} mos grad(jvp)", lambda: grad(lambda z: jvp(mos, (z,), (v,))[1])(e), hm, out)
        for step in (1e-3,):
            _report(f"{reduction} mos hvp fd", lambda: (grad(mos)(e + step * v) - grad(mos)(e - step * v)) / (2 * step), hm, out)

    raise AssertionError("PROBE\n" + "\n".join(out))
