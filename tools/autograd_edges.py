"""Observe autograd operations on CPU from verifier-supplied inputs only.

Run under tools/verification/verify_wheel.py for an installed-wheel receipt.
The scalar DTW references and reconstructed NSIM terms below are explicitly
separate from observations of the installed kernels and public MOS function.
"""

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import struct
import sys
from pathlib import Path

import torch
from torch.autograd.functional import hvp, vhp

from torchzimtohrli import _alignment, _nsim, _perceptual, zimtohrli_to_mos


def number(value):
    x = value.detach().item()
    kind = "finite"
    if math.isnan(x):
        kind = "nan"
    elif math.isinf(x):
        kind = "+inf" if x > 0 else "-inf"
    return dict(value=x if math.isfinite(x) else None, bits=struct.pack(">d", x).hex(), kind=kind)


def vector(values):
    return [number(x) for x in values]


def tensor(data):
    return torch.tensor(data, dtype=torch.float64)


def reverse(f, x, v):
    point = x.detach().requires_grad_()
    y = f(point)
    (first,) = torch.autograd.grad(y, point, create_graph=True)
    (second,) = torch.autograd.grad(first, point, grad_outputs=v)
    return y, first, second


def second_order(f, x, v, encode):
    y, g, h = reverse(f, x, v)
    return dict(
        forward=number(y),
        grad1=encode(g),
        rev_over_rev=encode(h),
        functional_hvp=encode(hvp(f, x, v)[1]),
        jvp_of_grad=encode(torch.func.jvp(torch.func.grad(f), (x,), (v,))[1]),
    )


def dtw(c):
    x = tensor(c["diff"]).requires_grad_()
    if c["mode"] == "detached_route":
        # Read an interior local cost. An integer route alone has no gradient
        # even when its cost graph is live. Record graph attachment directly.
        def f(z):
            reference = torch.stack((torch.zeros_like(z), z)).float().unsqueeze(0)
            trace = _alignment.alignment_trace(reference, torch.zeros_like(reference))
            return trace.deltas[0, 1, 1]

        y = f(x)
        # The zero-valued carrier lets autograd differentiate a disconnected cost.
        # Keep requires_grad on the original cost as a separate observation.
        (g,) = torch.autograd.grad(y + 0 * x.square().sum(), x)
        source = dict(cost_requires_grad=y.requires_grad, detached_grad_norm=number(g.norm()))
    elif c["mode"] in ("raw", "eps_smoothed"):
        # Analytical references, not an autograd path through alignment.
        eps = c["eps"] if c["mode"] == "eps_smoothed" else 0.0

        def f(z):
            return (z.square().sum() + eps**2).pow(_alignment._POWER)

        y = f(x)
        (g,) = torch.autograd.grad(y, x)
        source = {}
    else:
        raise ValueError("unknown DTW mode")
    return dict(
        mode=c["mode"], forward=number(y), grad1=vector(g),
        hvp_radial=vector(hvp(f, x, tensor(c["v_radial"]))[1]),
        hvp_tangent=vector(hvp(f, x, tensor(c["v_tangent"]))[1]),
        **source,
    )


def sqrt_term(c):
    # Reconstruct inline NSIM terms with the installed masked square root.
    if c["mode"] == "intensity":
        point = tensor([c["a"], c["b"]])

        def f(z):
            a, b = z.unbind()
            c1 = 26.426389124321354
            numerator = 2 * _nsim._sqrt(a * b) + c1
            return (numerator / (a.abs() + b.abs() + c1)).pow(1.0500187278772866)
    elif c["mode"] == "structure_base":
        point = tensor([c["var_a"], c["var_b"], c["cov"]])

        def f(z):
            a, b, cov = z.unbind()
            c3 = 1.9522719384622791
            return (cov + c3) / (_nsim._sqrt(a) * _nsim._sqrt(b) + c3)
    else:
        raise ValueError("unknown NSIM term")
    return dict(mode=c["mode"], **second_order(f, point, tensor(c["tangent"]), vector))


def masked_root(c):
    x = tensor(c["x"]).requires_grad_()
    y = _nsim._sqrt(x)
    return dict(forward=number(y), grad1=number(torch.autograd.grad(y, x)[0]))


def structure(c):
    def f(z):
        return z.clamp_min(_nsim.STRUCTURE_FLOOR).pow(0.25808223975919764)

    y, g, h = reverse(f, tensor(c["s"]), tensor(1.0))
    return dict(region=c["region"], forward=number(y), grad1=number(g), grad2=number(h))


def final_clamp(c):
    # Isolate the final NSIM primitive. Some adjacent values are unreachable
    # through valid spectrograms. Decode exact binary32 words from the recipe.
    def f(z):
        return z.clamp(0, 1)

    x = torch.tensor(struct.unpack(">f", bytes.fromhex(c["word"]))[0], dtype=torch.float32)
    y, j = torch.func.jvp(f, (x,), (torch.ones_like(x),))
    return dict(
        forward=number(y), grad1=number(torch.func.jacrev(f)(x)),
        jvp=number(j), jacfwd=number(torch.func.jacfwd(f)(x)),
    )


def trailing(c):
    def f(z):
        return _nsim._trailing_sum(z, c["width"], 0)

    def quadratic(z):
        return f(z).square().sum()

    def of_squares(z):
        # The squares give the window sum a tangent that depends on z.
        return f(z.square()).dot(upstream)

    x, v, upstream = tensor(c["x"]), tensor(c["v"]), tensor(c["g_out"])
    y, pullback = torch.func.vjp(f, x)
    poisoned = upstream.clone()
    poisoned[c["poison_index"]] = math.nan
    return dict(
        forward=vector(y),
        vjp=vector(pullback(upstream)[0]),
        jvp=vector(torch.func.jvp(f, (x,), (v,))[1]),
        isolated_vjp_prefix=vector(pullback(poisoned)[0][:c["prefix_len"]]),
        linear_hvp=vector(hvp(lambda z: f(z).dot(upstream), x, v)[1]),
        quad_rev_over_rev=vector(reverse(quadratic, x, v)[2]),
        quad_hvp=vector(hvp(quadratic, x, v)[1]),
        quad_vhp=vector(vhp(quadratic, x, v)[1]),
        quad_jvp_of_grad=vector(torch.func.jvp(torch.func.grad(quadratic), (x,), (v,))[1]),
        squares_jvp_of_grad=number(torch.func.jvp(torch.func.grad(of_squares), (x,), (v,))[1].dot(v)),
        squares_jvp_of_jvp=number(torch.func.jvp(
            lambda z: torch.func.jvp(of_squares, (z,), (v,))[1], (x,), (v,))[1]),
    )


def peaks(c):
    def factors(z):
        return _perceptual._factors(z.unsqueeze(0))[0]

    x = tensor([c["a"], c["b"]]).requires_grad_()
    fa, fb = factors(x).unbind()
    (grad,) = torch.autograd.grad(fa, x, create_graph=True)
    (second,) = torch.autograd.grad(grad, x, grad_outputs=tensor(c["tangent"]))
    out = dict(mode=c["mode"], factor_a=number(fa), factor_b=number(fb),
               grad_a=vector(grad), hvp_a=vector(second))
    if c["mode"] == "tie":
        # Differentiate the scaled sum of non-winning samples holding that
        # sum fixed, with respect to the first maximum at equal peak levels.
        loss = factors(x)[0].double() * c["rest_sum"]
        out["tie_grad_peak"] = number(torch.autograd.grad(loss, x)[0][0])
    return out


def mos(c):
    point = tensor(c["d"])
    try:
        zimtohrli_to_mos(point)
    except ValueError as exc:
        return dict(rejected=True, error_type=type(exc).__name__)
    return dict(rejected=False, **second_order(zimtohrli_to_mos, point, tensor(1.0), number))


OPERATIONS = {
    "dtw_local_cost": dtw,
    "nsim_sqrt_edge": sqrt_term,
    "nsim_masked_root": masked_root,
    "nsim_clamp_kink": structure,
    "nsim_final_clamp": final_clamp,
    "trailing_sum_second_order": trailing,
    "rescale_energy_peaks": peaks,
    "zimtohrli_to_mos_edge": mos,
}


def main():
    torch.set_num_threads(1)
    raw = sys.stdin.buffer.read()
    recipe = json.loads(raw)
    if recipe["schema"] != "autograd-edges-recipe-v1":
        raise ValueError("unsupported autograd recipe")
    rows = [dict(id=c["id"], kind=c["kind"], **OPERATIONS[c["kind"]](c))
            for c in recipe["cases"]]
    print(json.dumps(dict(
        schema="autograd-edges-observation-v1",
        recipe_sha256=hashlib.sha256(raw).hexdigest(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        torchzimtohrli_version=importlib.metadata.version("torchzimtohrli"),
        wheel_sha256=os.environ.get("ZIMT_WHEEL_SHA256"),
        observer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        results=rows,
    ), allow_nan=False))


if __name__ == "__main__":
    main()
