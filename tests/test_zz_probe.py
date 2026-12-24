"""Temporary probe: what do tracers do with the input check?"""

import torch

from torchzimtohrli import zimtohrli, zimtohrli_details


def test_probe():
    out = [torch.__version__]

    def attempt(label, fn):
        try:
            out.append(f"{label}: OK {fn()}")
        except BaseException as exc:  # noqa: BLE001
            out.append(f"{label}: {type(exc).__name__}: {str(exc)[:300]}")

    gen = torch.Generator().manual_seed(0)
    n = 1128
    a = torch.rand(n, generator=gen) - 0.5
    b = torch.rand(n, generator=gen) - 0.5
    c = torch.rand(n, generator=gen) - 0.5
    long_a = torch.rand(4 * n, generator=gen) - 0.5
    long_b = torch.rand(4 * n, generator=gen) - 0.5
    bad = {
        "nan": c.clone().index_fill_(0, torch.tensor([3]), float("nan")),
        "inf": c.clone().index_fill_(0, torch.tensor([3]), float("inf")),
        "range": c * 20,
    }
    calls = {
        "other": (c, b),
        "longer": (long_a, long_b),
        "shorter": (a[:600], b[:600]),
        "batch": (torch.stack((c, a)), torch.stack((b, b))),
        **{k: (v, b) for k, v in bad.items()},
    }

    def replay(label, traced):
        for name, args in calls.items():
            attempt(f"  {label} {name} eager", lambda: zimtohrli(*args))
            attempt(f"  {label} {name} program", lambda: traced(*args))

    def jit(check):
        traced = torch.jit.trace(zimtohrli, (a, b), check_trace=check)
        replay(f"jit check={check}", traced)
        return "traced"

    attempt("jit", lambda: jit(False))
    attempt("jit checked", lambda: jit(True))
    attempt(
        "jit details",
        lambda: torch.jit.trace(
            lambda x, y: zimtohrli_details(reference=y, degraded=x).distance, (a, b), check_trace=False
        )(bad["range"], b),
    )
    attempt("jit script", lambda: torch.jit.script(zimtohrli))

    class Wrap(torch.nn.Module):
        def forward(self, x, y):
            return zimtohrli(x, y)

    for strict in (False, True):
        attempt(f"export strict={strict}", lambda: torch.export.export(Wrap(), (a, b), strict=strict))

    def fx():
        from torch.fx.experimental.proxy_tensor import make_fx

        replay("make_fx", make_fx(zimtohrli)(a, b))
        return "traced"

    attempt("make_fx", fx)
    for name, value in bad.items():
        attempt(f"func.grad {name}", lambda: torch.func.grad(zimtohrli)(value, b).sum())
        attempt(f"func.jvp {name}", lambda: torch.func.jvp(lambda x: zimtohrli(x, b), (value,), (a,)))
    raise AssertionError("PROBE\n" + "\n".join(out))
