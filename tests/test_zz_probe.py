"""Temporary probe: the other capture routes."""

import torch

from torchzimtohrli import zimtohrli


def test_probe():
    out = []

    class Wrap(torch.nn.Module):
        def forward(self, x, y):
            return zimtohrli(x, y)

    a = torch.linspace(-0.5, 0.5, 600)
    b = a.flip(0)

    def fx():
        from torch.fx.experimental.proxy_tensor import make_fx

        program = make_fx(lambda x, y: zimtohrli(x, y))(a, b)
        return program(a * 20, b)

    def draft():
        program = torch.export.draft_export(Wrap(), (a, b))
        program = program[0] if isinstance(program, tuple) else program
        return program.module()(a * 20, b)

    for label, fn in (("make_fx", fx), ("draft_export", draft)):
        try:
            out.append(f"{label}: OK {fn()}")
        except BaseException as exc:  # noqa: BLE001
            out.append(f"{label}: {type(exc).__name__}: {str(exc)[:600]}")
    raise AssertionError("PROBE\n" + "\n".join(out))
