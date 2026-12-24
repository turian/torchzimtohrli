"""Pin the nested-checkpoint limit that docs/api.md describes."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from torchzimtohrli import zimtohrli

# PyTorch 2.12 fixed this. TorchVersion orders pre-releases before the release.
FIXED = torch.__version__ >= "2.12"


@pytest.mark.parametrize("check", ["none", "default"])
def test_nested_checkpoints_under_jvp(check):
    gen = torch.Generator().manual_seed(3)
    reference = torch.rand((1, 64), generator=gen) * 1.6 - 0.8
    estimate = (reference * 0.5).requires_grad_()
    weight = torch.tensor(0.2, requires_grad=True)

    def keep(region):
        return lambda e, w: checkpoint(
            region, e, w, use_reentrant=False, determinism_check=check)

    score = lambda e: zimtohrli(e, reference).sum()
    first = keep(lambda e, w: score(e) + w)
    second = keep(lambda e, w: score(e) + w.sin())
    out = keep(lambda e, w: first(e, w) + second(e, w))(estimate, weight)
    row = lambda c: torch.autograd.grad(out, weight, c)[0]
    one = torch.tensor(1.0)
    expected = 1 + weight.detach().cos()

    if not FIXED and check == "default":
        with pytest.raises(RuntimeError):
            torch.func.jvp(row, (one,), (one,))
        return
    actual = torch.func.jvp(row, (one,), (one,))[1]
    if FIXED:
        assert torch.allclose(actual, expected)
    else:
        # PyTorch's error. If this starts to pass, revisit the note in docs/api.md.
        assert (actual - expected).abs() > 1
