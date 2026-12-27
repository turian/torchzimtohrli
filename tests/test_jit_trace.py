"""torch.jit.trace would record a scorer that accepts NaN and out-of-range audio."""

import sys

import pytest
import torch

from torchzimtohrli import _api, zimtohrli, zimtohrli_details


def _trace(*args, **options):
    # PyTorch 2.16 removed the public name. The tracer itself is still there.
    trace = getattr(torch.jit, "trace", None) or torch.jit._trace.trace
    return trace(*args, **options)


@pytest.mark.skipif(sys.version_info >= (3, 14), reason="torch.jit needs Python below 3.14")
@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning")
@pytest.mark.parametrize(
    "entry_point",
    [
        zimtohrli,
        lambda x, y: zimtohrli_details(reference=y, degraded=x).distance,
        _api.distance,
    ],
    ids=["zimtohrli", "details", "distance"],
)
def test_jit_trace_is_refused(entry_point) -> None:
    # A trace runs the range and finiteness checks once, on the example inputs.
    # The recorded program then scored NaN, Inf and 20x full scale silently.
    audio = torch.linspace(-0.5, 0.5, 600)
    with pytest.raises(RuntimeError, match="torch.jit.trace"):
        _trace(entry_point, (audio, audio.flip(0)), check_trace=False)
