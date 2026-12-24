"""Lazy Zimtohrli import and optional TorchMetrics error checks."""

import importlib
import importlib.util
import subprocess
import sys

import pytest
import torch

import torchzimtohrli
from torchzimtohrli import (
    ZimtohrliDetails,
    zimtohrli,
    zimtohrli_details,
    zimtohrli_to_mos,
)

_LAZY_SUBPROCESS = r"""
import sys
import torchzimtohrli
from torchzimtohrli import (
    ZimtohrliDetails,
    zimtohrli,
    zimtohrli_details,
    zimtohrli_to_mos,
)

assert "torchmetrics" not in sys.modules
assert "torchzimtohrli.metric" not in sys.modules
assert "Zimtohrli" in torchzimtohrli.__all__
assert "Zimtohrli" in dir(torchzimtohrli)
assert not hasattr(torchzimtohrli, "distance")
assert not hasattr(torchzimtohrli, "distance_batch")
assert callable(zimtohrli) and callable(zimtohrli_details) and callable(zimtohrli_to_mos)
assert ZimtohrliDetails._fields == ("distance", "mos", "channel_distances", "sample_rate")
assert isinstance(torchzimtohrli.__version__, str) and torchzimtohrli.__version__
try:
    _ = torchzimtohrli.does_not_exist
except AttributeError:
    pass
else:
    raise AssertionError("expected AttributeError for unknown attribute")
"""

_BLOCKED_SUBPROCESS = r"""
import importlib
import inspect
import sys


class _BlockTorchMetrics:
    def find_spec(self, fullname, path, target=None):
        if fullname == "torchmetrics" or fullname.startswith("torchmetrics."):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None


sys.meta_path.insert(0, _BlockTorchMetrics())

import torch
import torchzimtohrli
from torchzimtohrli import (
    ZimtohrliDetails,
    zimtohrli,
    zimtohrli_details,
    zimtohrli_to_mos,
)

assert "torchmetrics" not in sys.modules
assert "torchzimtohrli.metric" not in sys.modules

reference = torch.linspace(-0.5, 0.5, 64)
estimate = reference.roll(7) * 0.5
d_func = zimtohrli(estimate, reference, fs=48_000)
details = zimtohrli_details(reference=reference, degraded=estimate, fs=48_000)
mos = zimtohrli_to_mos(d_func)
assert isinstance(details, ZimtohrliDetails)
assert torch.isfinite(d_func) and torch.isfinite(details.distance) and torch.isfinite(mos)
assert torch.equal(d_func, details.distance) and torch.equal(details.mos, mos)
assert "torchmetrics" not in sys.modules
assert "torchzimtohrli.metric" not in sys.modules


def _check_missing(action):
    try:
        action()
    except ModuleNotFoundError as exc:
        assert exc.name == "torchmetrics", f"unexpected exc.name: {exc.name!r}"
        assert "torchzimtohrli[metrics]" in str(exc), f"missing extra hint: {exc!s}"
    else:
        raise AssertionError("expected ModuleNotFoundError")


_check_missing(lambda: getattr(torchzimtohrli, "Zimtohrli"))
_check_missing(lambda: exec("from torchzimtohrli import Zimtohrli", {}))
_check_missing(lambda: exec("from torchzimtohrli import *", {}))
_check_missing(lambda: hasattr(torchzimtohrli, "Zimtohrli"))
_check_missing(lambda: inspect.getmembers(torchzimtohrli))
_check_missing(lambda: importlib.import_module("torchzimtohrli.metric"))
assert "torchzimtohrli.metric" not in sys.modules
"""

_TRANSITIVE_ERROR_SUBPROCESS = r"""
import importlib
import sys


class _BrokenTransitiveDep:
    def find_spec(self, fullname, path, target=None):
        if fullname == "torchmetrics":
            raise ModuleNotFoundError("No module named 'other_dep'", name="other_dep")
        return None


sys.meta_path.insert(0, _BrokenTransitiveDep())

try:
    importlib.import_module("torchzimtohrli.metric")
except ModuleNotFoundError as exc:
    assert exc.name == "other_dep", f"unexpected exc.name: {exc.name!r}"
    assert "torchzimtohrli[metrics]" not in str(exc), f"masked transitive error: {exc!s}"
else:
    raise AssertionError("expected ModuleNotFoundError")
"""


def _run_subprocess(code: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_import_is_lazy_in_fresh_interpreter():
    _run_subprocess(_LAZY_SUBPROCESS)


def test_without_torchmetrics_functional_works_and_metric_names_extra():
    _run_subprocess(_BLOCKED_SUBPROCESS)


def test_transitive_missing_dependency_is_not_masked():
    _run_subprocess(_TRANSITIVE_ERROR_SUBPROCESS)


def test_direct_environment_matches_torchmetrics_availability():
    reference = torch.linspace(-0.5, 0.5, 64)
    estimate = reference.roll(7) * 0.5
    score = zimtohrli(estimate, reference, fs=48_000)
    details = zimtohrli_details(reference=reference, degraded=estimate, fs=48_000)
    assert isinstance(details, ZimtohrliDetails)
    assert torch.isfinite(score)
    torch.testing.assert_close(score, details.distance, rtol=0, atol=0)
    torch.testing.assert_close(details.mos, zimtohrli_to_mos(score), rtol=0, atol=0)

    if importlib.util.find_spec("torchmetrics") is None:
        with pytest.raises(ModuleNotFoundError, match=r"torchzimtohrli\[metrics\]") as exc_info:
            _ = torchzimtohrli.Zimtohrli
        assert exc_info.value.name == "torchmetrics"
        with pytest.raises(ModuleNotFoundError, match=r"torchzimtohrli\[metrics\]") as exc_info:
            exec("from torchzimtohrli import Zimtohrli", {})
        assert exc_info.value.name == "torchmetrics"
        with pytest.raises(ModuleNotFoundError, match=r"torchzimtohrli\[metrics\]") as exc_info:
            importlib.import_module("torchzimtohrli.metric")
        assert exc_info.value.name == "torchmetrics"
    else:
        from torchzimtohrli import Zimtohrli

        assert torchzimtohrli.Zimtohrli is Zimtohrli
        metric = Zimtohrli(fs=48_000)
        torch.testing.assert_close(metric(estimate, reference), score)
