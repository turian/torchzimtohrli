"""The compiled CPU benchmark prototype repeats the package's stages bit for bit."""

import os
import platform
import shutil
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch

from torchzimtohrli import _alignment, _api, _filterbank, _nsim, _resonator

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
import native_forward

pytestmark = pytest.mark.skipif(
    sys.platform != "linux"
    or platform.machine() != "x86_64"
    or shutil.which(os.environ.get("CXX", "g++")) is None,
    reason="the prototype is checked only on x86-64 Linux with a C++ compiler",
)


def _pair(samples: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(samples)
    reference = (torch.randn(3, samples, generator=generator) * 0.3).clamp(-1, 1)
    estimate = reference + 0.05 * torch.randn(3, samples, generator=generator)
    return reference, estimate.clamp(-1, 1)


@pytest.fixture(params=(1, 2))
def threads(request):
    previous = torch.get_num_threads()
    torch.set_num_threads(request.param)
    yield request.param
    torch.set_num_threads(previous)


@pytest.mark.parametrize("samples", (1, 31, 563, 564, 565, 4512, 12001))
def test_stages_and_scores_are_bit_identical(samples, threads):
    reference, estimate = _pair(samples)
    drive = _resonator.drive(reference)
    assert torch.equal(native_forward.drive(reference), drive)
    assert torch.equal(native_forward.frame_energy(drive), _filterbank.frame_energy(drive))
    expected = _api._score(reference[:, None], estimate[:, None], diagnostics=True)[1]
    paths, lengths = native_forward.align(expected.scaled_reference, expected.scaled_estimate)
    assert torch.equal(paths, expected.paths)
    assert torch.equal(lengths, expected.lengths)
    assert torch.equal(native_forward.distances(reference, estimate), expected.distances[:, 0])


@pytest.mark.parametrize("shape", ((2, 2), (2, 9), (9, 2), (40, 57)))
def test_alignment_matches_on_tied_costs(shape, threads):
    generator = torch.Generator().manual_seed(sum(shape))
    # Two-valued frames make many equal path costs.
    a, b = ((torch.rand(3, n, 128, generator=generator) > 0.5).float() for n in shape)
    for got, want in zip(native_forward.align(a, b), _alignment.align(a, b)):
        assert torch.equal(got, want)


@pytest.mark.parametrize("width,dim", ((1, 1), (5, 2), (8, 1), (200, 1)))
def test_prefix_sums_match(width, dim):
    values = torch.rand(2, 33, 128, generator=torch.Generator().manual_seed(width)) * 100
    assert torch.equal(
        native_forward.trailing_sum(values, width, dim), _nsim._trailing_sum(values, width, dim)
    )


def test_wrong_contraction_is_detected():
    """A kernel that contracts differently from PyTorch must fail the comparison."""
    capability = torch.backends.cpu.get_cpu_capability()
    if capability not in ("AVX2", "AVX512"):
        pytest.skip("the planted mistake is specified for x86 vector kernels")
    drive = _resonator.drive(_pair(4512)[0])
    with mock.patch.object(torch.backends.cpu, "get_cpu_capability", return_value="DEFAULT"):
        planted = native_forward.frame_energy(drive)
    assert not torch.equal(planted, _filterbank.frame_energy(drive))
