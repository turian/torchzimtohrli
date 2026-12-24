"""Halving every sample error can raise Zimtohrli dissimilarity, as pinned Google does.

https://github.com/turian/verifyzimtohrli/issues/221
"""

import pytest
import torch

from torchzimtohrli.functional import zimtohrli


def test_halved_error_follows_google():
    # Twelve-sample blocks. Only the error pulse changes, so the half error has
    # a quarter of the mean squared error.
    def wave(error):
        block = [0.5, -0.5, 0.0, 0.0, 0.0, 0.0, error, -error, 0.0, 0.0, 0.0, 0.0]
        return torch.tensor(block * 4000, dtype=torch.float32)

    estimates = torch.stack([wave(e) for e in (0.9375, 0.46875, 0.5, 0.25)])
    scores = zimtohrli(estimates, wave(0.0).expand_as(estimates)).tolist()
    # Pinned Google bca3c9cd, static SSE2:
    # https://github.com/turian/verifyzimtohrli/actions/runs/51648606336
    google = [
        0.0034702420234680176,
        0.012460410594940186,
        0.017957687377929688,
        0.0032042264938354492,
    ]
    assert scores == pytest.approx(google, rel=0, abs=2**-24)
    full, half, control_full, control_half = scores
    assert half > full
    assert control_half < control_full
