"""Halving every sample error can raise Zimtohrli dissimilarity, as pinned Google does.

https://github.com/turian/verifyzimtohrli/issues/221
"""

import torch

from torchzimtohrli.functional import zimtohrli


def test_halved_error_follows_google(capsys):
    # Twelve-sample blocks. Only the error pulse changes, so the half error has
    # a quarter of the mean squared error.
    def wave(error):
        block = [0.5, -0.5, 0.0, 0.0, 0.0, 0.0, error, -error, 0.0, 0.0, 0.0, 0.0]
        return torch.tensor(block * 4000, dtype=torch.float32)

    errors = (0.9375, 0.46875, 0.5, 0.25)
    scores = [zimtohrli(wave(e), wave(0.0)).item() for e in errors]
    with capsys.disabled():
        print("halved-error scores", dict(zip(errors, map(float.hex, scores))), scores)
    full, half, control_full, control_half = scores
    # Pinned Google bca3c9cd, static SSE2, as recorded on the issue.
    assert abs(full - 0.0034702420) < 1e-6
    assert abs(half - 0.0124604106) < 1e-6
    assert half > full
    assert control_half < control_full
