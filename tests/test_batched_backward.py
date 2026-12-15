"""Whole stereo pairs must contribute equally across scorer calls."""

import math

import pytest
import torch

from examples.batched_backward import backward_batch, main
from tools.probe_gradients import waveform_pair
from torchzimtohrli.functional import zimtohrli


def batch_data(batch, samples):
    reference, estimate = waveform_pair(samples)
    target = torch.stack((reference, estimate)).expand(batch, -1, -1)
    preds = target.clone()
    # Put different scores in both the first and the short final group.
    preds[[0, -2, -1]] = torch.stack((estimate, reference))
    return preds, target


@pytest.mark.parametrize("batch", [16, 32])
def test_partial_group_matches_one_mean_through_shared_graph(batch):
    source, target = batch_data(batch, 96)
    source.requires_grad_()
    target = target.tanh()
    expected = zimtohrli(source.tanh(), target)
    (expected_grad,) = torch.autograd.grad(expected.mean(), source)
    assert expected_grad[0].any() and expected_grad[-1].any()

    scores = backward_batch(source.tanh(), target, max_pairs=7)
    assert scores.grad_fn is None and not scores.requires_grad
    assert source.grad[0].any() and source.grad[-1].any()
    torch.testing.assert_close(scores, expected.detach())
    # Compare in per-channel units so division by 2B cannot hide a lost gradient.
    torch.testing.assert_close(source.grad * scores.numel(), expected_grad * scores.numel())
    wrong = torch.stack([part.mean() for part in scores.split(7)]).mean()
    assert not torch.isclose(wrong, expected.detach().mean())


def test_default_group_limit_keeps_the_last_whole_stereo_pair():
    # 31 pairs fit. The 32nd pair needs another scorer call.
    preds, target = batch_data(32, 257)
    preds.requires_grad_()
    with pytest.raises(ValueError, match="autograd"):
        zimtohrli(preds, target)
    scores = backward_batch(preds, target)
    last = preds[-1].detach().requires_grad_()
    expected = zimtohrli(last, target[-1])
    (grad,) = torch.autograd.grad(expected.sum(), last)
    assert grad.any() and preds.grad[-1].any() and torch.isfinite(preds.grad).all()
    torch.testing.assert_close(scores[-1], expected.detach())
    torch.testing.assert_close(preds.grad[-1] * 64, grad)


@pytest.mark.parametrize("batch,samples", [(16, 8193), (32, 384_000), (15, 96)])
def test_reject_oversized_pairs_and_incomplete_batches_before_backward(batch, samples):
    x = torch.zeros(1).expand(batch, 2, samples).requires_grad_()
    with pytest.raises(ValueError, match="one stereo pair" if samples > 8192 else "complete"):
        backward_batch(x, x.detach())
    assert x.grad is None


def test_stream_processes_each_complete_batch(tmp_path, capsys):
    import numpy as np

    paths = []
    for batch in (16, 32):
        path = tmp_path / f"{batch}.npz"
        preds, target = batch_data(batch, 96)
        np.savez(path, preds=preds.numpy(), target=target.numpy())
        paths.append(path)
    main(iter(paths))
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert [row[:2] for row in rows] == [["0", "16"], ["1", "32"]]
    for _, _, mean, norm in rows:
        assert all(math.isfinite(x) and x > 0 for x in (float(mean), float(norm)))
