"""Check that the public waveform scorer preserves example and channel identity."""

import pytest
import torch

from torchzimtohrli import distance, distance_batch
from torchzimtohrli._alignment import align
from torchzimtohrli._api import _diagnose
from torchzimtohrli._nsim import nsim


@pytest.mark.parametrize("batch", [1, 2, 8, 14])
@pytest.mark.parametrize("channels", [1, 2])
def test_noncontiguous_batch_against_individual_calls(batch, channels):
    base = torch.linspace(-0.75, 0.75, 96)[::2]
    reference = base.expand(batch, channels, -1)
    gains = torch.linspace(0.0, 1.0, batch * channels).reshape(batch, channels, 1)
    estimate = (gains * base).repeat_interleave(2, dim=2)[:, :, ::2]
    assert not reference.is_contiguous() and not estimate.is_contiguous()
    before = estimate.clone()
    expected = torch.stack(
        [distance(x, y, reduction="none") for x, y in zip(reference, estimate, strict=True)]
    )
    per_channel = distance_batch(reference, estimate, reduction="none")
    assert per_channel.shape == (batch, channels)
    torch.testing.assert_close(per_channel, expected, rtol=0, atol=3e-7)
    for reduction, folded in (
        ("mean", expected.mean(1)),
        ("rms", expected.square().mean(1).sqrt()),
    ):
        actual = distance_batch(reference, estimate, reduction=reduction)
        assert actual.shape == (batch,)
        torch.testing.assert_close(actual, folded, rtol=0, atol=3e-7)
    order = [*reversed(range(batch)), 0]
    permuted = distance_batch(reference[order], estimate[order], reduction="none")
    torch.testing.assert_close(permuted, expected[order], rtol=0, atol=3e-7)
    assert torch.equal(estimate, before)


def test_shared_reference_is_scaled_afresh():
    x = torch.linspace(-0.45, 0.45, 96).expand(3, 1, -1)
    y = x * torch.tensor([0.125, 1.0, 2.0])[:, None, None]
    trace = _diagnose(x, y)
    assert torch.equal(trace.reference[0], trace.reference[2])
    assert not torch.equal(trace.scaled_reference[0], trace.scaled_reference[2])
    assert torch.equal(trace.scaled_reference[1], trace.reference[1])
    assert trace.distances[1, 0] < trace.distances[0, 0]
    order = [2, 0, 1]
    again = _diagnose(x[order], y[order])
    for field in ("scaled_reference", "scaled_estimate", "paths", "lengths", "distances"):
        torch.testing.assert_close(getattr(again, field), getattr(trace, field)[order])


def test_chunked_full_path_keeps_lookahead_and_pending_energy():
    x = torch.zeros(1, 1, 597)
    x[0, 0, [0, 32, 550, 596]] = torch.tensor([0.75, -0.3, 0.4, -1.0])
    y = x.roll(2, dims=-1)
    whole = _diagnose(x, y)
    split = _diagnose(x, y, chunk_size=7)
    assert whole.drive.shape == (2, 597)
    assert whole.energy.shape == (2, 2, 128)
    assert whole.lengths.tolist() == [2]
    assert whole.paths[0, :2].tolist() == [[0, 0], [1, 1]]
    for field in ("drive", "energy", "reference", "estimate", "paths", "lengths", "distances"):
        torch.testing.assert_close(getattr(split, field), getattr(whole, field), rtol=0, atol=0)
    torch.testing.assert_close(whole.distances, distance_batch(x, y, reduction="none"))


def test_two_equal_duration_paths_can_have_different_lengths():
    # Supplied frames isolate the alignment-to-NSIM boundary. The second
    # example repeats an index on each axis before reaching the final corner.
    a = torch.tensor([[1, 1, 1, 3, 2, 2]], dtype=torch.float32).expand(2, -1)
    b = torch.stack((a[0], torch.tensor([1, 1, 3, 3, 2, 2], dtype=torch.float32)))
    a, b = (x[..., None].expand(-1, -1, 128) for x in (a, b))
    paths, lengths = align(a, b)
    assert lengths.tolist() == [6, 7]
    assert paths[1, :7].tolist() == [
        [0, 0], [1, 1], [2, 1], [3, 2], [3, 3], [4, 4], [5, 5]
    ]
    similarity = nsim(a, b, paths, lengths)
    wrong = nsim(a, b, paths[:1].expand_as(paths), lengths[:1].expand_as(lengths))
    assert similarity[1] > wrong[1]
    for i, n in enumerate((6, 7)):
        lane = slice(i, i + 1)
        alone = nsim(a[lane], b[lane], paths[lane, :n], lengths[lane])
        torch.testing.assert_close(similarity[lane], alone, rtol=0, atol=1e-7)
