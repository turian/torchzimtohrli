"""Short full-width stereo streams and the eight-second functional input gate."""

import pytest
import torch

from test_batch import _BATCH_ATOL
from tools.probe_gradients import waveform_pair
from torchzimtohrli._api import distance
from torchzimtohrli.functional import _prepare_waveforms, zimtohrli


@pytest.mark.parametrize("batch", [16, 32])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.inference_mode()
def test_large_stereo_stream_preserves_every_lane(batch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable for the short stereo stream")

    # Each channel spells out its own index across five or six complete
    # batches. Any two lanes differ on at least one call. Only two isolated
    # controls are needed, regardless of the batch width.
    active = torch.stack(waveform_pair(64), dim=-1).to(device)
    controls = torch.stack((torch.zeros_like(active), active))
    expected = distance(*controls.unbind(-1), reduction="none")
    assert expected[1] - expected[0] > 2 * _BATCH_ATOL
    lanes = torch.arange(2 * batch, device=device).reshape(batch, 2)
    order = (5 * torch.arange(batch, device=device) + 1) % batch

    def forward(packed):
        target, preds = packed.unbind(-1)
        assert not target.is_contiguous() and not preds.is_contiguous()
        scores = zimtohrli(preds, target)
        assert scores.shape == (batch, 2) and scores.device == packed.device
        assert scores.dtype == torch.float32 and torch.isfinite(scores).all()
        return scores

    for bit in range((2 * batch - 1).bit_length()):
        marker = (lanes >> bit) & 1
        packed = controls[marker]
        shuffled = packed[order].flip(1)
        scores = forward(packed)
        swapped = forward(shuffled)
        torch.testing.assert_close(scores, expected[marker], rtol=0, atol=_BATCH_ATOL)
        if bit == 0:
            # Omitting the channel correction preserves every row mean.
            assert torch.equal(swapped.mean(1), scores[order].mean(1))
            assert (swapped != scores[order]).all()
        torch.testing.assert_close(swapped.flip(1), scores[order], rtol=0, atol=_BATCH_ATOL)


@pytest.mark.parametrize("batch", [16, 32])
def test_large_stereo_functional_extent(batch):
    # Broadcast only in time. The true functional preflight must preserve
    # the original channel order and storage without scoring long clips.
    lanes = 2 * batch
    values = torch.arange(1, lanes + 1, dtype=torch.float32).reshape(batch, 2, 1) / 64
    target = values.expand(-1, -1, 384_001)
    preds = (-values).expand_as(target)
    reference, estimate = _prepare_waveforms(preds[..., :-1], target[..., :-1], 48_000)
    for prepared, original in ((reference, target), (estimate, preds)):
        assert prepared.shape == (lanes, 1, 384_000)
        assert prepared.data_ptr() == original.data_ptr() and prepared.stride(-1) == 0
        assert torch.equal(prepared[:, 0, -1], original[:, :, 0].flatten())

    with pytest.raises(ValueError, match=f"384000 samples per channel for {lanes} channel pairs"):
        _prepare_waveforms(preds, target, 48_000)
