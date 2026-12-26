"""Waveform ownership, supported domain and error ordering."""

import struct

import pytest
import torch

from torchzimtohrli._api import distance, distance_batch
from torchzimtohrli._inputs import prepare_pair


@pytest.mark.parametrize(
    ("call", "shape", "message"),
    [
        (distance, (), "shape"),
        (distance, (1, 1, 1), "shape"),
        (distance_batch, (8, 64), "shape"),
        (distance, (64, 2), "1 or 2 channels"),
        (distance_batch, (1, 3, 32), "1 or 2 channels"),
        (distance, (0,), "nonempty"),
        (distance, (0, 30), "nonempty"),
        (distance_batch, (0, 1, 8), "nonempty"),
        (distance_batch, (3, 2, 0), "nonempty"),
    ],
)
def test_invalid_layouts(call, shape, message):
    x = torch.zeros(shape)
    with pytest.raises(ValueError, match=f"reference must have .*{message}"):
        call(x, x)


def test_never_coerces_or_broadcasts():
    x = torch.zeros(33)
    with pytest.raises(TypeError, match="reference must be a torch.Tensor"):
        distance([0.0], x)
    with pytest.raises(TypeError, match="estimate must be a dense strided tensor"):
        distance(x, x.to_sparse())
    for dtype in (torch.int16, torch.float16, torch.bfloat16, torch.float64):
        with pytest.raises(TypeError, match="estimate must have dtype torch.float32"):
            distance(x, x.to(dtype=dtype))
    for other in (x[:-1], x[None, :], x.expand(2, -1)):
        with pytest.raises(ValueError, match="identical shapes"):
            distance(x, other)
    with pytest.raises(ValueError, match="identical shapes"):
        distance_batch(x.expand(2, 1, -1), x.expand(1, 1, -1))
    meta = torch.empty_like(x, device="meta")
    with pytest.raises(ValueError, match="same device"):
        distance(x, meta)
    with pytest.raises(ValueError, match="CPU or CUDA"):
        distance(meta, meta)


@pytest.mark.parametrize("call", [distance, distance_batch])
def test_options_are_explicit(call):
    x = torch.zeros(1, 1, 8) if call is distance_batch else torch.zeros(8)
    with pytest.raises(TypeError, match="integer"):
        call(x, x, sample_rate=48000.0)
    with pytest.raises(ValueError, match="48000 Hz"):
        call(x, x, sample_rate=44100)
    with pytest.raises(TypeError, match="string"):
        call(x, x, reduction=None)
    with pytest.raises(ValueError, match="reduction must be"):
        call(x, x, reduction="sum")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_final_sample_and_error_order(bad):
    x = torch.zeros(2, 2, 32)
    y = x.clone()
    y[-1, -1, -1] = bad
    with pytest.raises(ValueError, match="estimate must contain only finite"):
        distance_batch(x, y)
    x[0, 0, 0] = -2
    with pytest.raises(ValueError, match="reference samples must lie"):
        distance_batch(x, y)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_one_float_beyond_range(sign):
    x = torch.tensor([0.0, sign])
    y = x.clone()
    y[-1] = torch.nextafter(x[-1], torch.tensor(2 * sign))
    with pytest.raises(ValueError, match="estimate samples must lie"):
        distance(x, y)


def test_strided_alias_sample_words_and_gradient_ownership():
    values = [-1.0, -0.0, 0.0, 2.0**-120, 1.0]
    base = torch.tensor(values).repeat_interleave(2)
    base.requires_grad_()
    x = base[::2]
    a, b = prepare_pair(x, x, batched=False, sample_rate=48000, reduction="none")
    assert a.shape == b.shape == (1, 1, len(values))
    assert a.data_ptr() == b.data_ptr() == base.data_ptr()
    expected = [struct.unpack("<i", struct.pack("<f", v))[0] for v in values]
    for wave in (a, b):
        assert wave.flatten().contiguous().view(torch.int32).tolist() == expected
    b.sum().backward()
    torch.testing.assert_close(base.grad, torch.tensor([1.0, 0.0] * len(values)))


def test_preflight_limits_even_for_expanded_views():
    x = torch.tensor(0.0)
    with pytest.raises(ValueError, match="816000 samples"):
        distance(x.expand(816_001), x.expand(816_001))
    with pytest.raises(ValueError, match="384000 samples"):
        distance_batch(x.expand(29, 1, 384_001), x.expand(29, 1, 384_001))
    with pytest.raises(ValueError, match="64 channel pairs"):
        distance_batch(x.expand(33, 2, 1), x.expand(33, 2, 1))
    a = x.expand(2, 2, 240_001)
    b = a.clone().requires_grad_()
    with pytest.raises(ValueError, match="autograd requires"):
        distance_batch(a, b)
    with torch.no_grad():
        prepare_pair(a, b, batched=True, sample_rate=48000, reduction="mean")


@pytest.mark.parametrize("channels", [1, 2])
def test_standard_checkpoint_batch_preparation(channels):
    # Exercise the actual gate with expanded views. Full forward timing and
    # parity on real recordings run separately on the benchmark workers.
    shape = (14, channels, 8 * 48_000)
    ref = torch.tensor(0.25).expand(shape)
    pred = torch.tensor(-0.5).expand(shape)
    with torch.no_grad():
        a, b = prepare_pair(
            ref, pred, batched=True, sample_rate=48_000, reduction="none"
        )
    assert a.shape == b.shape == (14, channels, 384_000)
    assert a is ref and b is pred


def test_whole_odaq_stereo_batch_preparation():
    x = torch.tensor(0.25).expand(14, 2, 782_947)
    a, b = prepare_pair(x, x, batched=True, sample_rate=48_000, reduction="none")
    assert a is x and b is x
