"""Supplied-drive checks independent of the waveform front end."""

import hashlib
import math
import struct

import pytest
import torch

from torchzimtohrli import _filterbank
from torchzimtohrli._filterbank import (
    FREQUENCIES_HZ,
    _coefficients,
    _flush,
    _initial_state,
    _process,
    frame_energy,
)


def test_frequency_table_and_derived_parameters():
    # SHA-256 of the pinned C++ kFreq initializers serialized as LE float32.
    expected = "5e8c8ed67ae7c23d844d514d098107f3df438490116668bb4a63168e39a2fd4b"
    assert hashlib.sha256(struct.pack("<130f", *FREQUENCIES_HZ)).hexdigest() == expected

    # Scalar predictions from the geometric-mean bandwidth formula. Round to
    # binary32 at the C++ float operations. These are not native observations.
    c = _coefficients(torch.device("cpu"))
    for band, decay, gain, cosine, neg_sine in [
        (0, 0.9978227615, 0.00134778209, 0.9999949336, -0.0031872713),
        (63, 0.9784405231, 10.62498474, 0.9667060375, -0.2558895051),
        (127, 0.8216806650, 6634.331055, -0.8428024054, -0.5382230878),
    ]:
        assert c.decay[band].item() == pytest.approx(decay, abs=1e-7)
        assert c.gain[band].item() == pytest.approx(gain, rel=1e-5)
        assert c.cosine[band].item() == pytest.approx(cosine, abs=1e-7)
        assert c.negative_sine[band].item() == pytest.approx(neg_sine, abs=1e-7)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rotation_words_from_binary32_angles(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    step = f32(math.tau / 48000)
    angles = [f32(f32(hz) * step) for hz in FREQUENCIES_HZ[1:-1]]
    rotations = _coefficients(torch.device(device))
    assert rotations.cosine.tolist() == [f32(math.cos(x)) for x in angles]
    assert rotations.negative_sine.tolist() == [f32(-math.sin(x)) for x in angles]

    # CalculateBandwidthInHz rounds the product and root before subtraction.
    hz = list(map(f32, FREQUENCIES_HZ))
    edges = [f32(math.sqrt(f32(a * b))) for a, b in zip(hz, hz[1:])]
    widths = [f32(b - a) for a, b in zip(edges, edges[1:])]
    assert rotations.decay.tolist() == [
        f32(0.9996073584827937 ** (w * 0.73227703638356523)) for w in widths
    ]


def nudged_window_exp(value):
    """The window exponential with offset 119 one binary32 step high.

    CUDA expf missed by that much there on an L4. We plant the step ourselves,
    because another device or CUDA release may round differently.
    """
    out = value.double().exp().float()
    out[119] = torch.nextafter(out[119], out.new_tensor(float("inf")))
    return out


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_window_words_from_binary64_exp_and_planted_one_step_control(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    def word(x):
        return struct.unpack("<I", struct.pack("<f", x))[0]

    # ChunkedAnalyzer evaluates std::exp(float) on the binary32 exponent and
    # forms weight and 1.0f - weight in binary32.
    scale = f32(2.0 / _filterbank._BLOCK)
    slope = f32(8.0246040186567118)
    exponents = [
        f32(slope * f32(f32(scale * f32(i + 0.5)) - 1.0))
        for i in range(_filterbank._BLOCK)
    ]
    expected_weight = [f32(1.0 / f32(1.0 + f32(math.exp(x)))) for x in exponents]
    expected_complement = [f32(1.0 - w) for w in expected_weight]

    target = torch.device(device)
    coeff = _coefficients(target)
    # The oracle above repeats the recipe of _exp_f32, so Google's build is the
    # authority: SHA-256 of the 564 LE float32 words of google/zimtohrli
    # bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94, built with -O3 -march=x86-64
    # -ffp-contract=off (gcc:14.2.0-bookworm, glibc 2.36).
    for field, digest in (
        ("weight", "fa41277f6ff4940e18a30a8894c370b0d9dbcc81bc112d3dc4806ac65349c944"),
        ("complement", "a3c3581391cd494a94a4fdf2d896c05a4719faa10c1b0c4093bf43b75bffbeea"),
    ):
        words = struct.pack("<564f", *getattr(coeff, field).tolist())
        assert hashlib.sha256(words).hexdigest() == digest, field
    assert coeff.weight.tolist() == expected_weight
    assert coeff.complement.tolist() == expected_complement
    assert word(coeff.weight[119].item()) == 0x3F7D8330
    assert word(coeff.complement[119].item()) == 0x3C1F3400
    if device == "cuda":
        host = _coefficients(torch.device("cpu"))
        for field in host._fields:
            assert torch.equal(
                getattr(coeff, field).cpu().view(torch.int32),
                getattr(host, field).view(torch.int32),
            ), field

    # Planted negative control: one step in exp shifts weight[119] by 2 ULP and
    # complement[119] by 128 ULP, through cancellation in 1 - weight.
    with monkeypatch.context() as patch:
        patch.setattr(_filterbank, "_exp_f32", nudged_window_exp)
        drifted = _coefficients(target)
    assert word(drifted.weight[119].item()) == 0x3F7D832E
    assert word(drifted.complement[119].item()) == 0x3C1F3480
    assert abs(word(drifted.complement[119].item()) - word(coeff.complement[119].item())) == 128

    restored = _coefficients(target)
    assert torch.equal(restored.weight.view(torch.int32), coeff.weight.view(torch.int32))
    assert torch.equal(restored.complement.view(torch.int32), coeff.complement.view(torch.int32))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_phase_rounds_each_product_before_adding(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    drive = torch.zeros(1, 2256, device=device)
    coeff = _coefficients(drive.device)
    state = _initial_state(drive, coeff)
    # Scalar binary32 replay in band 92. The second rotation distinguishes
    # fused multiplication, the second block also distinguishes a fused norm.
    _, state = _process(drive[:, :2], state, coeff)
    assert state.phase[:, 0, 92].tolist() == [14.271240234375, -213.86756896972656]
    _, state = _process(drive[:, 2:1128], state, coeff)
    assert state.phase[:, 0, 92].tolist() == [212.81517028808594, -25.547992706298828]
    # Google static SSE2 after the fourth normalization. The input to
    # sqrt is 45944.13671875 and the nearest float32 root is 214.34584045410156.
    _, state = _process(drive[:, 1128:], state, coeff)
    assert state.phase[:, 0, 92].tolist() == [208.25299072265625, -50.731521606445312]


def test_changed_center_frequency_is_local_to_three_bands(monkeypatch):
    drive = torch.tensor([[1.0, 0.0]])
    expected = frame_energy(drive)
    altered = list(FREQUENCIES_HZ)
    altered[64] += 20.0
    with monkeypatch.context() as patch:
        patch.setattr(_filterbank, "FREQUENCIES_HZ", tuple(altered))
        changed = frame_energy(drive)
    # The two neighboring geometric bandwidths also depend on this center.
    assert (expected != changed)[0, 0].nonzero().flatten().tolist() == [62, 63, 64]
    assert torch.equal(frame_energy(drive), expected)


def test_complex_scalar_replay_and_reversed_update_witness():
    values = [0.5, -0.125, 0.0, 0.0, -0.25, 0.5]
    drive = torch.tensor([values])
    coeff = _coefficients(drive.device)
    state = _initial_state(drive, coeff)
    # Independent scalar complex arithmetic for the 1976.84 Hz band.
    w = 0.9784405231
    phase = 10.62498474 + 0j
    rotation = complex(0.9667060375, -0.2558895051)
    first = second = third = 0j
    current = pending = 0.0
    for t, sample in enumerate(values):
        # The mutation injects before forwarding to the second stage.
        premature = w * third + (w * second + w * first + phase * sample)
        first, second, third = (
            w * first + phase * sample,
            w * (second + first),
            w * (third + second + first),
        )
        phase *= rotation
        share = 1 / (1 + math.exp(8.0246040186567118 * (2 * (t + 0.5) / 564 - 1)))
        energy = abs(third) ** 2
        current += share * energy
        pending += (1 - share) * energy

        frames, state = _process(drive[:, t : t + 1], state, coeff)
        assert not frames
        for actual, expected in (
            (state.phase, phase),
            (state.first, first),
            (state.second, second),
            (state.third, third),
        ):
            observed = complex(*actual[:, 0, 63].tolist())
            assert observed == pytest.approx(expected, rel=2e-6, abs=1e-7), t
        assert state.current[0, 63].item() == pytest.approx(current, rel=3e-6)
        # Subtraction from one magnifies roundoff near the start of the window.
        assert state.pending[0, 63].item() == pytest.approx(pending, rel=5e-4)
        if t == 0:
            assert energy == 0 and abs(premature) ** 2 > 1
    assert _flush(state)[0][0, 63].item() == pytest.approx(current + pending, rel=3e-6)


def test_boundary_overlap_renormalization_and_reset_witness():
    drive = torch.zeros(1, 565)
    drive[0, 562] = 1.0
    coeff = _coefficients(drive.device)
    initial = _initial_state(drive, coeff)
    # Only sample 563 contributes to the first frame. Its phasor was
    # injected at 562 after the two downstream accumulators advanced.
    _, before = _process(drive[:, :562], initial, coeff)
    expected = before.phase[:, 0].square().sum(0) * coeff.decay.square()
    frames, full = _process(drive[:, 562:564], before, coeff)
    assert len(frames) == 1 and full.offset == 0 and not _flush(full)
    torch.testing.assert_close(frames[0][0], expected * coeff.weight[-1], rtol=1e-6, atol=0)
    torch.testing.assert_close(full.current[0], expected * coeff.complement[-1], rtol=1e-6, atol=0)
    assert not torch.count_nonzero(full.pending)
    torch.testing.assert_close(full.phase[:, 0].norm(dim=0), coeff.gain, rtol=5e-7, atol=0)

    _, tail = _process(drive[:, 564:], full, coeff)
    _, reset = _process(drive[:, 564:], initial, coeff)
    assert torch.all(_flush(tail)[0] > full.current)
    assert not torch.count_nonzero(_flush(reset)[0])
    assert torch.equal(frame_energy(drive[:, :564]), frames[0][:, None])
    assert torch.equal(frame_energy(drive), torch.stack([frames[0], _flush(tail)[0]], 1))


def test_boundary_preserves_phase_direction_for_opposite_impulses():
    # A phase reset preserves the norm and is invisible to one isolated
    # impulse. Opposite impulses across the boundary interfere at sample 565.
    drive = torch.zeros(1, 566)
    drive[0, 563], drive[0, 564] = 1.0, -1.0
    coeff = _coefficients(drive.device)
    initial = _initial_state(drive, coeff)
    frames, boundary = _process(drive[:, :564], initial, coeff)
    assert len(frames) == 1 and not torch.count_nonzero(frames[0])

    # Independent scalar prediction for band 63, using the rotation raised
    # to the sample index. Renormalization changes only its magnitude.
    gain, w = 10.62498474, 0.9784405231
    rotation = complex(0.9667060375, -0.2558895051)
    p = gain * rotation**563
    q = gain * (rotation / abs(rotation)) ** 564
    assert complex(*boundary.first[:, 0, 63].tolist()) == pytest.approx(p, rel=5e-5)
    assert complex(*boundary.phase[:, 0, 63].tolist()) == pytest.approx(q, rel=5e-5)

    def tail_energy(state):
        _, tail = _process(drive[:, 564:], state, coeff)
        return _flush(tail)[0][0, 63].item()

    # The two third-accumulator values are w*p and 3*w²*p - w*q.
    expected = abs(w * p) ** 2 + abs(3 * w**2 * p - w * q) ** 2
    reset = abs(w * p) ** 2 + abs(3 * w**2 * p - w * gain) ** 2
    baseline = tail_energy(boundary)
    changed = tail_energy(boundary._replace(phase=initial.phase))
    assert baseline == pytest.approx(expected, rel=1e-4)
    assert changed == pytest.approx(reset, rel=1e-4)
    assert changed > 1.5 * baseline
    assert tail_energy(boundary) == baseline


def test_second_renormalization_occurs_after_the_last_injection():
    # A separate impulse on each side exposes both an early and a late
    # correction. Magnify radial drift without changing the phase angle.
    drive = torch.zeros(2, 1130)
    drive[0, 1127] = 1
    drive[1, 1128] = 1
    coeff = _coefficients(drive.device)
    frames, state = _process(drive[:, :1126], _initial_state(drive, coeff), coeff)
    assert len(frames) == 1 and state.offset == 562
    drifted = state._replace(phase=2 * state.phase)
    frames, before = _process(drive[:, 1126:1127], drifted, coeff)
    assert not frames and before.offset == 563
    frames, after = _process(drive[:, 1127:1128], before, coeff)
    assert len(frames) == 1 and after.offset == 0 and not torch.count_nonzero(frames[0])

    # Band 63 uses the doubled magnitude for the last injection and the
    # corrected magnitude for the next. Existing accumulators retain scale.
    gain, w = 10.62498474, 0.9784405231
    assert before.phase[:, 0, 63].norm().item() == pytest.approx(2 * gain, rel=5e-5)
    assert after.first[:, 0, 63].norm().item() == pytest.approx(2 * gain, rel=5e-5)
    assert after.phase[:, 0, 63].norm().item() == pytest.approx(gain, rel=1e-6)
    _, tail = _process(drive[:, 1128:], after, coeff)
    # The first two nonzero third-accumulator magnitudes are g*w and 3*g*w².
    earlier, later = _flush(tail)[0][:, 63].tolist()
    assert earlier == pytest.approx((2 * gain * w) ** 2 * (1 + 9 * w**2), rel=1e-4)
    assert later == pytest.approx((gain * w) ** 2, rel=3e-6)


def test_chunks_and_lane_independence():
    # Off-center tone, silence, deterministic noise, and an isolated transient.
    generator = torch.Generator().manual_seed(43)
    drive = torch.zeros(4, 1129)
    drive[0] = torch.sin(torch.arange(1129) * (math.tau * 440 / 48000))
    drive[2] = torch.rand(1129, generator=generator) - 0.5
    drive[3, 564] = -1
    expected = frame_energy(drive, chunk_size=2000)
    assert expected.shape == (4, 3, 128)
    assert not torch.count_nonzero(expected[1])
    assert not torch.count_nonzero(expected[3, 0])
    assert torch.all(expected[3, 1] > 0)
    for size in (1, 2, 7, 16, 31, 64, 564):
        assert torch.equal(frame_energy(drive, chunk_size=size), expected), size
    assert torch.equal(frame_energy(drive[[2, 0, 3, 1]]), expected[[2, 0, 3, 1]])
    torch.testing.assert_close(frame_energy(drive[:1]), expected[:1])


def test_last_sample_has_no_immediate_effect_and_gradient_crosses_a_split():
    drive = torch.tensor([[0.25, 0.0], [0.0, -0.5]], requires_grad=True)
    first_only = frame_energy(drive[:, :1])
    assert not torch.count_nonzero(first_only)
    assert not torch.count_nonzero(torch.autograd.grad(first_only.sum(), drive)[0])
    energies = frame_energy(drive, chunk_size=1)
    assert not torch.count_nonzero(energies[1])
    (gradient,) = torch.autograd.grad(energies[0, 0, 63], drive)
    # For an isolated first drive s, two samples give E = (s g w)^2.
    assert gradient[0, 0].item() == pytest.approx(0.5 * (10.62498474 * 0.9784405231) ** 2)
    assert gradient[0, 1] == 0
    assert not torch.count_nonzero(gradient[1])


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_chunk_size(size):
    with pytest.raises(ValueError, match="chunk_size"):
        frame_energy(torch.zeros(1, 2), chunk_size=size)
