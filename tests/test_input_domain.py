"""Unusual tensor kinds at the boundary, and totality on the valid domain."""

import importlib.util
import math
import warnings

import numpy as np
import pytest
import torch

from torchzimtohrli._api import distance, distance_batch
from torchzimtohrli.functional import zimtohrli

_HOP = 564  # Samples per emitted frame in the filterbank.
_ONE_BELOW = float(np.nextafter(np.float32(1), np.float32(0)))
_SUBNORMAL = 2.0**-149


def _seeded(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    return torch.rand(shape, generator=torch.Generator().manual_seed(seed)) * 2 - 1


REFERENCE = _seeded((2, 300), 11)
ESTIMATE = (0.7 * REFERENCE + 0.05 * _seeded((2, 300), 12)).clamp(-1, 1)

# Each entry is (reference, estimate) for the reference-first helpers.
CALLS = {
    "distance": lambda r, e: distance(r, e, reduction="none"),
    "distance_batch": lambda r, e: distance_batch(r[None], e[None], reduction="none")[0],
    "functional": lambda r, e: zimtohrli(e, r),
}


def _words(values: torch.Tensor) -> list[int]:
    return values.detach().contiguous().view(torch.int32).flatten().tolist()


def _fresh(values: torch.Tensor) -> torch.Tensor:
    """A contiguous float32 copy that shares nothing with the input."""
    return torch.tensor(np.array(values.detach().resolve_neg().tolist(), dtype=np.float32))


def _readonly(values: torch.Tensor) -> torch.Tensor:
    array = values.numpy().copy()
    array.setflags(write=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # Torch warns on read-only arrays.
        return torch.from_numpy(array)


def _kinds() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    joined = torch.cat((REFERENCE, ESTIMATE), dim=1)
    overlapping = torch.as_strided(_seeded((310,), 13), (2, 300), (5, 1))

    class Waveform(torch.Tensor):
        pass

    return {
        "transposed": (REFERENCE.T.contiguous().T, ESTIMATE.T.contiguous().T),
        # Torch has no negative strides, so flip copies. We use an offset,
        # interleaved column view of a time-major buffer instead.
        "interleaved-offset-columns": (
            torch.cat((ESTIMATE.T, REFERENCE.T), dim=1)[:, 2:4].T,
            torch.cat((REFERENCE.T, ESTIMATE.T), dim=1)[:, 2:4].T,
        ),
        "expanded-stride-0": (REFERENCE[:1].expand(2, -1), ESTIMATE),
        "same-object": (REFERENCE, REFERENCE),
        "partial-overlap": (joined[:, :300], joined[:, 7:307]),
        "as-strided-overlap": (overlapping, overlapping.flip(0)),
        "parameter-estimate": (REFERENCE, torch.nn.Parameter(ESTIMATE.clone())),
        "reference-requires-grad": (REFERENCE.clone().requires_grad_(), ESTIMATE),
        "nonleaf-estimate": (REFERENCE, ESTIMATE.clone().requires_grad_() * 1.0),
        "subclass": (REFERENCE.as_subclass(Waveform), ESTIMATE.as_subclass(Waveform)),
        "neg-bit-view": (REFERENCE, torch._neg_view(ESTIMATE)),
        "readonly-numpy": (_readonly(REFERENCE), _readonly(ESTIMATE)),
        "shared-memory": (REFERENCE.clone().share_memory_(), ESTIMATE.clone().share_memory_()),
    }


KINDS = _kinds()


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("kind", KINDS)
def test_unusual_kind_matches_a_contiguous_copy_and_is_not_mutated(kind, call):
    reference, estimate = KINDS[kind]
    before = [_words(_fresh(x)) for x in (reference, estimate)]
    expected = CALLS[call](_fresh(reference), _fresh(estimate))
    actual = CALLS[call](reference, estimate)
    assert _words(actual) == _words(expected)
    assert [_words(_fresh(x)) for x in (reference, estimate)] == before


def _rejected_kinds() -> dict[str, torch.Tensor]:
    from torch.masked import masked_tensor

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # Prototype and deprecation notices.
        masked = masked_tensor(ESTIMATE.clone(), torch.ones_like(ESTIMATE, dtype=torch.bool))
        quantized = torch.quantize_per_tensor(ESTIMATE, 1 / 128, 0, torch.qint8)
    return {
        "complex": ESTIMATE.to(torch.complex64),
        "quantized": quantized,
        "sparse": ESTIMATE.to_sparse(),
        "masked": masked,
        "bool": ESTIMATE > 0,
        "int64": (ESTIMATE * 100).long(),
    }


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("kind", list(_rejected_kinds()))
def test_unsupported_kind_raises_type_error_in_validation(kind, call):
    estimate = _rejected_kinds()[kind]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        # A MaskedTensor fails inside Torch dispatch during sample validation,
        # with wording that belongs to Torch. We require our validator's frame instead.
        message = None if kind == "masked" else "dense strided tensor|dtype torch.float32"
        with pytest.raises(TypeError, match=message) as error:
            CALLS[call](REFERENCE, estimate)
    # The other kinds may be rejected before `_inputs.py`: a sparse estimate
    # fails in the functional API's lane preparation.
    if kind == "masked":
        assert any(entry.name == "_check_samples" for entry in error.traceback)


@pytest.mark.parametrize(
    "rate", [np.int64(48_000), np.int32(48_000), 48_000.0, np.float64(48_000), torch.tensor(48_000)]
)
def test_integer_like_rates_are_type_errors(rate):
    # The contract asks for a Python int. We pin the rejection of look-alikes.
    with pytest.raises(TypeError, match="sample_rate must be an integer"):
        distance(REFERENCE, ESTIMATE, sample_rate=rate)
    with pytest.raises(TypeError, match="fs must be an integer"):
        zimtohrli(ESTIMATE, REFERENCE, rate)
    if importlib.util.find_spec("torchmetrics") is not None:
        from torchzimtohrli import Zimtohrli

        with pytest.raises(TypeError, match="fs must be an integer"):
            Zimtohrli(fs=rate)


def _families(samples: int, seed: int) -> dict[str, torch.Tensor]:
    """Valid mono waveforms, including silence variants and clamp edges."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(samples, dtype=torch.float32)
    alternating = torch.where(t.long() % 2 == 0, 1.0, -1.0)
    family = {
        "zero": torch.zeros(samples),
        "negative-zero": torch.full((samples,), -0.0),
        "dc+1": torch.ones(samples),
        "dc-1": -torch.ones(samples),
        "nyquist-square": alternating,
        "below+1": torch.full((samples,), _ONE_BELOW),
        "above-1": torch.full((samples,), -_ONE_BELOW),
        "subnormal": torch.full((samples,), _SUBNORMAL),
        "subnormal-nyquist": _SUBNORMAL * alternating,
        "one-lsb": torch.full((samples,), 2.0**-15),
        "white": torch.rand(samples, generator=g) * 2 - 1,
        "clipped": (3 * torch.rand(samples, generator=g) - 1.5).clamp(-1, 1),
        "chirp": torch.sin(math.pi * (40 + 19_980 * t / samples) * t / 48_000),
        "am-19k": 0.9 * torch.sin(2 * math.pi * 19_000 * t / 48_000)
        * torch.sin(2 * math.pi * 7 * t / 48_000),
    }
    sparse = torch.zeros(samples)
    sparse[torch.randint(0, samples, (max(1, samples // 128),), generator=g)] = 1.0
    family["sparse"] = sparse
    for position in sorted({0, samples // 2, samples - 1}):
        for sign in (1.0, -1.0):
            impulse = torch.zeros(samples)
            impulse[position] = sign
            family[f"impulse{sign:+.0f}@{position}"] = impulse
    return family


# Short lengths, the lookahead edge and each of the first frame boundaries.
LENGTHS = [1, 2, 3, 31, 32, 33, 64, 563, 564, 565, 1127, 1128, 1129]


@pytest.mark.parametrize("samples", LENGTHS)
def test_valid_families_are_finite_in_range_and_zero_on_identity(samples):
    family = _families(samples, seed=samples)
    names = list(family)
    reference = torch.stack(list(family.values()))[:, None]
    # Every family against itself, against silence and against its neighbor.
    estimates = {
        "identity": reference.clone(),
        "silence": torch.zeros_like(reference),
        "neighbor": reference.roll(1, dims=0),
    }
    for relation, estimate in estimates.items():
        scores = distance_batch(reference, estimate, reduction="none")[:, 0]
        finite = torch.isfinite(scores) & (scores >= 0) & (scores <= 1)
        bad = [(names[i], scores[i].item()) for i in (~finite).nonzero().flatten()]
        assert not bad, f"{relation}: {bad}"
        if relation == "identity":
            assert scores.tolist() == [0.0] * len(names)


def test_every_length_through_the_lookahead_and_beyond():
    # LENGTHS covers frame boundaries. Here we cover every length from 1 to 40.
    for samples in range(1, 41):
        reference = torch.stack(list(_families(samples, seed=samples).values()))[:, None]
        assert distance_batch(reference, reference.clone()).eq(0).all(), samples
        scores = distance_batch(reference, reference.roll(1, dims=0))
        assert (torch.isfinite(scores) & (scores >= 0) & (scores <= 1)).all(), samples


def test_impulse_at_64_of_564_offsets_within_a_frame():
    # 64 offsets spread over one hop, in the second frame of a 1,200-sample clip.
    offsets = torch.linspace(_HOP, 2 * _HOP - 1, 64).round().long()
    reference = torch.zeros(64, 1, 1200)
    reference[torch.arange(64), 0, offsets] = 1.0
    for estimate in (reference.clone(), -reference, torch.zeros_like(reference)):
        scores = distance_batch(reference, estimate, reduction="none")
        assert torch.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all()
    assert distance_batch(reference, reference.clone()).eq(0).all()


@pytest.mark.parametrize("samples", [1, 33, 565])
def test_finite_distance_has_a_finite_estimate_gradient(samples):
    family = _families(samples, seed=1000 + samples)
    waves = torch.stack(list(family.values()))
    names = list(family)
    pairs = [(i, j) for i in range(len(names)) for j in (i, 0, 4, 10)]  # self, zero, square, white
    lanes = min(64, 16_384 // samples)
    for start in range(0, len(pairs), lanes):
        chunk = pairs[start : start + lanes]
        reference = waves[[i for i, _ in chunk]][:, None]
        estimate = waves[[j for _, j in chunk]][:, None].clone().requires_grad_()
        for reduction in ("none", "rms"):
            estimate.grad = None
            scores = distance_batch(reference, estimate, reduction=reduction)
            assert torch.isfinite(scores).all()
            scores.sum().backward()
            bad = ~torch.isfinite(estimate.grad).all(dim=-1)[:, 0]
            witnesses = [(names[chunk[k][0]], names[chunk[k][1]]) for k in bad.nonzero().flatten()]
            assert not witnesses, f"{reduction}: {witnesses}"


def test_one_silent_channel_has_finite_gradients_for_each_reduction():
    noise = _seeded((2, 600), 21)
    reference = torch.stack((noise[0], torch.zeros(600)))
    for estimate in (torch.stack((noise[1], torch.zeros(600))), torch.zeros(2, 600), reference):
        for reduction in ("mean", "rms", "none"):
            leaf = estimate.clone().requires_grad_()
            distance(reference, leaf, reduction=reduction).sum().backward()
            assert torch.isfinite(leaf.grad).all(), reduction
