"""Gradients of long clips: correct through the adjoints, refused elsewhere.

Tracks https://github.com/turian/torchzimtohrli/issues/8. The hand-derived
adjoints accept 960,000 primal samples. Derivatives that PyTorch records
operation by operation stop at 16,384.
"""

import pytest
import torch
import torch.utils.checkpoint

from torchzimtohrli import _filterbank, _perceptual, _resonator, zimtohrli
from torchzimtohrli._api import _diagnose, distance, distance_batch
from torchzimtohrli._nsim import nsim
from tools.probe_gradients import seeded_signs, waveform_pair

RATE = 48_000


def signals(samples, lanes):
    """Unequal noisy pairs, so no scaling peak or alignment cost is tied."""
    generator = torch.Generator().manual_seed(8)
    reference = 0.3 * torch.randn(lanes, samples, generator=generator).clamp(-3, 3)
    noise = torch.randn(lanes, samples, generator=generator).clamp(-3, 3)
    return reference, 0.7 * reference + 0.05 * noise


def replay64(reference, estimate, paths, lengths):
    """Binary64 [lanes] distances on fixed alignment paths, with scaling winners.

    We repeat the perceptual and scaling steps because the public ones round
    their results to float32, which would turn finite differences into steps.
    """
    pcm = torch.cat((reference, estimate))
    drive = _resonator._run(
        (pcm[:, start : start + 2048] for start in range(0, pcm.shape[1], 2048)), pcm, None
    )
    coeff = _filterbank._coefficients(pcm.device)
    energy = _filterbank._run(
        drive, _filterbank._Coefficients(*(c.double() for c in coeff)), _filterbank._BLOCK
    )
    allocated = _perceptual.spectrogram_steps(reference.shape[1])
    noise = torch.tensor(_perceptual._NOISE, dtype=torch.float64)
    gain = torch.tensor(_perceptual._GAIN, dtype=torch.float64)
    bins = (energy[:, :allocated] + noise).log() * gain
    bins = torch.nn.functional.pad(bins, (0, 0, 0, allocated - bins.shape[1]))
    a, b = bins.chunk(2)
    maxima, winners = _perceptual._maxima(a, b)
    first, second = maxima.unbind(1)
    mid = 0.5 * (_perceptual._DOWN + _perceptual._UP)
    scaled = []
    for spectrum, own, other in ((a, first, second), (b, second, first)):
        power = torch.full_like(own, mid)
        power[own > other] = _perceptual._DOWN
        power[own < other] = _perceptual._UP
        scaled.append(spectrum * torch.pow(other / own, power)[:, None, None])
    return 1 - nsim(*scaled, paths, lengths), winners


def check_long_gradient(samples, lanes):
    """Compare the public float32 gradient with binary64 finite differences.

    Return the slopes and the gradient.
    """
    reference, estimate = signals(samples, lanes)
    with torch.no_grad():
        trace = _diagnose(reference[:, None], estimate[:, None])
    paths, lengths = trace.paths, trace.lengths
    x = estimate.clone().requires_grad_()
    zimtohrli(x, reference).sum().backward()
    gradient = x.grad.double()

    reference, estimate = reference.double(), estimate.double()
    generator = torch.Generator().manual_seed(9)
    signs = torch.randint(0, 2, estimate.shape, generator=generator).double() * 2 - 1
    rows = []
    # One direction follows the gradient and one ignores it.
    for direction in (gradient / gradient.abs().amax(), signs):
        projected = float((gradient * direction).sum())
        for step in (1e-6, 5e-7):
            with torch.no_grad():
                up, up_winners = replay64(reference, estimate + step * direction, paths, lengths)
                down, down_winners = replay64(reference, estimate - step * direction, paths, lengths)
            assert torch.equal(up_winners, down_winners), "a scaling maximum moved"
            rows.append((float((up - down).sum()) / (2 * step), projected))
    return rows, x.grad


def test_one_second_backward_matches_binary64_differences():
    # One second, mono. About three times the longest length the tests reach otherwise.
    rows, gradient = check_long_gradient(RATE, 1)
    assert torch.isfinite(gradient).all()
    # Every tenth of the clip receives a gradient.
    assert (gradient.reshape(10, -1).abs().amax(1) > 0).all()
    for measured, projected in rows:
        assert abs(projected) > 0
        assert measured == pytest.approx(projected, rel=2e-3)

    # Negative control: drop the gradient of the second half of the clip.
    half = gradient.clone()
    half[:, RATE // 2 :] = 0
    measured, projected = rows[0]
    wrong = float((half.double() * gradient.double()).sum() / gradient.abs().amax())
    assert measured != pytest.approx(wrong, rel=2e-3)
    assert projected != pytest.approx(wrong, rel=2e-3)


def test_unresolved_float32_probes_agree_in_binary64():
    # tools/probe_gradients.py cannot resolve these two directions from float32 scores.
    reference, estimate = waveform_pair(1137)
    x = estimate.clone().requires_grad_()
    zimtohrli(x, reference).backward()
    with torch.no_grad():
        trace = _diagnose(reference[None, None], estimate[None, None])
    signs = torch.tensor(seeded_signs(1137), dtype=torch.float64)
    for direction in (signs, estimate.double() / estimate.abs().amax()):
        step = 1e-6
        with torch.no_grad():
            (up, up_winners), (down, down_winners) = (
                replay64(reference[None].double(), (estimate + sign * step * direction)[None],
                         trace.paths, trace.lengths)
                for sign in (1, -1)
            )
        assert torch.equal(up_winners, down_winners)
        measured = float((up - down).sum()) / (2 * step)
        projected = float(x.grad.double() @ direction)
        assert measured == pytest.approx(projected, rel=1e-4)
        # Negative control: drop the gradient of the second half.
        assert measured != pytest.approx(float(x.grad[:568].double() @ direction[:568]), rel=1e-2)


@pytest.mark.parametrize(
    "shape,samples", [((), 960_001), ((2,), 480_001), ((4, 2), 120_001)], ids=["mono", "stereo", "batch"]
)
def test_clips_above_the_ceiling_are_refused_not_silently_scored(shape, samples):
    zero = torch.zeros(())
    target = zero.expand(*shape, samples)
    preds = target.clone().requires_grad_()
    channel_dim = -2 if shape else None
    calls = [lambda: zimtohrli(preds, target, channel_dim=channel_dim)]
    if len(shape) == 2:
        calls.append(lambda: distance_batch(target, preds))
    else:
        calls.append(lambda: distance(target, preds))
    for call in calls:
        with pytest.raises(ValueError, match=r"autograd requires B\*C\*T <= 960000|at most 816000 samples"):
            call()


def _offloaded(score, e):
    with torch.autograd.graph.save_on_cpu():
        return score(e)


def test_long_recorded_derivatives_are_refused():
    # Zeros keep the only scored call cheap; each refusal comes before recording.
    samples = 16_385
    target, tangent = torch.zeros(samples), torch.ones(samples)
    preds = target.clone().requires_grad_()
    score = lambda e: zimtohrli(e, target)  # noqa: E731
    keep = lambda f: lambda e: torch.utils.checkpoint.checkpoint(f, e, use_reentrant=False)  # noqa: E731
    calls = {
        "nested checkpoints": lambda: keep(keep(score))(preds),
        "save_on_cpu": lambda: _offloaded(score, preds),
        "torch.func": lambda: torch.func.grad(score)(target),
        "forward mode": lambda: torch.func.jvp(score, (target,), (tangent,)),
        # The forward pass cannot know about create_graph, so backward refuses.
        "create_graph": lambda: torch.autograd.grad(score(preds), preds, create_graph=True),
    }
    if torch.__version__ < "2.12":
        calls["checkpoint"] = lambda: keep(score)(preds)
    for call in calls.values():
        with pytest.raises(ValueError, match=r"autograd requires B\*C\*T <= 16384 when PyTorch"):
            call()
    assert preds.grad is None


@pytest.mark.parametrize("reentrant", [True, False])
def test_checkpoint_matches_the_ordinary_long_gradient(reentrant):
    # The adjoints serve both kinds. A reentrant one replays the clip without hooks.
    if not reentrant and torch.__version__ < "2.12":
        pytest.skip("this PyTorch keeps the recorded graph")
    reference, estimate = signals(16_385, 1)
    gradients = []
    for score in (
        lambda x: zimtohrli(x, reference),
        lambda x: torch.utils.checkpoint.checkpoint(
            lambda e: zimtohrli(e, reference), x, use_reentrant=reentrant
        ),
    ):
        x = estimate.clone().requires_grad_()
        score(x).sum().backward()
        gradients.append(x.grad)
    assert gradients[0].any() and torch.equal(*gradients)
