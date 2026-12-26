"""Exercise the automatic forward path against independent lanes and the eager stages."""

import os

import pytest
import torch
from test_cuda import _DeviceWatch

from torchzimtohrli._api import _score
from torchzimtohrli._perceptual import scale_fingerprint
from torchzimtohrli.functional import zimtohrli

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def _pair(samples):
    # Distinct lanes and a strided time axis, including the final FIR lookahead.
    data = torch.rand((2, 2, samples, 2), generator=torch.Generator().manual_seed(93))
    data = data - 0.5
    data[0, 1, -1] = torch.tensor([1.0, -1.0])
    return data[..., 0], data[..., 1]


def _close(actual, expected):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_backend_requires_explicit_supported_execution():
    preds, target = _pair(33)
    with pytest.raises(TypeError, match="backend"):
        zimtohrli(preds, target, backend=True)
    with pytest.raises(ValueError, match="backend"):
        zimtohrli(preds, target, backend="invalid")
    with pytest.raises(ValueError, match="CUDA waveforms"):
        zimtohrli(preds, target, backend="cuda_fused")
    with pytest.raises(ValueError, match="complete waveforms"):
        _score(target, preds, backend="cuda_fused", chunk_size=1)
    values = zimtohrli(preds.requires_grad_(), target)
    _close(values, zimtohrli(preds, target, backend="torch"))
    (gradient,) = torch.autograd.grad(values.sum(), preds)
    assert torch.isfinite(gradient).all() and gradient.ne(0).any()


@cuda
def test_no_silent_gradient_loss():
    preds, target = (x.cuda() for x in _pair(33))
    with pytest.raises(RuntimeError, match="gradients"):
        zimtohrli(preds.requires_grad_(), target, backend="cuda_fused")
    with torch.no_grad(), torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(target, torch.ones_like(target))
        with pytest.raises(RuntimeError, match="tangent"):
            zimtohrli(preds, dual, backend="cuda_fused")


@cuda
@torch.no_grad()
@pytest.mark.parametrize("samples", [1, 31, 32, 563, 564, 565, 1128, 1137, 4096])
def test_frontend_boundaries_and_selected_paths(samples):
    preds, target = (x.cuda() for x in _pair(samples))
    expected, eager = _score(target, preds, backend="torch", diagnostics=True)
    actual, fused = _score(target, preds, backend="cuda_fused", diagnostics=True)
    _compare_traces(fused, eager)
    _close(actual, expected)


def _compare_traces(fused, eager):
    from torchzimtohrli._alignment import align

    _close(fused.drive, eager.drive)
    _close(fused.energy, eager.energy)
    _close(fused.scaled_reference, eager.scaled_reference)
    _close(fused.scaled_estimate, eager.scaled_estimate)
    a = scale_fingerprint(fused.reference, fused.estimate)
    b = scale_fingerprint(eager.reference, eager.estimate)
    assert torch.equal(a.indices, b.indices)
    assert torch.equal(a.branch, b.branch)
    # Isolate the walk from any difference between the two front ends.
    paths, lengths = align(fused.scaled_reference, fused.scaled_estimate)
    assert torch.equal(fused.paths, paths) and torch.equal(fused.lengths, lengths)
    assert torch.equal(fused.lengths, eager.lengths)
    for lane, length in enumerate(eager.lengths.tolist()):
        assert torch.equal(fused.paths[lane, :length], eager.paths[lane, :length])


@cuda
@torch.no_grad()
def test_public_stream_permutation_duplicates_and_scalar_cpu():
    preds, target = _pair(1137)
    expected = torch.stack([zimtohrli(p, t) for p, t in zip(preds, target, strict=True)])
    order = [1, 0, 1]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        packed = torch.stack((preds, target), -1)[order].cuda()
        p, t = packed[..., 0], packed[..., 1]
        assert not p.is_contiguous()
        batch = zimtohrli(p, t, backend="cuda_fused")
        assert batch.is_cuda and batch.shape == (3, 2)
        _close(batch.cpu(), expected[order])
        for i in range(len(order)):
            _close(zimtohrli(p[i], t[i], backend="cuda_fused"), batch[i])
        # A gain change in one lane must be observable and confined to it.
        p[0, 0].zero_()
        changed = zimtohrli(p, t, backend="cuda_fused")
        assert (changed[0, 0] - batch[0, 0]).abs() > 1e-4
        _close(changed.flatten()[1:], batch.flatten()[1:])


@cuda
def test_automatic_dispatch_preserves_gradients_and_explicit_controls(monkeypatch):
    from torchzimtohrli import _alignment, _cuda_fused

    original = _cuda_fused.frontend
    walk = _alignment._cuda_walk
    calls = []
    grids = []

    def observe(pcm):
        calls.append(pcm.shape)
        return original(pcm)

    def observe_walk(local):
        grids.append(local.shape)
        return walk(local)

    monkeypatch.setattr(_cuda_fused, "frontend", observe)
    monkeypatch.setattr(_alignment, "_cuda_walk", observe_walk)
    preds, target = (x[0].cuda() for x in _pair(4096))
    # Only the partial eighth frame differs on the right, beyond FIR lookahead.
    target[1].zero_()
    preds[1].zero_()
    preds[1, 7 * 564 + 32:] = 0.5
    baseline = zimtohrli(preds, target, backend="torch")
    zimtohrli(preds[..., :-1], target[..., :-1])
    assert not calls and not grids
    # This call must use the fused front end. The device monitor catches
    # host tensors and counts the four validation reads and final check.
    before = preds.clone(), target.clone()
    with _DeviceWatch(preds.device) as watch:
        observed = zimtohrli(preds, target)
    assert calls == [(4, 4096)] and grids == [(2, 8, 8)]
    assert watch.scalar_reads <= 5 and observed.device == preds.device
    assert torch.equal(preds, before[0]) and torch.equal(target, before[1])
    assert observed[1] > 0
    _close(observed, baseline)
    with torch.inference_mode():
        _close(zimtohrli(preds, target), baseline)
    assert len(calls) == len(grids) == 2
    # Inspect the gradient-bearing score before any reduction or update.
    tracked = zimtohrli(preds.requires_grad_(), target)
    assert tracked.requires_grad and len(calls) == len(grids) == 3
    _close(tracked, baseline)
    monkeypatch.setattr(_cuda_fused, "available", lambda device: False)
    with torch.no_grad():
        _close(zimtohrli(preds, target), baseline)
    assert len(calls) == len(grids) == 3


@cuda
@torch.no_grad()
def test_complete_long_clip_keeps_the_partial_final_frame():
    target = torch.zeros(816_000, device="cuda")
    preds = target.clone()
    # There are 456 samples in the final block. Start far enough into
    # that block that even the FIR lookahead leaves all full frames silent.
    first = preds.numel() - preds.numel() % 564
    preds[first + 32:] = 0.5
    a, b = target[None, None], preds[None, None]
    _, trace = _score(a, b, diagnostics=True, backend="cuda_fused")
    assert trace.energy.shape == (2, first // 564 + 1, 128)
    assert trace.energy[:, :-1].count_nonzero() == 0
    # The reference stays silent through the final partial frame.
    assert trace.energy[0].count_nonzero() == 0
    assert trace.energy[1, -1].amax() > 0
    # Replay the same tail-only operands through the eager CPU stages.
    _, eager = _score(a.cpu(), b.cpu(), diagnostics=True, backend="torch")
    _close(trace.energy.cpu(), eager.energy)
    _close(trace.distances.cpu(), eager.distances)
    changed = zimtohrli(preds, target)
    assert changed.isfinite() and changed > 0
    dropped = zimtohrli(preds[:first], target[:first])
    _close(dropped, torch.zeros_like(changed))
    _close(zimtohrli(preds, target), changed)


@cuda
@torch.no_grad()
def test_missing_overlap_changes_the_tail_and_restoration_recovers(monkeypatch):
    from torchzimtohrli import _cuda_fused, _filterbank

    pcm = torch.zeros((2, 565), device="cuda")
    pcm[:, 510] = 1.0
    drive, expected = _cuda_fused.frontend(pcm)
    coeff = _filterbank._coefficients(pcm.device)
    broken = coeff._replace(complement=torch.zeros_like(coeff.complement))
    with monkeypatch.context() as patch:
        patch.setattr(_filterbank, "_coefficients", lambda device: broken)
        same_drive, observed = _cuda_fused.frontend(pcm)
    _close(same_drive, drive)
    _close(observed[:, 0], expected[:, 0])
    with pytest.raises(AssertionError):
        _close(observed[:, 1], expected[:, 1])
    _close(_cuda_fused.frontend(pcm)[1], expected)


@cuda
@torch.no_grad()
def test_cuda_fused_energy_matches_cpu_bit_exact_and_catches_a_window_exp_step(monkeypatch):
    from test_filterbank import nudged_window_exp
    from torchzimtohrli import _cuda_fused, _filterbank
    from torchzimtohrli._resonator import drive as cpu_drive

    t = torch.arange(4097, dtype=torch.float32)
    a = ((-1.0) ** t) * torch.exp(-t / 600.0) * 0.5
    a[1284] = 0.9
    b = a.clone()
    b[2000:] += 1e-4 * torch.sin(t[2000:] * 0.3)
    pcm = torch.stack((a, b))
    expected_drive = cpu_drive(pcm)
    expected_energy = _filterbank.frame_energy(expected_drive)

    observed_drive, observed_energy = _cuda_fused.frontend(pcm.cuda())
    assert torch.equal(observed_drive.cpu().view(torch.int32), expected_drive.view(torch.int32))
    assert torch.equal(observed_energy.cpu().view(torch.int32), expected_energy.view(torch.int32))

    # Planted negative control: a one-step error in the window exponential breaks
    # bit-exact CPU parity in _cuda_fused.frontend energy, and restoring recovers it.
    with monkeypatch.context() as patch:
        patch.setattr(_filterbank, "_exp_f32", nudged_window_exp)
        drifted_drive, drifted_energy = _cuda_fused.frontend(pcm.cuda())
    assert torch.equal(drifted_drive.cpu().view(torch.int32), expected_drive.view(torch.int32))
    assert not torch.equal(drifted_energy.cpu().view(torch.int32), expected_energy.view(torch.int32))

    restored_drive, restored_energy = _cuda_fused.frontend(pcm.cuda())
    assert torch.equal(restored_drive.cpu().view(torch.int32), expected_drive.view(torch.int32))
    assert torch.equal(restored_energy.cpu().view(torch.int32), expected_energy.view(torch.int32))


@cuda
@pytest.mark.skipif(
    os.environ.get("TORCHZIMTOHRLI_FULL_CUDA") != "1",
    reason="set TORCHZIMTOHRLI_FULL_CUDA=1 for the full eight-second comparison",
)
@pytest.mark.parametrize("batch", [16, 32])
@torch.no_grad()
def test_full_cuda_batch_against_eager_and_permuted_public_call(batch):
    from benchmarks.measure import inputs

    # The first disjoint timed batch, skipping the warm-up inputs.
    target, preds, _ = inputs(2 * batch, 2, 384_000)
    p, t = (torch.from_numpy(x[batch:]).cuda() for x in (preds, target))
    expected, eager = _score(t, p, backend="torch", diagnostics=True)
    actual, fused = _score(t, p, backend="cuda_fused", diagnostics=True)
    _compare_traces(fused, eager)
    _close(actual, expected)
    order = (5 * torch.arange(batch, device=p.device) + 1) % batch
    _close(zimtohrli(p[order], t[order]), expected[order])
