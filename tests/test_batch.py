"""Check that the public waveform scorer preserves example and channel identity."""

import json
import os
import sys

import pytest
import torch

from tools.probe_gradients import replay_settings, waveform_pair
from torchzimtohrli import _api, _filterbank, _resonator
from torchzimtohrli._api import distance, distance_batch
from torchzimtohrli._alignment import align
from torchzimtohrli._api import _diagnose
from torchzimtohrli._nsim import nsim
from torchzimtohrli._perceptual import scale_fingerprint
from torchzimtohrli.functional import zimtohrli


@pytest.fixture(params=["cpu", "cuda"])
def replay_device(request):
    if request.param == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable for the short batch and chunk controls")
    return torch.device("cuda", torch.cuda.current_device())


# Google static SSE2, https://github.com/turian/verifyzimtohrli/issues/216
# Both paths use the original A,B coordinates. D advances both, A or B just one.
@pytest.mark.parametrize(
    "case, samples, winners, peak, expected, paths",
    [
        (
            "short", 2287, [604, 604], 42.8996467590332,
            [0.001284182071685791, 0.0017243027687072754],
            ("DABBAB", "DBDAB"),
        ),
        (
            "first", 2820, [604, 604], 43.483951568603516,
            [0.0014246702194213867, 0.0019120573997497559],
            ("DABBAB", "DBDAB"),
        ),
        (
            "sparse", 5640, [604, 732], 45.9315299987793,
            [0.01363062858581543, 0.009583771228790283],
            ("DAABBBDDABAABA", "DBDDDDABAABA"),
        ),
        (
            "sync", 13536, [1884, 1884], 45.9315299987793,
            [0.020786285400390625, 0.027715086936950684],
            ("DAAAAAAAAAAAABBBBBBBBBBBBDABABABABABABABABA", "DBDDDDDDDDDDDADABABABABABABABABA"),
        ),
        (
            "train", 13536, [1884, 2012], 45.9315299987793,
            [0.02017199993133545, 0.027736544609069824],
            ("DAAAAAAAAAAAABBBBBBBBBBBBBDABABABABABABABAB", "DBDDDDDDDDDDDDDABABABABABABABAB"),
        ),
    ],
    ids=["short", "first", "sparse", "sync", "train"],
)
def test_equal_peaks_preserve_directional_tie(
    replay_device, case, samples, winners, peak, expected, paths
):
    wave = torch.zeros(2, samples, dtype=torch.float32)
    a, b = wave
    a[564] = b[1128] = 2**-21
    if case == "short":
        a.view(torch.int32)[2202] = 0x3ED96EF8
        b[2286] = 1
    elif case == "first":
        a[2202] = 0.5
        b.view(torch.int32)[2512] = 0x3F2C1860
    elif case == "sparse":
        a[2287] = a[3270] = b[2851] = 1
    else:
        a[7927] = b[7927 if case == "sync" else 8491] = 1
        a[15 * 564 + 31 :: 564] = 0.25

    wave = wave.to(replay_device)
    a, b = wave
    swapped = wave.flip(0)
    trace = _diagnose(wave[:, None], swapped[:, None])
    peaks = trace.reference.flatten(1).max(dim=1)
    assert peaks.indices.tolist() == winners
    assert peaks.values.tolist() == [peak] * 2
    assert torch.equal(trace.scaled_reference, trace.reference)
    assert torch.equal(trace.scaled_estimate, trace.estimate)
    # A wrong step can leave the reverse score unchanged.
    moves = {(1, 1): "D", (1, 0): "A", (0, 1): "B"}
    for lane, length in enumerate(trace.lengths.tolist()):
        path = trace.paths[lane, :length]
        if lane:
            path = path.flip(1)
        assert path[0].tolist() == [0, 0]
        assert "".join(moves[tuple(step)] for step in path.diff(dim=0).tolist()) == paths[lane]
    assert trace.distances.flatten().tolist() == expected
    assert [zimtohrli(b, a).item(), zimtohrli(a, b).item()] == expected
    assert zimtohrli(swapped, wave).tolist() == expected
    assert zimtohrli(wave, swapped).tolist() == expected[::-1]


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


def test_averaging_independent_crops_is_rejected_as_chunking():
    a, x = waveform_pair(1693)
    reference, estimate = a[None, None], x[None, None]
    whole = distance_batch(reference, estimate, reduction="none")

    def check(score):
        torch.testing.assert_close(score, whole, rtol=0, atol=_BATCH_ATOL)

    # Splitting the recurrence carries its state across the cut.
    check(_diagnose(reference, estimate, chunk_size=564).distances)

    # Scoring the same pieces independently restarts the filters, maxima and alignment.
    crops = list(zip(reference.split(564, -1), estimate.split(564, -1), strict=True))
    weighted = sum(
        r.shape[-1] * distance_batch(r, e, reduction="none") for r, e in crops
    ) / reference.shape[-1]
    with pytest.raises(AssertionError):
        check(weighted)


def test_stereo_batch_gradient_crosses_frame_cut(replay_device, monkeypatch):
    # Two distinct channels, each with one sample in the final partial frame.
    a, x = (v.to(replay_device) for v in waveform_pair(565))
    target = torch.stack((a, a.roll(7)))
    preds = torch.stack((x, x.roll(13) / 4)).requires_grad_()
    alone = zimtohrli(preds, target)
    (single,) = torch.autograd.grad(alone[1] - alone[0], preds)
    assert torch.isfinite(single).all() and (single[:, 0] != 0).all()

    # Independent copies in swapped, original and swapped channel order.
    # Read a different channel from each duplicate and ignore the middle pair.
    order = torch.tensor([[1, 0], [0, 1], [1, 0]], device=replay_device)
    reference = target[order]
    estimate = preds.detach()[order].requires_grad_()

    def gradient(scores):
        (g,) = torch.autograd.grad(scores[0, 0] - scores[2, 1], estimate)
        assert torch.isfinite(g).all()
        assert g.any(dim=-1).nonzero().tolist() == [[0, 0], [2, 1]]
        return g

    direct = distance_batch(reference, estimate, reduction="none")
    torch.testing.assert_close(direct, alone[order], rtol=0, atol=_BATCH_ATOL)
    public = gradient(direct)
    original_order = torch.stack((public[2, 1], public[0, 0]))
    torch.testing.assert_close(original_order, single)
    assert torch.equal(original_order[:, 0].sign(), single[:, 0].sign())

    def replay(size):
        trace = _diagnose(reference, estimate, chunk_size=size)
        assert trace.lengths.tolist() == [2] * 6
        assert trace.paths[:, :2].tolist() == [[[0, 0], [1, 1]]] * 6
        assert torch.equal(trace.distances, direct)
        return gradient(trace.distances)

    # The public filterbank already splits at 564 by default. Explicitly
    # run both recurrences with room for the entire physical input too.
    unsplit = replay(565)
    torch.testing.assert_close(unsplit, public)
    assert torch.equal(unsplit[..., 0].sign(), public[..., 0].sign())
    process = _filterbank._process

    def detach_last_overlap(chunk, state, coeff):
        if chunk.size(1) == 1:
            # At the cut, pending is now current. The last lane belongs to
            # estimate[2, 1]. Keep every accumulator and forward value intact.
            current = state.current
            assert state.offset == 0 and current.size(0) == 12
            state = state._replace(current=torch.cat((current[:-1], current[-1:].detach())))
        return process(chunk, state, coeff)

    with monkeypatch.context() as patch:
        patch.setattr(_filterbank, "_process", detach_last_overlap)
        # A detach is visible only to the recorded graph.
        patch.setattr(_resonator, "_plain_reverse", lambda *tensors: False)
        broken = replay(564)
    restored = replay(564)
    torch.testing.assert_close(restored, unsplit)
    assert torch.equal(restored[..., 0].sign(), unsplit[..., 0].sign())
    assert (broken != restored).any(dim=-1).nonzero().tolist() == [[2, 1]]
    first = (2, 1, 0)
    assert (broken[first] - unsplit[first]).abs() > (restored[first] - unsplit[first]).abs()


def test_stereo_batch_gradient_before_shared_reference_sum(replay_device, monkeypatch):
    a, x = (v.to(replay_device).requires_grad_() for v in waveform_pair(597))
    score = distance(a, x)
    da, dx = torch.autograd.grad(score, (a, x))
    for g in (da, dx):
        assert torch.isfinite(g).all() and g[:564].any() and g[564:].any()

    shared = torch.stack((a.roll(7), a)).detach().requires_grad_()
    pair = torch.stack((x.roll(13), x)).detach()
    estimates = torch.stack((pair, pair / 4))

    def read(order, scorer):
        # Inspect each expanded row before ExpandBackward sums into shared.
        target = shared.expand(2, -1, -1)
        preds = estimates[order].requires_grad_()
        scores = scorer(preds, target)
        row = order.index(0)
        selected = scores[row, 1]
        torch.testing.assert_close(selected, score, rtol=0, atol=_BATCH_ATOL)
        ref, pred, total = torch.autograd.grad(selected, (target, preds, shared))
        assert all(torch.isfinite(g).all() for g in (ref, pred, total))
        assert pred.any(dim=-1).nonzero().tolist() == [[row, 1]]
        assert torch.equal(total, ref.sum(0)) and not total[0].any()
        torch.testing.assert_close(pred[row, 1], dx)
        torch.testing.assert_close(total[1], da)
        return ref, pred, total, scores.detach()

    direct, _, _, scores = read([0, 1], zimtohrli)
    assert direct.any(dim=-1).nonzero().tolist() == [[0, 1]]

    def check_swap(fault, recovery):
        broken, *unchanged = fault
        restored, *repeated = recovery
        torch.testing.assert_close(unchanged, repeated, rtol=0, atol=0)
        assert torch.equal(repeated[-1], scores.flip(0))
        assert broken.any(dim=-1).nonzero().tolist() == [[0, 1]]
        assert restored.any(dim=-1).nonzero().tolist() == [[1, 1]]
        assert torch.equal(broken, restored.flip(0))
        torch.testing.assert_close(restored, direct.flip(0))

    def wrong_target(preds, target):
        # Reroute the public input before flattening. Differentiate with
        # respect to the original expanded rows, upstream of this flip.
        swapped = target.flip(0)
        assert torch.equal(swapped, target)
        return zimtohrli(preds, swapped)

    wrong = read([1, 0], wrong_target)
    check_swap(wrong, read([1, 0], zimtohrli))

    def chunked(preds, target):
        trace = _diagnose(target, preds, chunk_size=563)
        assert trace.lengths.tolist() == [2] * 4
        assert trace.paths[:, :2].tolist() == [[[0, 0], [1, 1]]] * 4
        return trace.distances

    scale = _api.scale_pair

    def wrong_owner(reference, estimate):
        # Substitute the other example's equal, unscaled reference frames.
        swapped = reference.roll(2, dims=0)
        assert torch.equal(swapped, reference)
        return scale(swapped, estimate)

    with monkeypatch.context() as patch:
        patch.setattr(_api, "scale_pair", wrong_owner)
        wrong = read([1, 0], chunked)
    check_swap(wrong, read([1, 0], chunked))


def _chunk_observations(trace):
    windows = {}
    replay = nsim(
        trace.scaled_reference, trace.scaled_estimate, trace.paths, trace.lengths,
        trace=windows,
    )
    assert torch.equal(replay, trace.similarity)
    return {
        "drive": trace.drive, "energy": trace.energy,
        "reference": trace.reference, "estimate": trace.estimate,
        "scaling": scale_fingerprint(trace.reference, trace.estimate)._asdict(),
        "scaled_reference": trace.scaled_reference, "scaled_estimate": trace.scaled_estimate,
        "paths": trace.paths, "lengths": trace.lengths, "windows": windows,
        "similarity": trace.similarity, "distances": trace.distances,
    }


@pytest.fixture
def chunk_report(replay_device):
    report = {
        "device": str(replay_device), "torch": torch.__version__,
        "settings": replay_settings(replay_device.type),
        "same_device_repeat": "UNMEASURED", "cross_device_error": "UNMEASURED",
        "verdict": "FAIL",
    }
    if replay_device.type == "cuda":
        report.update(gpu=torch.cuda.get_device_name(replay_device), cuda=torch.version.cuda)
    yield report
    print("\nCHUNK_REPLAY " + json.dumps(report, sort_keys=True), flush=True)


def _check_chunk_repeat(report, baseline, replay):
    original = report["settings"]
    repeat = report["repeat"] = {}

    def check(key):
        repeat[key] = replay_settings(original["device"])
        if repeat[key] != original:
            report.update(verdict="BLOCKED", same_device_repeat="BLOCKED")
            pytest.fail(f"same-device settings changed at {key}")

    report["same_device_repeat"] = "FAIL"
    check("settings")
    restored = replay()
    check("settings_after")
    torch.testing.assert_close(restored, baseline, rtol=0, atol=0)
    report["same_device_repeat"] = "PASS"


def _check_overlap_reset(x, y, monkeypatch, report):
    # At the first frame boundary, pending has just become current. Preserve
    # the phase and all three accumulators while losing only that overlap.
    process = _filterbank._process
    reset = False

    def drop_once(chunk, state, coeff):
        nonlocal reset
        frames, carry = process(chunk, state, coeff)
        if not reset:
            assert len(frames) == 1 and carry.offset == 0
            carry = carry._replace(current=torch.zeros_like(carry.current))
            reset = True
        return frames, carry

    size = report["repeat_chunk_size"]

    def replay():
        return _chunk_observations(_diagnose(x, y, chunk_size=size))

    baseline = replay()
    with monkeypatch.context() as fault:
        # The C loop does not call _process.
        fault.setattr(_filterbank, "loops_for", lambda tensor: None)
        fault.setattr(_filterbank, "_process", drop_once)
        broken = _diagnose(x, y, chunk_size=size)
    assert reset and torch.equal(broken.drive, baseline["drive"])
    changed = broken.energy != baseline["energy"]
    # Only the active reference and estimate lose energy in the second
    # frame. Both silent lanes and the single-sample flush must be intact.
    assert changed.any(dim=-1).nonzero().tolist() == [[0, 1], [2, 1]]
    first = tuple(changed.nonzero()[0].tolist())
    before, after = baseline["energy"][first].item(), broken.energy[first].item()
    report["reset"] = {"lane_frame_band": first, "intact": before, "dropped": after}
    assert 0 <= after < before

    _check_chunk_repeat(report, baseline, replay)
    return baseline


@torch.no_grad()
def test_chunk_sizes_preserve_decisions_and_windows(replay_device, monkeypatch, chunk_report):
    # Two complete frames and one final sample. The silent neighbor has an
    # exact three-way successor tie at (1, 1), unlike a two-frame grid.
    x = torch.zeros(2, 1, 1129, device=replay_device)
    x[0, 0, [31, 549, 564, 1128]] = x.new_tensor([0.5, -0.75, 1.0, -0.5])
    y = x.roll(13, -1) * 0.5
    capacity = x.size(-1) + 1
    repeat_size = 564
    sizes = (1, 2, 7, 16, 31, 64, repeat_size)
    chunk_report.update(
        shape=list(x.shape), single_chunk_capacity=capacity, split_sizes=sizes,
        repeat_chunk_size=repeat_size,
    )
    whole = _diagnose(x, y, chunk_size=capacity)
    assert whole.drive.shape == (4, 1129)
    assert whole.energy.shape == (4, 3, 128)
    assert whole.lengths[1] == 3
    assert whole.paths[1, :3].tolist() == [[0, 0], [1, 1], [2, 2]]
    assert torch.equal(whole.distances, distance_batch(x, y, reduction="none"))
    expected = _chunk_observations(whole)
    for size in sizes:
        if size == chunk_report["repeat_chunk_size"]:
            actual = _check_overlap_reset(x, y, monkeypatch, chunk_report)
        else:
            actual = _chunk_observations(_diagnose(x, y, chunk_size=size))
        torch.testing.assert_close(
            actual, expected, rtol=0, atol=0, msg=lambda error: f"chunk_size={size}\n{error}"
        )
    assert chunk_report["same_device_repeat"] == "PASS"
    chunk_report["verdict"] = "PASS"


@torch.no_grad()
def test_chunk_repeat_detects_settings_drift_after_scoring():
    # One sample beyond the lookahead. Only estimate lane 2 can see the
    # last sample in its first FIR window, even across the 31-sample split.
    x = torch.zeros(2, 2, 32)
    y = torch.zeros_like(x)
    y[1, 0, -1] = 1.0
    original = replay_settings("cpu")

    def replay():
        return _chunk_observations(_diagnose(x, y, chunk_size=31))

    baseline = replay()
    assert baseline["drive"][:, 0].nonzero().flatten().tolist() == [6]
    assert baseline["energy"].any(dim=(1, 2)).nonzero().flatten().tolist() == [6]
    scores = distance_batch(x, y, reduction="none")
    assert torch.equal(scores, baseline["distances"])
    assert (scores != scores[0, 0]).nonzero().tolist() == [[1, 0]]

    def drift_after_scoring():
        result = replay()
        torch.use_deterministic_algorithms(not original["deterministic_algorithms"])
        return result

    broken = {"settings": original}
    try:
        with pytest.raises(pytest.fail.Exception, match="settings_after"):
            _check_chunk_repeat(broken, baseline, drift_after_scoring)
        assert broken["same_device_repeat"] == broken["verdict"] == "BLOCKED"
        assert broken["repeat"]["settings"] == original != broken["repeat"]["settings_after"]
    finally:
        torch.use_deterministic_algorithms(
            original["deterministic_algorithms"], warn_only=original["deterministic_warn_only"]
        )
    restored = {"settings": original}
    _check_chunk_repeat(restored, baseline, replay)
    assert restored["same_device_repeat"] == "PASS"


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


def _checkpoint_inputs(channels, device, samples):
    # Interleave the inputs in storage so neither waveform view is contiguous.
    storage = torch.empty(14, channels, samples, 2, device=device, dtype=torch.float32)
    reference, estimate = storage.unbind(-1)
    t = torch.arange(samples, device=device)
    wave = ((2 * t) % 15 - 7).float() / 16
    reference.copy_(wave)
    if channels == 2:
        reference[:, 1].copy_(wave.roll(13))
    reference[0, 0].zero_()
    reference[-1, 0].zero_()
    gains = torch.arange(14, device=device, dtype=torch.float32) / 8
    estimate.copy_(reference * gains[:, None, None])
    # The last partial block has 480 samples. Leave 32 quiet samples so the
    # 31-sample lookahead cannot expose the burst to an earlier block.
    estimate[-1, 0, -448:] = 2 * wave[-448:]
    return storage


_BATCH_ATOL = 3e-7


def _require_visible_tail(scores):
    assert 0 <= scores[0, 0] <= 1e-6
    assert scores[13, 0] > scores[0, 0], "last partial block lost"


@torch.no_grad()
def _check_checkpoint_batch(channels, device, samples, report):
    report["stage"] = "batch"
    storage = _checkpoint_inputs(channels, device, samples)
    before = storage.clone()
    reference, estimate = storage.unbind(-1)
    assert reference.shape == estimate.shape == (14, channels, samples)
    assert not reference.is_contiguous() and not estimate.is_contiguous()
    scores = distance_batch(reference, estimate, reduction="none")
    assert scores.shape == (14, channels) and scores.device == device
    assert scores.dtype == torch.float32 and torch.isfinite(scores).all()
    report["channel_distances"] = scores.tolist()
    _require_visible_tail(scores)
    if channels == 2:
        assert scores[0, 1] > scores[0, 0], "asymmetric channels collapsed"

    report["stage"] = "permutation"
    # The functional API takes the prediction first. Undo the rotation
    # before comparing so a failure index names the original pair.
    rotated = zimtohrli(estimate.roll(1, 0), reference.roll(1, 0)).roll(-1, 0)
    assert rotated.shape == scores.shape and rotated.device == device
    assert torch.isfinite(rotated).all()
    report["permutation_max_abs"] = (rotated - scores).abs().amax().item()
    torch.testing.assert_close(rotated, scores, rtol=0, atol=_BATCH_ATOL)

    report["stage"] = "isolated-pair-13"
    isolated = distance(reference[13], estimate[13], reduction="none")
    assert isolated.device == device and isolated.shape == (channels,)
    assert torch.isfinite(isolated).all()
    report["isolated_max_abs"] = (isolated - scores[13]).abs().amax().item()
    torch.testing.assert_close(isolated, scores[13], rtol=0, atol=_BATCH_ATOL)
    assert torch.equal(storage.view(torch.int32), before.view(torch.int32))
    return storage, scores


@pytest.mark.parametrize("channels", [1, 2], ids=["mono", "stereo"])
@torch.no_grad()
def test_short_checkpoint_controls(channels, replay_device):
    storage, scores = _check_checkpoint_batch(channels, replay_device, 564 + 480, {})
    reference, estimate = storage.unbind(-1)
    lane = 13 * channels
    cut = _diagnose(reference[..., :-480], estimate[..., :-480], chunk_size=31)
    assert cut.drive.shape == (28 * channels, 564)
    assert cut.energy.shape == (28 * channels, 1, 128)
    assert cut.lengths[lane] == 1
    assert torch.equal(cut.estimate[lane], cut.reference[lane])
    assert cut.distances[13, 0] == cut.distances[0, 0]
    with pytest.raises(AssertionError, match="last partial block lost"):
        _require_visible_tail(cut.distances)

    restored = _diagnose(reference, estimate, chunk_size=31)
    assert restored.drive.shape == (28 * channels, 1044)
    assert restored.energy.shape == (28 * channels, 2, 128)
    assert torch.equal(restored.estimate[lane, :1], cut.estimate[lane])
    assert not torch.equal(restored.estimate[lane, 1], restored.reference[lane, 1])
    assert restored.lengths[lane] == 2
    _require_visible_tail(restored.distances)
    assert torch.equal(restored.distances, scores)


@pytest.mark.parametrize("channels", [1, 2], ids=["mono", "stereo"])
def test_checkpoint_batch(channels):
    """Opt in on a build worker. See docs/batch.md for the device selector."""
    requested = os.environ.get("TORCHZIMTOHRLI_FULL_BATCH")
    if requested is None:
        pytest.skip("full 14-pair regression requires TORCHZIMTOHRLI_FULL_BATCH=cpu or cuda")
    if requested not in ("cpu", "cuda"):
        pytest.fail("TORCHZIMTOHRLI_FULL_BATCH must be cpu or cuda")

    import resource

    report = {
        "check": "checkpoint-batch-v1", "device": requested, "torch": torch.__version__,
        "shape": [14, channels, 384_000], "sample_rate": 48_000,
        "cpu_dispatch": torch.backends.cpu.get_cpu_capability(),
        "threads": torch.get_num_threads(), "verdict": "FAIL", "stage": "device",
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "comparison_atol": _BATCH_ATOL, "isolated_pair": 13,
    }
    cuda = requested == "cuda"
    try:
        device = torch.device("cpu")
        if cuda:
            if not torch.cuda.is_available():
                report.update(verdict="BLOCKED", reason="CUDA unavailable")
                pytest.fail("BLOCKED because CUDA is unavailable for the requested full batch")
            device = torch.device("cuda", torch.cuda.current_device())
            report.update(
                device=str(device), gpu=torch.cuda.get_device_name(device),
                capability=torch.cuda.get_device_capability(device), cuda=torch.version.cuda,
            )
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        _check_checkpoint_batch(channels, device, 384_000, report)
        if cuda:
            torch.cuda.synchronize(device)
        report.update(verdict="PASS", stage="complete")
    finally:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["process_peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
        if "gpu" in report:
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        print("\nCHECKPOINT_BATCH " + json.dumps(report, sort_keys=True), flush=True)
