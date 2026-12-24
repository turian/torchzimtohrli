"""Chunked CUDA walk dispatch, boundary math, and exact lane-order controls."""

from unittest.mock import patch

import pytest
import torch

from benchmarks.cuda_walk import _expect_walks
from test_alignment import _prefix, _walk
from torchzimtohrli import _alignment, _api
from torchzimtohrli._api import distance_batch
from torchzimtohrli._alignment import align
from torchzimtohrli._nsim import nsim

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def _frames_for_samples(samples: int) -> int:
    return (samples + 563) // 564


def _assert_exact_alignment(expected_paths, expected_lengths, actual_paths, actual_lengths,
                            expected_scores=None, actual_scores=None):
    if not torch.equal(expected_lengths, actual_lengths):
        lane = (expected_lengths != actual_lengths).nonzero(as_tuple=False)[0].item()
        raise AssertionError(
            f"length mismatch at lane {lane}: "
            f"{expected_lengths[lane].item()} vs {actual_lengths[lane].item()}"
        )
    for lane, length in enumerate(expected_lengths.tolist()):
        exp_path = expected_paths[lane, :length]
        act_path = actual_paths[lane, :length]
        if not torch.equal(exp_path, act_path):
            step = (exp_path != act_path).any(dim=-1).nonzero(as_tuple=False)[0].item()
            raise AssertionError(
                f"path mismatch at lane {lane}, step {step}: "
                f"{exp_path[step].tolist()} vs {act_path[step].tolist()}"
            )
    if expected_scores is not None and actual_scores is not None:
        if not torch.equal(expected_scores, actual_scores):
            idx = tuple((expected_scores != actual_scores).nonzero(as_tuple=False)[0].tolist())
            raise AssertionError(
                f"score mismatch at {idx}: "
                f"{expected_scores[idx].item()} vs {actual_scores[idx].item()}"
            )


def _cpu_walk_stub(observed_shapes):
    """Emulate _cuda_walk on CPU binary64 grids while enforcing _fits_walk."""

    def fake_walk(local, *, audit=False):
        assert local.ndim == 3 and local.dtype == torch.float64
        lanes, rows, cols = local.shape
        assert _alignment._fits_walk(lanes, rows, cols), f"exceeded walk bounds: {local.shape}"
        assert local.numel() <= _alignment._MAX_GRID_CELLS
        observed_shapes.append((lanes, rows, cols))
        cap = _alignment._capacity(rows, cols)
        paths = local.new_zeros((lanes, cap, 2), dtype=torch.long)
        lengths = local.new_empty((lanes,), dtype=torch.long)
        for lane in range(lanes):
            costs = _prefix(local[lane].tolist())
            path = _walk(costs)
            lengths[lane] = len(path)
            paths[lane, : len(path)] = torch.tensor(path, dtype=torch.long, device=local.device)
        return paths, lengths, None

    return fake_walk


def _distinct_synthetic_frames():
    """Six distinct 128-bin lanes with varied paths, lengths, and near-ties."""
    frames = 6
    a = torch.zeros((6, frames, 128), dtype=torch.float32)
    b = torch.zeros_like(a)
    # Lane 0: exact three-way ties -> pure diagonal (length 6)
    # Lane 1: axial tie (prefers reference-only) -> length 7
    a[1, :4, 0] = torch.tensor([0.0, 0.0, 4.0, 0.0])
    b[1, :4, 0] = torch.tensor([0.0, 3.0, 1.0, 1.0])
    # Lane 2: near-tie broken by 1 ULP (prefers estimate-only) -> length 7
    a[2, :4, 0] = torch.tensor([0.0, 0.0, 4.0, 0.0])
    b[2, :4, 0] = torch.tensor([0.0, 3.0, 1.0 - 2**-24, 1.0])
    # Lane 3: moves two rows off the diagonal -> length 7
    a[3, :5, 0] = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0])
    b[3, :5, 0] = torch.tensor([0.0, 1.0, 2.0, 0.0, 0.0])
    # Lane 4: repeated reference frames across multiple bins -> distinct path/score
    a[4, :, 1] = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 2.0])
    b[4, :, 1] = torch.tensor([0.0, 0.0, 1.0, 2.0, 2.0, 2.0])
    # Lane 5: distinct multi-bin deterministic values
    gen = torch.Generator().manual_seed(199)
    a[5] = torch.rand((frames, 128), generator=gen)
    b[5] = torch.rand((frames, 128), generator=gen)
    return a, b


def test_sample_boundary_frame_math_and_walk_chunks(monkeypatch):
    # Exact boundary from issue #199: 580,356 vs 580,357 samples at 28 lanes.
    f_fit = _frames_for_samples(580_356)
    f_over = _frames_for_samples(580_357)
    assert f_fit == 1029 and f_over == 1030
    assert 28 * f_fit * f_fit == 29_647_548 <= _alignment._MAX_GRID_CELLS
    assert 28 * f_over * f_over == 29_705_200 > _alignment._MAX_GRID_CELLS

    assert _alignment._walk_chunks(28, f_fit) == (28,)
    assert _alignment._walk_chunks(28, f_over) == (14, 14)
    assert _alignment._walk_chunks(27, f_over) == (27,)

    # ODAQ 782,947 samples (1,389 frames) and max legal 816,000 samples (1,447 frames).
    f_odaq = _frames_for_samples(782_947)
    f_max = _frames_for_samples(816_000)
    assert f_odaq == 1389 and f_max == 1447
    assert _alignment._walk_chunks(28, f_odaq) == (14, 14)
    assert _alignment._walk_chunks(28, f_max) == (14, 14)
    assert _alignment._walk_chunks(14, f_max) == (14,)
    assert _alignment._walk_chunks(15, f_max) == (8, 7)

    # 29-lane boundary (#130): 681 frames (384,000 samples) fits; >681 falls back to rolling.
    assert _frames_for_samples(384_000) == 681
    assert _alignment._walk_chunks(29, 681) == (29,)
    assert _alignment._walk_chunks(64, 681) == (64,)
    assert _alignment._walk_chunks(28, 682) == (28,)
    assert _alignment._walk_chunks(29, 682) == ()
    assert _alignment._walk_chunks(29, f_over) == ()

    # Short batch control: 4 lanes x 48,000 samples -> 86 frames -> single launch.
    assert _frames_for_samples(48_000) == 86
    assert _alignment._walk_chunks(4, 86) == (4,)

    # Degenerate or out-of-range dimensions must fall back to rolling.
    for lanes, frames in [(0, 4), (-1, 4), (65, 4), (1, 1), (1, 0), (1, 1448), (28, 1448)]:
        assert _alignment._walk_chunks(lanes, frames) == ()

    # A single lane exceeding _MAX_GRID_CELLS must fall back to rolling.
    monkeypatch.setattr(_alignment, "_MAX_GRID_CELLS", 4 * 4 - 1)
    assert _alignment._walk_chunks(2, 4) == ()
    monkeypatch.setattr(_alignment, "_MAX_GRID_CELLS", 2 * 4 * 4 - 1)
    assert _alignment._walk_chunks(2, 4) == (1, 1)
    assert _alignment._walk_chunks(5, 4) == (1, 1, 1, 1, 1)


def test_walk_chunks_invariants_across_legal_shapes():
    for lanes in (1, 2, 4, 14, 15, 27, 28, 29, 32, 64):
        for frames in (2, 86, 681, 682, 1029, 1030, 1389, 1447):
            chunks = _alignment._walk_chunks(lanes, frames)
            if lanes > 28 and frames > _alignment._CHECKPOINT_FRAMES:
                assert chunks == ()
                continue
            max_lanes = _alignment._MAX_GRID_CELLS // (frames * frames)
            # Minimal: the previous count is too few, the chosen count is enough.
            assert (len(chunks) - 1) * max_lanes < lanes <= len(chunks) * max_lanes
            assert sum(chunks) == lanes
            assert max(chunks) - min(chunks) <= 1
            for size in chunks:
                assert _alignment._fits_walk(size, frames, frames)
                assert size * frames * frames <= _alignment._MAX_GRID_CELLS


def test_chunked_dispatch_distinct_reordered_singletons_and_swapped_control(monkeypatch):
    a, b = _distinct_synthetic_frames()
    lanes, frames, _ = a.shape
    expected_paths, expected_lengths = align(a, b)
    expected_scores = 1 - nsim(a, b, expected_paths, expected_lengths)

    # Confirm lanes are genuinely distinct so swaps cannot hide behind identical paths/scores.
    assert expected_paths[1, 2].tolist() != expected_paths[2, 2].tolist()
    assert expected_lengths[0].item() != expected_lengths[3].item()

    # Negative control: swapping lanes 1 and 2 must be rejected even with equal lengths.
    swapped_paths = expected_paths.clone()
    swapped_lengths = expected_lengths.clone()
    swapped_scores = expected_scores.clone()
    swapped_paths[[1, 2]] = swapped_paths[[2, 1]]
    swapped_lengths[[1, 2]] = swapped_lengths[[2, 1]]
    swapped_scores[[1, 2]] = swapped_scores[[2, 1]]
    assert torch.equal(swapped_lengths, expected_lengths)
    with pytest.raises(AssertionError, match="path mismatch at lane 1, step 2"):
        _assert_exact_alignment(
            expected_paths, expected_lengths, swapped_paths, swapped_lengths,
            expected_scores, swapped_scores,
        )

    # Force bounded splitting of 6 lanes into (2, 2, 2) via _MAX_GRID_CELLS = 2 * frames^2.
    monkeypatch.setattr(_alignment, "_MAX_GRID_CELLS", 2 * frames * frames)

    def fake_fused_chunks(reference, estimate, *, fused):
        if not (fused and reference.shape == estimate.shape and reference.shape[-1] == 128):
            return ()
        return _alignment._walk_chunks(reference.shape[0], reference.shape[1])

    observed = []
    monkeypatch.setattr(_alignment, "_fused_chunks", fake_fused_chunks)
    monkeypatch.setattr(_alignment, "_cuda_walk", _cpu_walk_stub(observed))

    with patch.object(_alignment, "_rolling", wraps=_alignment._rolling) as rolling:
        paths, lengths = align(a, b, fused=True)
    assert rolling.call_count == 0
    assert observed == [(2, frames, frames), (2, frames, frames), (2, frames, frames)]
    scores = 1 - nsim(a, b, paths, lengths)
    _assert_exact_alignment(expected_paths, expected_lengths, paths, lengths, expected_scores, scores)
    assert torch.equal(paths, expected_paths)

    # Supply the last lane of chunk 0 at offset zero of chunk 1 inside
    # dispatch. Equal path lengths make this invisible to a length-only check.
    real_walk = _alignment._cuda_walk
    previous = []

    def wrong_offset(grid):
        if len(previous) == 1:
            grid[0].copy_(previous[0])
        previous.append(grid[-1].clone())
        return real_walk(grid)

    with patch.object(_alignment, "_cuda_walk", wrong_offset):
        broken_paths, broken_lengths = align(a, b, fused=True)
    assert len(previous) == 3
    with pytest.raises(AssertionError, match="path mismatch at lane 2, step 2"):
        _assert_exact_alignment(expected_paths, expected_lengths, broken_paths, broken_lengths)
    _assert_exact_alignment(expected_paths, expected_lengths, *align(a, b, fused=True))

    # Reordered and duplicated batch across uneven chunks (5 lanes -> 2, 2, 1).
    order = [4, 2, 5, 1, 0]
    observed.clear()
    with patch.object(_alignment, "_rolling", wraps=_alignment._rolling) as rolling:
        perm_paths, perm_lengths = align(a[order], b[order], fused=True)
    assert rolling.call_count == 0
    assert observed == [(2, frames, frames), (2, frames, frames), (1, frames, frames)]
    perm_scores = 1 - nsim(a[order], b[order], perm_paths, perm_lengths)
    _assert_exact_alignment(
        expected_paths[order], expected_lengths[order], perm_paths, perm_lengths,
        expected_scores[order], perm_scores,
    )

    # Every singleton uses a single walk launch and matches its lane in the chunked batch.
    for lane in range(lanes):
        observed.clear()
        with patch.object(_alignment, "_rolling", wraps=_alignment._rolling) as rolling:
            solo_paths, solo_lengths = align(a[lane : lane + 1], b[lane : lane + 1], fused=True)
        assert rolling.call_count == 0
        assert observed == [(1, frames, frames)]
        solo_scores = 1 - nsim(a[lane : lane + 1], b[lane : lane + 1], solo_paths, solo_lengths)
        _assert_exact_alignment(
            expected_paths[lane : lane + 1], expected_lengths[lane : lane + 1],
            solo_paths, solo_lengths, expected_scores[lane : lane + 1], solo_scores,
        )

    # Single-lane shortfall must switch cleanly to rolling (0 walk launches).
    monkeypatch.setattr(_alignment, "_MAX_GRID_CELLS", frames * frames - 1)
    observed.clear()
    with patch.object(_alignment, "_rolling", wraps=_alignment._rolling) as rolling:
        fallback_paths, fallback_lengths = align(a, b, fused=True)
    assert rolling.call_count == 1
    assert observed == []
    _assert_exact_alignment(expected_paths, expected_lengths, fallback_paths, fallback_lengths)


def test_cpu_tensors_always_use_rolling_even_with_fused_true():
    a, b = _distinct_synthetic_frames()
    with patch.object(_alignment, "_rolling", wraps=_alignment._rolling) as rolling:
        with patch.object(_alignment, "_cuda_walk", side_effect=AssertionError("unexpected walk")):
            paths, lengths = align(a, b, fused=True)
    assert rolling.call_count == 1
    assert paths.shape == (6, 2 * 6 - 1, 2) and lengths.shape == (6,)


def _make_boundary_waveforms(lanes: int, samples: int, device: torch.device):
    t = torch.arange(samples, device=device, dtype=torch.float32) / 48_000.0
    base_ref = 0.55 * torch.sin(2.0 * torch.pi * (170.0 * t + 190.0 * t * t))
    delayed = torch.zeros_like(base_ref)
    delayed[1128:] = 0.8 * base_ref[:-1128]
    base_est = delayed + 0.03 * torch.sin(2.0 * torch.pi * 970.0 * t)
    lane_idx = torch.arange(lanes, device=device, dtype=torch.float32)
    ref = base_ref.unsqueeze(0).repeat(lanes, 1).clone()
    est = base_est.unsqueeze(0).repeat(lanes, 1).clone()
    ref[:, 10] = (lanes - 1 - lane_idx) / max(lanes, 32)
    est[:, 2] = lane_idx / max(lanes, 32)
    mod = 0.04 * torch.sin(2.0 * torch.pi * (210.0 + 13.0 * lane_idx[:, None]) * t[None, :])
    est = (est + mod).clamp(-1.0, 1.0)
    return ref.unsqueeze(1).contiguous(), est.unsqueeze(1).contiguous()


@cuda
@torch.no_grad()
def test_cuda_chunked_walk_small_distinct_reordered_singletons_and_fallback(monkeypatch):
    a, b = (x.cuda() for x in _distinct_synthetic_frames())
    frames = a.shape[1]
    expected_paths, expected_lengths = align(a, b)
    expected_scores = 1 - nsim(a, b, expected_paths, expected_lengths)

    # Split 6 lanes into (3, 3) on real CUDA hardware.
    monkeypatch.setattr(_alignment, "_MAX_GRID_CELLS", 3 * frames * frames)
    walk_shapes = []
    orig_walk = _alignment._cuda_walk

    def observe(local, *, audit=False):
        walk_shapes.append(tuple(local.shape))
        return orig_walk(local, audit=audit)

    with (
        patch.object(_alignment, "_cuda_walk", observe),
        patch.object(_alignment, "_rolling", wraps=_alignment._rolling) as rolling,
        _expect_walks(2),
    ):
        paths, lengths = align(a, b, fused=True)
    assert rolling.call_count == 0
    assert walk_shapes == [(3, frames, frames), (3, frames, frames)]
    scores = 1 - nsim(a, b, paths, lengths)
    _assert_exact_alignment(expected_paths, expected_lengths, paths, lengths, expected_scores, scores)

    # Reordered batch across (3, 2) chunks and singleton controls.
    order = [5, 2, 1, 3, 0]
    walk_shapes.clear()
    with patch.object(_alignment, "_cuda_walk", observe), _expect_walks(2):
        p_paths, p_lengths = align(a[order], b[order], fused=True)
    assert walk_shapes == [(3, frames, frames), (2, frames, frames)]
    _assert_exact_alignment(expected_paths[order], expected_lengths[order], p_paths, p_lengths)

    for lane in (0, 2, 5):
        with _expect_walks(1):
            s_paths, s_lengths = align(a[lane : lane + 1], b[lane : lane + 1], fused=True)
        _assert_exact_alignment(
            expected_paths[lane : lane + 1], expected_lengths[lane : lane + 1], s_paths, s_lengths
        )

    # Swapped lane negative control fails.
    swapped = paths.clone()
    swapped[[1, 2]] = swapped[[2, 1]]
    with pytest.raises(AssertionError, match="path mismatch at lane 1, step 2"):
        _assert_exact_alignment(expected_paths, expected_lengths, swapped, lengths)

    # Single-lane shortfall switches cleanly to rolling.
    monkeypatch.setattr(_alignment, "_MAX_GRID_CELLS", frames * frames - 1)
    with (
        patch.object(_alignment, "_rolling", wraps=_alignment._rolling) as rolling,
        _expect_walks(0),
    ):
        r_paths, r_lengths = align(a, b, fused=True)
    assert rolling.call_count == 1
    _assert_exact_alignment(expected_paths, expected_lengths, r_paths, r_lengths)


@cuda
@torch.no_grad()
@pytest.mark.parametrize(
    "samples,expected_chunks",
    [(580_356, [(28, 1029, 1029)]), (580_357, [(14, 1030, 1030), (14, 1030, 1030)])],
)
def test_cuda_580356_and_580357_boundary_exact_paths_reordered_and_singletons(
    samples, expected_chunks
):
    device = torch.device("cuda", torch.cuda.current_device())
    ref, est = _make_boundary_waveforms(28, samples, device)
    walk_shapes = []
    orig_walk = _alignment._cuda_walk

    def observe(local, *, audit=False):
        walk_shapes.append(tuple(local.shape))
        return orig_walk(local, audit=audit)

    with (
        patch.object(_alignment, "_cuda_walk", observe),
        patch.object(_alignment, "_rolling", wraps=_alignment._rolling) as rolling,
        _expect_walks(len(expected_chunks)),
    ):
        scores, diag = _api._score(ref, est, diagnostics=True)
    assert rolling.call_count == 0
    assert walk_shapes == expected_chunks
    assert torch.equal(scores, distance_batch(ref, est, reduction="none"))

    # Compare against rolling on the exact scaled frames.
    ref_paths, ref_lengths = align(diag.scaled_reference, diag.scaled_estimate, fused=False)
    _assert_exact_alignment(ref_paths, ref_lengths, diag.paths, diag.lengths)

    # Reordered batch matches lane-by-lane bit-for-bit.
    order = list(reversed(range(28)))
    order = order[5:] + order[:5]
    with _expect_walks(len(expected_chunks)):
        p_scores, p_diag = _api._score(ref[order], est[order], diagnostics=True)
    _assert_exact_alignment(
        diag.paths[order], diag.lengths[order], p_diag.paths, p_diag.lengths,
        scores[order], p_scores,
    )

    # Singletons across chunk boundaries match the 28-lane batch bit-for-bit.
    for lane in (0, 13, 14, 27):
        with _expect_walks(1):
            s_scores, s_diag = _api._score(
                ref[lane : lane + 1], est[lane : lane + 1], diagnostics=True
            )
        _assert_exact_alignment(
            diag.paths[lane : lane + 1], diag.lengths[lane : lane + 1],
            s_diag.paths, s_diag.lengths, scores[lane : lane + 1], s_scores,
        )

    # Negative control: swapping lane 0 and lane 27 must fail the check.
    bad_paths = diag.paths.clone()
    bad_lengths = diag.lengths.clone()
    bad_scores = scores.clone()
    bad_paths[[0, 27]] = bad_paths[[27, 0]]
    bad_lengths[[0, 27]] = bad_lengths[[27, 0]]
    bad_scores[[0, 27]] = bad_scores[[27, 0]]
    with pytest.raises(AssertionError, match=r"(length|path|score) mismatch"):
        _assert_exact_alignment(
            diag.paths, diag.lengths, bad_paths, bad_lengths, scores, bad_scores
        )


@cuda
@torch.no_grad()
def test_cuda_walk_audit_costs_match_between_one_launch_and_14_plus_14():
    lanes, frames = 28, 1029
    generator = torch.Generator(device="cuda").manual_seed(240)
    a, b = torch.rand(2, lanes, frames, 128, device="cuda", generator=generator)

    def prefix_costs(rows):
        grid = a.new_empty((rows.stop - rows.start, frames, frames), dtype=torch.float64)
        _alignment._delta_pass(a[rows], b[rows], once=True, grid=grid)
        return _alignment._cuda_walk(grid, audit=True)[2].view(torch.int64).cpu()

    whole = prefix_costs(slice(0, lanes))
    split = torch.cat((prefix_costs(slice(0, 14)), prefix_costs(slice(14, lanes))))
    assert torch.equal(whole, split)


@cuda
@torch.no_grad()
@pytest.mark.parametrize("lanes,frames,walks", [(29, 681, 1), (29, 682, 0), (29, 1030, 0), (4, 86, 1)])
def test_cuda_29_lane_boundary_and_short_batch_controls(lanes, frames, walks):
    a = torch.zeros((lanes, frames, 128), device="cuda")
    with (
        patch.object(_alignment, "_rolling", wraps=_alignment._rolling) as rolling,
        _expect_walks(walks),
    ):
        paths, lengths = align(a, a, fused=True)
    assert rolling.call_count == (0 if walks else 1)
    assert (lengths == frames).all()
    diagonal = torch.arange(frames, device=a.device)
    assert (paths[:, :frames] == diagonal[None, :, None]).all()
