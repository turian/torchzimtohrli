"""Compare aligned operands with direct sums over explicit rectangles."""

import math
import struct

import pytest
import torch

from tools.probe_gradients import waveform_pair
from torchzimtohrli import _api, _nsim, distance, zimtohrli
from torchzimtohrli._nsim import nsim, reduce_channels
from torchzimtohrli._perceptual import scale_pair


def _scalar(a, b, path):
    """Independent real-arithmetic calculation, without prefix sums or padding."""
    rows, bins = len(path), len(a[0])
    height, width = min(8, rows), min(5, bins)
    cells = [(t, k) for t in range(rows) for k in range(bins)]

    def window(field):
        return {
            (t, k): sum(
                field[i, j]
                for i in range(max(0, t - height + 1), t + 1)
                for j in range(max(0, k - width + 1), k + 1)
            ) / (width * height)
            for t, k in cells
        }

    x = {(t, k): a[path[t][0]][k] for t, k in cells}
    y = {(t, k): b[path[t][1]][k] for t, k in cells}
    mx, my = window(x), window(y)
    vx = window({c: (x[c] - mx[c]) ** 2 for c in cells})
    vy = window({c: (y[c] - my[c]) ** 2 for c in cells})
    cov = window({c: (x[c] - mx[c]) * (y[c] - my[c]) for c in cells})
    scores = []
    for c in cells:
        intensity = (2 * math.sqrt(mx[c] * my[c]) + 26.426389124321354) / (
            abs(mx[c]) + abs(my[c]) + 26.426389124321354
        )
        structure = (cov[c] + 1.9522719384622791) / (
            math.sqrt(vx[c] * vy[c]) + 1.9522719384622791
        )
        scores.append(
            intensity**1.0500187278772866
            * max(0.6325126087671703, structure) ** 0.25808223975919764
        )
    return sum(scores) / len(scores), dict(mean_a=mx, mean_b=my, var_a=vx, var_b=vy, cov=cov)


@pytest.mark.parametrize("rows,bins", [(1, 1), (7, 4), (8, 5), (9, 6), (13, 7)])
def test_window_boundaries_and_repeated_frames(rows, bins):
    a = [[float((i + 3 * k) % 8) for k in range(bins)] for i in range(rows)]
    b = [[float((3 * i + k) % 11) for k in range(bins)] for i in range(rows)]
    path = [(i, i if i < 2 else i - 1) for i in range(rows)]
    expected, fields = _scalar(a, b, path)
    trace = {}
    result = nsim(
        torch.tensor([a]), torch.tensor([b]), torch.tensor([path]), torch.tensor([rows]), trace=trace
    )
    for name, values in fields.items():
        actual = trace[name][0]
        wanted = torch.tensor(list(values.values())).reshape(rows, bins)
        torch.testing.assert_close(actual, wanted, atol=2e-5, rtol=2e-6)
    assert result.item() == pytest.approx(expected, abs=5e-7)


def test_axial_tie_swaps_channel_distances_without_changing_either_fold(monkeypatch):
    # Alignment-tie one-bin inputs in both argument orders. At (1,1) the two axial
    # costs are d and the diagonal costs 2d. The estimate index repeats.
    early, late = [[0.0], [1.0], [0.0]], [[0.0], [0.0], [1.0]]
    path = [[0, 0], [1, 1], [2, 1]]
    predictions = [_scalar(early, late, path), _scalar(late, early, path)]
    frames = torch.tensor([early, late, late, early], dtype=torch.float32)
    # Supply frames at the analyzer boundary. The waveform is only a carrier
    # for the stereo layout. Scaling, alignment, NSIM and pooling run normally.
    monkeypatch.setattr(_api, "perceptual", lambda energy, samples: frames)
    carrier = torch.zeros(2, 1)

    def replay():
        trace = {}

        def observe(a, b, paths, lengths):
            trace.update(paths=paths, lengths=lengths)
            return nsim(a, b, paths, lengths, trace=trace)

        with monkeypatch.context() as patch:
            patch.setattr(_api, "nsim", observe)
            scores = distance(carrier, carrier, reduction="none")
        return scores, trace

    def check(scores, trace):
        assert trace["lengths"].tolist() == [3, 3]
        for lane, (similarity, fields) in enumerate(predictions):
            for step, pair in enumerate(path):
                got = trace["paths"][lane, step].tolist()
                assert got == pair, f"lane {lane}, step {step}: expected {pair}, got {got}"
            for name, cells in fields.items():
                torch.testing.assert_close(
                    trace[name][lane, :3, 0], torch.tensor(list(cells.values())),
                    atol=2e-5, rtol=2e-6,
                )
            assert scores[lane].item() == pytest.approx(1 - similarity, abs=5e-7)

    baseline, original = replay()
    check(baseline, original)
    assert original["aligned_b"][:, :3, 0].tolist() == [[0, 0, 0], [0, 1, 1]]
    assert baseline[0] != baseline[1]
    left, right = baseline
    folds = {"mean": (left + right) / 2, "rms": ((left**2 + right**2) / 2).sqrt()}
    for fold, expected in folds.items():
        assert distance(carrier, carrier, reduction=fold) == expected
    align = _api.align

    def estimate_first(a, b):
        # Transposing the walk back keeps coordinates in bounds but reverses
        # the priority of the two equal-cost axial successors.
        paths, lengths = align(b, a)
        return paths.flip(-1), lengths

    with monkeypatch.context() as patch:
        patch.setattr(_api, "align", estimate_first)
        swapped, altered = replay()
        with pytest.raises(AssertionError, match="lane 0, step 2"):
            check(swapped, altered)
        assert altered["paths"][:, 2].tolist() == [[1, 2], [1, 2]]
        changes = (altered["aligned_b"] != original["aligned_b"]).nonzero()
        assert changes.tolist() == [[0, 2, 0], [1, 2, 0]]
        assert torch.equal(swapped, baseline.flip(0))
        for fold, expected in folds.items():
            assert distance(carrier, carrier, reduction=fold) == expected
    restored, trace = replay()
    check(restored, trace)
    assert torch.equal(restored, baseline)


def test_first_window_shift_distinguishes_widened_prefixes(monkeypatch):
    # Each increment is below half a float32 ULP at 128 and 144.
    # The two together survive if we keep the prefix in float64.
    ulp = 2**-19  # spacing just above 16
    a = torch.full((2, 9, 1), 16.0, dtype=torch.float32)
    a[:, 7:] += 3 * ulp
    b = torch.full_like(a, 8.0)
    paths = torch.arange(9).repeat(2, 2, 1).transpose(1, 2)
    lengths = torch.tensor([8, 9])

    def means():
        trace = {}
        nsim(a, b, paths, lengths, trace=trace)
        return trace["mean_a"].squeeze(-1)

    expected = torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16, last] for last in (0.0, 16.0)])
    assert torch.equal(means(), expected)
    original = _nsim._trailing_sum

    def widened(values, width, dim):
        return original(values.double(), width, dim).to(values.dtype)

    with monkeypatch.context() as patch:
        patch.setattr(_nsim, "_trailing_sum", widened)
        wrong = means()
    assert (wrong != expected).nonzero().tolist() == [[1, 8]]
    assert wrong[1, 8].item() == 16 + ulp
    assert torch.equal(means(), expected)


def _check_public_window(monkeypatch, device):
    target, preds = (wave.to(device) for wave in waveform_pair(96))

    def score(**options):
        trace = {}

        def observe(a, b, paths, lengths):
            trace.update(paths=paths, lengths=lengths)
            trace["similarity"] = nsim(a, b, paths, lengths, trace=trace, **options)
            return trace["similarity"]

        with monkeypatch.context() as patch:
            patch.setattr(_api, "nsim", observe)
            result = zimtohrli(preds, target)
        assert result.device == device and result.ndim == 0
        assert result == 1 - trace["similarity"][0]
        return result, trace

    def check_first_bin(trace):
        assert trace["paths"].tolist() == [[[0, 0]]]
        assert trace["lengths"].tolist() == [1]
        # One frame, 128 bins. At the leading corner only x[0,0] is
        # present, but the fixed divisor still includes all five bins.
        first = trace["aligned_a"][0, 0, 0]
        assert first > 0
        assert trace["mean_a"][0, 0, 0] == first * (1 / 5), "reference mean at (0, 0)"

    baseline, original = score()
    check_first_bin(original)
    wrong, altered = score(channel_window=1)
    for field in ("paths", "lengths", "valid", "aligned_a", "aligned_b"):
        assert torch.equal(original[field], altered[field]), field
    with pytest.raises(AssertionError, match="reference mean at"):
        check_first_bin(altered)
    assert wrong != baseline
    # Restore the uninstrumented public scorer as a positive control.
    assert zimtohrli(preds, target) == baseline
    return original


def test_public_distance_detects_one_bin_nsim_window(monkeypatch):
    _check_public_window(monkeypatch, torch.device("cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable, CUDA NSIM checks remain unmeasured")
def test_cuda_nsim_replays_identical_operands(monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    gpu = _check_public_window(monkeypatch, device)
    # A single (0,0) pair makes the aligned frames the full NSIM inputs.
    cpu = {}
    cpu["similarity"] = nsim(
        gpu["aligned_a"].cpu(), gpu["aligned_b"].cpu(),
        gpu["paths"].cpu(), gpu["lengths"].cpu(), trace=cpu,
    )
    for name in ("valid", "aligned_a", "aligned_b"):
        assert torch.equal(cpu[name], gpu[name].cpu()), name
    for name in (
        "reciprocal", "mean_a", "mean_b", "var_a", "var_b", "cov",
        "intensity", "structure_base", "structure", "pre_clamp", "similarity",
    ):
        assert gpu[name].device == device
        left, right = cpu[name].double(), gpu[name].cpu().double()
        delta = (left - right).abs()
        assert torch.isfinite(delta).all(), name
        differences = delta.nonzero()
        first = tuple(differences[0].tolist()) if len(differences) else None
        print(f"NSIM {name} first={first} max_abs={delta.max().item()}")
        if first is not None:
            print(f"  CPU={left[first].item()} CUDA={right[first].item()}")

    # Hold the nonlinear factors fixed too. Observe the reduction before
    # narrowing can hide a difference. Each float32 product fits in float64.
    x, y = gpu["intensity"], gpu["structure"]
    products = x.cpu().double() * y.cpu().double()
    reference_sum = math.fsum(products.flatten().tolist())
    cpu_sum = products.sum(dim=(1, 2)).item()
    gpu_sum = (x.double() * y.double()).sum(dim=(1, 2)).item()
    print(f"NSIM float64 sum errors CPU={cpu_sum - reference_sum} CUDA={gpu_sum - reference_sum}")


def test_native_supplied_frame_example():
    # Adapted from WindowMeanTest and NSIMTest at the pinned Google revision, Apache-2.0.
    # Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
    a = torch.arange(25, dtype=torch.float32).reshape(1, 5, 5)
    path = torch.arange(5).repeat(1, 2, 1).transpose(1, 2)
    trace = {}
    similarity = nsim(
        a, a + 5, path, torch.tensor([5]), step_window=3, channel_window=3, trace=trace
    )
    # Google checks each cell for exact float equality. This includes the
    # first subtraction on each axis and their intersection at (3, 3).
    expected = torch.tensor([
        [0, 1 / 9, 3 / 9, 6 / 9, 1],
        [5 / 9, 12 / 9, 21 / 9, 3, 33 / 9],
        [15 / 9, 33 / 9, 6, 7, 8],
        [30 / 9, 7, 11, 12, 13],
        [5, 93 / 9, 16, 17, 18],
    ], dtype=torch.float32)
    torch.testing.assert_close(trace["mean_a"][0], expected, rtol=0, atol=0)
    # Both corners use a divisor of nine, even at the incomplete boundary.
    assert trace["mean_b"][0, 0, 0].item() == pytest.approx(5 / 9)
    assert trace["mean_a"][0, -1, -1].item() == pytest.approx(18)
    assert similarity.item() == pytest.approx(0.97899121, abs=2e-7)


def test_pinned_scaled_spectrogram_distance():
    # Adapted from Google's DistanceWithoutDtwReturnsDistanceWithinBoundsForScaledSpectrograms,
    # including its expected float and absolute tolerance. Apache-2.0.
    # Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
    a = torch.arange(50, dtype=torch.float32).reshape(1, 10, 5)
    diagonal = torch.arange(10).repeat(1, 2, 1).transpose(1, 2)
    lengths = torch.tensor([10])
    x, y = scale_pair(a, 2 * a)
    distance = 1 - nsim(x, y, diagonal, lengths)
    expected = torch.tensor([0.000929296], dtype=torch.float32)
    torch.testing.assert_close(distance, expected, atol=1e-7, rtol=0)
    # Omitting pair scaling leaves this same diagonal outside Google's interval.
    unscaled = 1 - nsim(a, 2 * a, diagonal, lengths)
    assert (unscaled - expected).abs().item() > 1e-7


def test_padding_has_no_observations_or_gradients():
    a = torch.arange(108, dtype=torch.float32).reshape(2, 9, 6).remainder(13) + 1
    b = a.flip(2).requires_grad_()
    paths = torch.arange(9).repeat(2, 2, 1).transpose(1, 2)
    paths[0, 3:] = -123  # Even invalid sentinel indices must be ignored.
    lengths = torch.tensor([3, 9])
    actual = nsim(a, b, paths, lengths)
    for lane, length in enumerate((3, 9)):
        index = slice(lane, lane + 1)
        alone = nsim(a[index], b[index], paths[index, :length], lengths[index])
        torch.testing.assert_close(actual[index], alone, atol=1e-7, rtol=0)
    assert not torch.isclose(actual[0], nsim(a[:1], b[:1], paths[1:], lengths[1:])[0])
    actual[0].backward()
    assert torch.isfinite(b.grad).all()
    assert b.grad[0, :3].count_nonzero() > 0
    assert b.grad[0, 3:].count_nonzero() == 0
    assert b.grad[1].count_nonzero() == 0


def test_zero_moments_and_empty_paths():
    a = torch.zeros(3, 1, 1, requires_grad=True)
    b = torch.tensor([0.0, 10.0, 20.0]).reshape(3, 1, 1)
    paths = torch.zeros((3, 1, 2), dtype=torch.long)
    similarity = nsim(a, b, paths, torch.tensor([1, 1, 0]))
    assert similarity[0] == 1
    assert 0 < similarity[1] < 1
    assert similarity[2] == 0
    similarity.sum().backward()
    assert torch.isfinite(a.grad).all()
    assert a.grad[2].item() == 0
    assert nsim(a, b, paths[:, :0], torch.zeros(3, dtype=torch.long)).count_nonzero() == 0


def test_structure_floor():
    a = torch.tensor([[[50.0], [0.0]]])
    b = a.flip(1)
    trace = {}
    nsim(a, b, torch.tensor([[[0, 0], [1, 1]]]), torch.tensor([2]), trace=trace)
    assert trace["structure_base"][0, 1, 0] < 0.6325126087671703
    assert trace["structure"][0, 1, 0].item() == pytest.approx(
        0.6325126087671703**0.25808223975919764
    )


def test_stereo_folds_and_zero_rms_backward():
    distances = torch.tensor([[0.3, 0.4], [0.0, 0.0]], requires_grad=True)
    assert reduce_channels(distances, "none") is distances
    torch.testing.assert_close(reduce_channels(distances, "mean"), torch.tensor([0.35, 0.0]))
    rms = reduce_channels(distances, "rms")
    torch.testing.assert_close(rms, torch.tensor([0.5 / math.sqrt(2), 0.0]))
    rms.sum().backward()
    torch.testing.assert_close(distances.grad[1], torch.zeros(2))
    with pytest.raises(ValueError, match="reduction"):
        reduce_channels(distances, "sum")


def test_nsim_and_rms_sqrt_match_ieee_binary32_with_planted_control(monkeypatch):
    def f32(word: int) -> float:
        return struct.unpack("<f", struct.pack("<I", word))[0]

    def word(value: float) -> int:
        return struct.unpack("<I", struct.pack("<f", float(value)))[0]

    # 1. Direct 1x2 NSIM witness matching pinned Google C++ bca3c9cd SSE2.
    la = torch.tensor([[[f32(0x40C9472E), 1.0]]], dtype=torch.float32)
    lb = torch.tensor([[[f32(0x40C9474B), 2.0]]], dtype=torch.float32)
    path = torch.tensor([[[0, 0]]])
    length = torch.tensor([1])
    trace = {}
    similarity = nsim(la, lb, path, length, step_window=1, channel_window=1, trace=trace)
    assert word((trace["mean_a"] * trace["mean_b"])[0, 0, 0].item()) == 0x421E40F1
    assert word(trace["intensity"][0, 0, 0].item()) == 0x3F800001
    assert word(similarity.item()) == 0x3F7F376C

    # 2. Structure variance witness (cov = var_a = var_b = 0x41000006).
    c3 = 1.9522719384622791
    var = torch.tensor([f32(0x41000006)], dtype=torch.float32)
    var_root = _nsim._sqrt(var)
    structure_base = (var + c3) / (var_root * var_root + c3)
    structure = structure_base.clamp_min(_nsim.STRUCTURE_FLOOR).pow(0.25808223975919764)
    assert word(var_root.item()) == 0x403504F7
    assert word(structure_base.item()) == 0x3F800002
    assert word(structure.item()) == 0x3F800001

    # 3. Stereo reduce_channels(..., "rms") witness (mean square = 0x3d200001).
    pair = torch.tensor([[f32(0x3E000002), f32(0x3E800000)]], dtype=torch.float32)
    rms = reduce_channels(pair, "rms")
    assert word(rms.item()) == 0x3E4A62C2

    # float64 inputs (including reduce_channels' scaled path) keep float64 precision.
    pair64 = pair.double()
    assert _nsim._sqrt(pair64).dtype == torch.float64
    assert reduce_channels(pair64, "rms").dtype == torch.float64

    # Autograd: VJP, JVP, HVP, and zero/nonpositive gradient safety remain finite.
    probe_x = torch.tensor(
        [0.0, -0.0, -2.5, f32(0x41000006)], dtype=torch.float32, requires_grad=True
    )
    _nsim._sqrt(probe_x).sum().backward()
    assert torch.isfinite(probe_x.grad).all()
    assert probe_x.grad[:3].tolist() == [0.0, 0.0, 0.0]
    assert probe_x.grad[3].item() > 0

    la_grad = la.clone().requires_grad_(True)
    tangent = torch.ones_like(la)
    val = nsim(la_grad, lb, path, length, step_window=1, channel_window=1).sum()
    (grad1,) = torch.autograd.grad(val, la_grad, create_graph=True)
    (hvp,) = torch.autograd.grad((grad1 * tangent).sum(), la_grad)
    assert torch.isfinite(val).all() and torch.isfinite(grad1).all() and torch.isfinite(hvp).all()
    with torch.autograd.forward_ad.dual_level():
        dual_out = nsim(
            torch.autograd.forward_ad.make_dual(la, tangent),
            lb,
            path,
            length,
            step_window=1,
            channel_window=1,
        )
        primal, jvp = torch.autograd.forward_ad.unpack_dual(dual_out)
        assert word(primal.item()) == 0x3F7F376C
        assert torch.isfinite(jvp).all()

    # Planted negative control: reverting _sqrt_f32 to raw float32 .sqrt() drifts
    # on Linux x86_64 CPU (MKL-VML); on platforms whose float32 .sqrt() already
    # matches IEEE sqrtf, inject the exact observed 1-ULP MKL-VML errors.
    raw_drifts = (
        word(torch.tensor([f32(0x421E40F1)], dtype=torch.float32).sqrt().item()) == 0x40C9473C
        and word(torch.tensor([f32(0x41000006)], dtype=torch.float32).sqrt().item()) == 0x403504F8
        and word(torch.tensor([f32(0x3D200001)], dtype=torch.float32).sqrt().item()) == 0x3E4A62C3
    )

    def planted_raw_sqrt_f32(values: torch.Tensor) -> torch.Tensor:
        if raw_drifts:
            return values.sqrt()
        out = values.double().sqrt().float().clone()
        bits = values.view(torch.int32)
        out = torch.where(
            bits == 0x421E40F1,
            torch.nextafter(out, out.new_tensor(float("-inf"))),
            out,
        )
        out = torch.where(
            (bits == 0x41000006) | (bits == 0x3D200001),
            torch.nextafter(out, out.new_tensor(float("inf"))),
            out,
        )
        return out

    with monkeypatch.context() as patch:
        patch.setattr(_nsim, "_sqrt_f32", planted_raw_sqrt_f32)
        drifted_trace = {}
        drifted_sim = nsim(
            la, lb, path, length, step_window=1, channel_window=1, trace=drifted_trace
        )
        drifted_var_root = _nsim._sqrt(var)
        drifted_sb = (var + c3) / (drifted_var_root * drifted_var_root + c3)
        drifted_st = drifted_sb.clamp_min(_nsim.STRUCTURE_FLOOR).pow(0.25808223975919764)
        drifted_rms = reduce_channels(pair, "rms")

    assert word(drifted_trace["intensity"][0, 0, 0].item()) == 0x3F800000
    assert word(drifted_sim.item()) == 0x3F7F376B
    assert word(drifted_var_root.item()) == 0x403504F8
    assert word(drifted_sb.item()) == 0x3F800000
    assert word(drifted_st.item()) == 0x3F800000
    assert word(drifted_rms.item()) == 0x3E4A62C3

    # Restoring _sqrt_f32 recovers every pinned IEEE-754 / Google C++ word.
    assert word(nsim(la, lb, path, length, step_window=1, channel_window=1).item()) == 0x3F7F376C
    assert word(_nsim._sqrt(var).item()) == 0x403504F7
    assert word(reduce_channels(pair, "rms").item()) == 0x3E4A62C2
