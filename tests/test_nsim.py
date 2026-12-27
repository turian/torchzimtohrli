"""Compare aligned operands with direct sums over explicit rectangles."""

import math
import platform
import struct
from fractions import Fraction

import pytest
import torch

from tools.probe_gradients import waveform_pair
from torchzimtohrli import _api, _nsim, zimtohrli
from torchzimtohrli._api import distance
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

    def widened(values, width, dim, **options):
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


# One lane takes Torch's scalar loop for leftover elements and 128 lanes take its
# vector kernel. Google narrows both NSIM exponents to binary32. A binary64
# exponent gives the neighboring float32 word for each value below.
@pytest.mark.parametrize("lanes", [1, 128])
@pytest.mark.parametrize(
    ("factor", "frames_a", "frames_b", "value", "gradient"),
    [
        ("intensity", (15.0, 35.5), (1.5625, 11.375), "0x1.c737c0p-1", None),
        ("structure", (27.25, 31.5625), (17.1875, 45.4375), "0x1.caa584p-1",
         ("0x1.6a2f1cp-7", "-0x1.14fd18p-8")),
    ],
)
def test_nsim_powers_use_binary32_exponents(lanes, factor, frames_a, frames_b, value, gradient):
    a = torch.tensor(frames_a).reshape(1, 2, 1).repeat(lanes, 1, 1)
    b = torch.tensor(frames_b).reshape(1, 2, 1).repeat(lanes, 1, 1).requires_grad_()
    paths = torch.tensor([[[0, 0], [1, 1]]]).repeat(lanes, 1, 1)
    trace = {}
    nsim(a, b, paths, torch.full((lanes,), 2), step_window=2, channel_window=1, trace=trace)
    cells = trace[factor][:, 1, 0]
    assert torch.equal(cells, torch.full_like(cells, float.fromhex(value)))
    if gradient is not None:
        (grad,) = torch.autograd.grad(cells.sum(), b)
        expected = torch.tensor([float.fromhex(word) for word in gradient]).reshape(1, 2, 1)
        assert torch.equal(grad, expected.expand_as(grad))


def _f32_scalar(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _f32_word(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _fraction_window_moments(
    a_rows: list[list[float]], step_window: int = 8, channel_window: int = 5
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    """Exact rational active-window mean and variance without prefix sums."""
    rows, bins = len(a_rows), len(a_rows[0])
    h, w = min(step_window, rows), min(channel_window, bins)
    area = Fraction(h * w)
    grid = [[Fraction(_f32_scalar(v)) for v in row] for row in a_rows]

    def window_mean(field: list[list[Fraction]]) -> list[list[Fraction]]:
        return [
            [
                sum(
                    (
                        field[i][j]
                        for i in range(max(0, t - h + 1), t + 1)
                        for j in range(max(0, c - w + 1), c + 1)
                    ),
                    Fraction(0),
                )
                / area
                for c in range(bins)
            ]
            for t in range(rows)
        ]

    mean_a = window_mean(grid)
    sq_diff = [
        [(grid[t][c] - mean_a[t][c]) ** 2 for c in range(bins)]
        for t in range(rows)
    ]
    return mean_a, window_mean(sq_diff)


def _google_window_mean_f32(
    field: list[list[float]], step_window: int = 8, channel_window: int = 5
) -> list[list[float]]:
    """Scalar binary32 replay of Google C++ WindowMean (cpp/zimt/zimtohrli.h:395-481)."""
    rows, bins = len(field), len(field[0])
    h, w = min(step_window, rows), min(channel_window, bins)
    prefix = [[_f32_scalar(v) for v in field[0]]]
    for t in range(1, rows):
        prefix.append([_f32_scalar(_f32_scalar(field[t][c]) + prefix[t - 1][c]) for c in range(bins)])
    step_sums = [list(prefix[t]) for t in range(h)]
    for t in range(h, rows):
        step_sums.append([_f32_scalar(prefix[t][c] - prefix[t - h][c]) for c in range(bins)])
    reciprocal = _f32_scalar(1.0 / (h * w))
    out: list[list[float]] = []
    for t in range(rows):
        row_prefix = [step_sums[t][0]]
        for c in range(1, bins):
            row_prefix.append(_f32_scalar(row_prefix[c - 1] + step_sums[t][c]))
        row_win = list(row_prefix[:w])
        for c in range(w, bins):
            row_win.append(_f32_scalar(row_prefix[c] - row_prefix[c - w]))
        out.append([_f32_scalar(v * reciprocal) for v in row_win])
    return out


def _google_moments_f32(
    a_rows: list[list[float]], step_window: int = 8, channel_window: int = 5
) -> tuple[list[list[float]], list[list[float]]]:
    mean_a = _google_window_mean_f32(a_rows, step_window, channel_window)
    sq_diff = [
        [_f32_scalar(_f32_scalar(_f32_scalar(a_rows[t][c]) - mean_a[t][c]) ** 2) for c in range(len(a_rows[0]))]
        for t in range(len(a_rows))
    ]
    return mean_a, _google_window_mean_f32(sq_diff, step_window, channel_window)


def _local_window_sum_oracle(
    values: torch.Tensor, width: int, *, leading: bool
) -> torch.Tensor:
    """Independent scalar local-window sum along dim=1 for [1, T, C] inputs."""
    rows, bins = values.shape[1], values.shape[2]
    grid = values[0].tolist()
    out: list[list[float]] = []
    for t in range(rows):
        lo, hi = (t, min(rows, t + width)) if leading else (max(0, t - width + 1), t + 1)
        out.append([sum(grid[i][c] for i in range(lo, hi)) for c in range(bins)])
    return torch.tensor([out], dtype=values.dtype)


def _derivative_probes(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Distinct exact-integer upstream gradients and tangents on active steps t=16..31."""
    steps = torch.arange(1, 17, dtype=torch.float32)[:, None]
    bins = torch.arange(1, 9, dtype=torch.float32)[None, :]
    active = steps * bins
    grad_out = torch.zeros(1, 32, 8, dtype=torch.float32)
    grad_out[0, 16:] = active
    tangent = torch.zeros(1, 32, 8, dtype=torch.float32)
    tangent[0, 16:] = active.flip(0)
    return grad_out.to(device), tangent.to(device)


def _paired_history_tensors(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(289)
    base_a = torch.rand(1, 32, 8, generator=g, dtype=torch.float32) * 0.5
    base_b = torch.rand(1, 32, 8, generator=g, dtype=torch.float32) * 0.5
    h0 = base_a.clone()
    h0[:, 0, :] = 0.0
    h1 = base_a.clone()
    h1[:, 0, :] = 1e4
    return h0.to(device), h1.to(device), base_b.to(device)


def test_trailing_sum_prefix_cancellation_matches_google_reference_and_local_derivatives(monkeypatch):
    # Witness 1 (torchzimtohrli#289 / verifyzimtohrli/tests/budgets.rs):
    # 16x1 leading-spike sequence with step 0 = 1e4 and alternating {1, 0} tail,
    # paired against an anti-correlated quiet tail so post-spike var_a / cov
    # cancellation visibly alters structure and final NSIM.
    values16 = [1e4] + [1.0 if i % 2 == 1 else 0.0 for i in range(1, 16)]
    anti16 = [0.0] + [0.0 if i % 2 == 1 else 1.0 for i in range(1, 16)]
    a16 = torch.tensor(values16, dtype=torch.float32).reshape(1, 16, 1)
    b16 = torch.tensor(anti16, dtype=torch.float32).reshape(1, 16, 1)
    path16 = torch.arange(16).repeat(1, 2, 1).transpose(1, 2)
    length16 = torch.tensor([16])

    _, exact_va16 = _fraction_window_moments([[v] for v in values16], 8, 5)
    assert exact_va16[15][0] == Fraction(1, 4)

    google_ma16, google_va16 = _google_moments_f32([[v] for v in values16], 8, 5)
    assert google_va16[15][0] == 0.0

    trace16 = {}
    sim16 = nsim(a16, b16, path16, length16, trace=trace16)
    torch.testing.assert_close(
        trace16["mean_a"][0], torch.tensor(google_ma16, dtype=torch.float32), rtol=0, atol=0
    )
    torch.testing.assert_close(
        trace16["var_a"][0], torch.tensor(google_va16, dtype=torch.float32), rtol=0, atol=0
    )
    assert _f32_word(trace16["var_a"][0, 15, 0].item()) == 0x00000000
    assert trace16["cov"][0, 15, 0].item() == -0.25
    assert trace16["structure_base"][0, 15, 0].item() > 0.85

    # Planted negative control: substituting direct active-window summation recovers
    # the exact Fraction variance 0.25 and breaks parity with pinned Google C++ WindowMean.
    def direct_trailing_sum(values: torch.Tensor, width: int, dim: int, **options) -> torch.Tensor:
        return _nsim._window_sum(values, width, dim, leading=False)

    with monkeypatch.context() as patch:
        patch.setattr(_nsim, "_trailing_sum", direct_trailing_sum)
        direct_trace = {}
        direct_sim = nsim(a16, b16, path16, length16, trace=direct_trace)
    assert direct_trace["var_a"][0, 15, 0].item() == 0.25
    assert direct_trace["cov"][0, 15, 0].item() == -0.25
    assert direct_trace["structure_base"][0, 15, 0].item() < 0.80
    assert abs(direct_sim.item() - sim16.item()) > 1e-3
    # Restoring _trailing_sum recovers exact Google C++ parity.
    assert torch.equal(nsim(a16, b16, path16, length16), sim16)

    # Witness 2: 32x8 paired-history metamorphic check (H0 vs H1 differ only at t = 0).
    h0, h1, b32 = _paired_history_tensors(torch.device("cpu"))
    path32 = torch.arange(32).repeat(1, 2, 1).transpose(1, 2)
    length32 = torch.tensor([32])
    exact_ma0, exact_va0 = _fraction_window_moments(h0[0].tolist(), 8, 5)
    exact_ma1, exact_va1 = _fraction_window_moments(h1[0].tolist(), 8, 5)
    assert all(
        exact_ma0[t][c] == exact_ma1[t][c] and exact_va0[t][c] == exact_va1[t][c]
        for t in range(16, 32)
        for c in range(8)
    )

    tr0, tr1 = {}, {}
    sim0 = nsim(h0, b32, path32, length32, trace=tr0)
    sim1 = nsim(h1, b32, path32, length32, trace=tr1)
    google_ma1, google_va1 = _google_moments_f32(h1[0].tolist(), 8, 5)
    torch.testing.assert_close(
        tr1["mean_a"][0], torch.tensor(google_ma1, dtype=torch.float32), rtol=0, atol=0
    )
    torch.testing.assert_close(
        tr1["var_a"][0], torch.tensor(google_va1, dtype=torch.float32), rtol=0, atol=0
    )
    assert sim0.item() > sim1.item() + 0.1
    corrupted = int((tr1["var_a"][0, 16:] != tr0["var_a"][0, 16:]).sum().item())
    assert corrupted == 128
    assert tr1["var_a"][0, 16:].min().item() == 0.0
    assert (tr1["var_a"][0, 16:] - tr0["var_a"][0, 16:]).abs().max().item() > 0.03

    # Reverse-mode (VJP) and forward-mode (JVP) derivatives match independently
    # calculated nonzero local-window sums and stay bit-identical between H0 and H1
    # despite the expired 1e4 leading spike.
    grad_out, tangent = _derivative_probes(torch.device("cpu"))
    expected_vjp = _local_window_sum_oracle(grad_out, width=8, leading=True)
    expected_jvp = _local_window_sum_oracle(tangent, width=8, leading=False)
    assert expected_vjp[0, 9:].min().item() > 0.0
    assert expected_vjp[0, :9].count_nonzero() == 0
    assert expected_jvp[0, 16:].min().item() > 0.0
    assert expected_jvp[0, :16].count_nonzero() == 0

    x0 = h0.clone().requires_grad_(True)
    x1 = h1.clone().requires_grad_(True)
    _nsim._trailing_sum(x0, 8, 1).backward(grad_out)
    _nsim._trailing_sum(x1, 8, 1).backward(grad_out)
    assert torch.equal(x0.grad, expected_vjp)
    assert torch.equal(x1.grad, expected_vjp)

    with torch.autograd.forward_ad.dual_level():
        _, jvp0 = torch.autograd.forward_ad.unpack_dual(
            _nsim._trailing_sum(torch.autograd.forward_ad.make_dual(h0, tangent), 8, 1)
        )
        _, jvp1 = torch.autograd.forward_ad.unpack_dual(
            _nsim._trailing_sum(torch.autograd.forward_ad.make_dual(h1, tangent), 8, 1)
        )
    assert torch.equal(jvp0, expected_jvp)
    assert torch.equal(jvp1, expected_jvp)


def test_trailing_sum_fraction_oracle_property_sweep():
    # Deterministic seeded property sweep covering both extreme leading spikes
    # (exact 0-ULP match to Google C++ WindowMean, non-negative var_a, finite NSIM)
    # and valid-audio perceptual ranges [6, 60] (tight agreement with Fraction oracle).
    gen = torch.Generator().manual_seed(2890)
    for case in range(16):
        rows = int(torch.randint(9, 25, (1,), generator=gen).item())
        bins = int(torch.randint(1, 7, (1,), generator=gen).item())
        step_w = int(torch.randint(3, 9, (1,), generator=gen).item())
        chan_w = int(torch.randint(1, 6, (1,), generator=gen).item())
        path = torch.arange(rows).repeat(1, 2, 1).transpose(1, 2)
        length = torch.tensor([rows])

        # 1) Leading-spike regime: exact 0-ULP match with scalar Google WindowMean.
        a_spike = torch.rand(1, rows, bins, generator=gen, dtype=torch.float32) * 0.5
        b_spike = torch.rand(1, rows, bins, generator=gen, dtype=torch.float32) * 0.5
        spike_mag = float(10.0 ** (2 + (case % 3)))
        a_spike[:, 0, :] = spike_mag
        tr_spike = {}
        sim_spike = nsim(
            a_spike, b_spike, path, length, step_window=step_w, channel_window=chan_w, trace=tr_spike
        )
        g_ma, g_va = _google_moments_f32(a_spike[0].tolist(), step_w, chan_w)
        torch.testing.assert_close(
            tr_spike["mean_a"][0], torch.tensor(g_ma, dtype=torch.float32), rtol=0, atol=0
        )
        torch.testing.assert_close(
            tr_spike["var_a"][0], torch.tensor(g_va, dtype=torch.float32), rtol=0, atol=0
        )
        assert tr_spike["var_a"].min().item() >= 0.0
        assert torch.isfinite(sim_spike).all() and 0.0 <= sim_spike.item() <= 1.0

        # 2) Valid-audio perceptual range [6, 60]: tight match with exact Fraction oracle.
        a_valid = 6.0 + torch.rand(1, rows, bins, generator=gen, dtype=torch.float32) * 54.0
        b_valid = 6.0 + torch.rand(1, rows, bins, generator=gen, dtype=torch.float32) * 54.0
        tr_valid = {}
        sim_valid = nsim(
            a_valid, b_valid, path, length, step_window=step_w, channel_window=chan_w, trace=tr_valid
        )
        f_ma, f_va = _fraction_window_moments(a_valid[0].tolist(), step_w, chan_w)
        ma_oracle = torch.tensor([[float(v) for v in row] for row in f_ma], dtype=torch.float32)
        va_oracle = torch.tensor([[float(v) for v in row] for row in f_va], dtype=torch.float32)
        torch.testing.assert_close(tr_valid["mean_a"][0], ma_oracle, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(tr_valid["var_a"][0], va_oracle, rtol=1e-4, atol=2e-3)
        assert tr_valid["var_a"].min().item() >= 0.0
        assert torch.isfinite(sim_valid).all() and 0.0 <= sim_valid.item() <= 1.0

    # 3) Valid [-1, 1] burst + quiet-tail waveform pair through public distance().
    burst = torch.rand(1128, generator=gen, dtype=torch.float32) * 2.0 - 1.0
    ref = torch.cat((burst, torch.zeros(4512, dtype=torch.float32)))
    est = torch.cat((burst, torch.full((4512,), 1e-3, dtype=torch.float32)))
    score = distance(ref, est)
    assert torch.isfinite(score) and 0.0 <= score.item() <= 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable, CUDA prefix-sum parity unmeasured")
def test_cuda_trailing_sum_prefix_cancellation_matches_cpu():
    device = torch.device("cuda", torch.cuda.current_device())

    values16 = [1e4] + [1.0 if i % 2 == 1 else 0.0 for i in range(1, 16)]
    anti16 = [0.0] + [0.0 if i % 2 == 1 else 1.0 for i in range(1, 16)]
    a16_cpu = torch.tensor(values16, dtype=torch.float32).reshape(1, 16, 1)
    b16_cpu = torch.tensor(anti16, dtype=torch.float32).reshape(1, 16, 1)
    p16_cpu = torch.arange(16).repeat(1, 2, 1).transpose(1, 2)
    l16_cpu = torch.tensor([16])
    tr16_c, tr16_g = {}, {}
    sim16_c = nsim(a16_cpu, b16_cpu, p16_cpu, l16_cpu, trace=tr16_c)
    sim16_g = nsim(
        a16_cpu.to(device), b16_cpu.to(device), p16_cpu.to(device), l16_cpu.to(device), trace=tr16_g
    )
    for field in ("mean_a", "var_a", "cov"):
        assert torch.equal(tr16_c[field], tr16_g[field].cpu()), field
    assert _f32_word(tr16_g["var_a"][0, 15, 0].item()) == 0x00000000
    assert tr16_g["cov"][0, 15, 0].item() == -0.25
    torch.testing.assert_close(sim16_g.cpu(), sim16_c, atol=2e-7, rtol=0)

    h0_cpu, h1_cpu, b32_cpu = _paired_history_tensors(torch.device("cpu"))
    h0_gpu, h1_gpu, b32_gpu = h0_cpu.to(device), h1_cpu.to(device), b32_cpu.to(device)
    p_cpu = torch.arange(32).repeat(1, 2, 1).transpose(1, 2)
    l_cpu = torch.tensor([32])
    p_gpu, l_gpu = p_cpu.to(device), l_cpu.to(device)
    for x_cpu, x_gpu in ((h0_cpu, h0_gpu), (h1_cpu, h1_gpu)):
        tr_c, tr_g = {}, {}
        sim_c = nsim(x_cpu, b32_cpu, p_cpu, l_cpu, trace=tr_c)
        sim_g = nsim(x_gpu, b32_gpu, p_gpu, l_gpu, trace=tr_g)
        for field in ("mean_a", "var_a", "var_b", "cov"):
            assert torch.equal(tr_c[field], tr_g[field].cpu()), field
        torch.testing.assert_close(sim_g.cpu(), sim_c, atol=2e-7, rtol=0)

    grad_out_cpu, tangent_cpu = _derivative_probes(torch.device("cpu"))
    grad_out_gpu, tangent_gpu = grad_out_cpu.to(device), tangent_cpu.to(device)
    expected_vjp = _local_window_sum_oracle(grad_out_cpu, width=8, leading=True)
    expected_jvp = _local_window_sum_oracle(tangent_cpu, width=8, leading=False)
    assert expected_vjp[0, 9:].min().item() > 0.0
    assert expected_jvp[0, 16:].min().item() > 0.0

    for x_cpu, x_gpu in ((h0_cpu, h0_gpu), (h1_cpu, h1_gpu)):
        leaf_cpu = x_cpu.clone().requires_grad_(True)
        leaf_gpu = x_gpu.clone().requires_grad_(True)
        _nsim._trailing_sum(leaf_cpu, 8, 1).backward(grad_out_cpu)
        _nsim._trailing_sum(leaf_gpu, 8, 1).backward(grad_out_gpu)
        assert torch.equal(leaf_cpu.grad, expected_vjp)
        assert torch.equal(leaf_gpu.grad.cpu(), leaf_cpu.grad)

        with torch.autograd.forward_ad.dual_level():
            _, jvp_cpu = torch.autograd.forward_ad.unpack_dual(
                _nsim._trailing_sum(torch.autograd.forward_ad.make_dual(x_cpu, tangent_cpu), 8, 1)
            )
            _, jvp_gpu = torch.autograd.forward_ad.unpack_dual(
                _nsim._trailing_sum(torch.autograd.forward_ad.make_dual(x_gpu, tangent_gpu), 8, 1)
            )
        assert torch.equal(jvp_cpu, expected_jvp)
        assert torch.equal(jvp_gpu.cpu(), jvp_cpu)


def test_batched_lanes_match_single_lanes_across_thread_splits(monkeypatch):
    """PyTorch splits a large contiguous power over threads, and the leftovers
    of each share can use another routine. A lane then got another intensity in
    a batch than alone. See verifyzimtohrli#188."""
    generator = torch.Generator().manual_seed(0)
    reference, noise = torch.rand(2, 61, 11, 128, generator=generator).unbind()
    # Unequal levels keep the intensity away from 1, where the routines agree.
    reference = 200 * reference
    estimate = torch.linspace(0, 1, 61)[:, None, None] * reference + noise
    paths = torch.arange(11).reshape(1, 11, 1).repeat(61, 1, 2)
    lengths = torch.full((61,), 11)

    def differing(threads):
        torch.set_num_threads(threads)
        batch, single, count = {}, {}, 0
        nsim(reference, estimate, paths, lengths, trace=batch)
        for lane in range(61):
            row = slice(lane, lane + 1)
            nsim(reference[row], estimate[row], paths[row], lengths[row], trace=single)
            for key in ("intensity", "structure"):
                count += int((batch[key][row] != single[key]).sum())
        return count

    # NSIM's few leftover elements may happen to agree, so for the planted
    # mistake we fill a batch with one value on which the routines differ.
    exponent = 1.0500187278772866
    values = torch.rand(1 << 16, generator=generator)
    power = torch.tensor(exponent)

    previous = torch.get_num_threads()
    try:
        assert differing(3) == 0
        torch.set_num_threads(1)
        vector = values.pow(power)
        # Strided memory takes std::pow for every element.
        scalar = torch.stack((values, values), dim=1)[:, 0].pow(power)
        found = (vector != scalar).nonzero()
        # Other processors need not have two routines that differ.
        if platform.machine() not in ("x86_64", "AMD64") and not len(found):
            return
        index = int(found[0])
        batch = values[index].repeat(61, 11, 128)
        expected = vector[index].expand_as(batch)
        # 85,888 elements over PyTorch's grain of 32,768 make at most three
        # shares, so three threads give the widest split.
        torch.set_num_threads(3)
        assert torch.equal(_nsim._pow(batch, exponent), expected)
        x86 = platform.machine() in ("x86_64", "AMD64")
        # Planted mistake: a large batch takes the scalar routine and a single lane
        # does not. Both routines still exist in every release that we support.
        right = _nsim._pow

        def scalar_in_large_batches(values, exponent):
            if values.numel() > _nsim._POW_BLOCK:
                values = torch.stack((values, values), dim=-1)[..., 0]
                return values.pow(torch.tensor(exponent))
            return right(values, exponent)

        with monkeypatch.context() as patch:
            patch.setattr(_nsim, "_pow", scalar_in_large_batches)
            planted = differing(3)
        print("PLANTED SCALAR", planted)
        assert planted > 0 or not x86
        # Planted mistake: one power over the whole batch. In our runs of
        # PyTorch 2.16 the leftovers of a share got the same value, so nothing changed.
        monkeypatch.setattr(_nsim, "_POW_BLOCK", batch.numel())
        planted = int((_nsim._pow(batch, exponent) != expected).sum())
        print("PLANTED", planted)
        assert planted > 0 or not x86 or torch.__version__ >= "2.16"
    finally:
        torch.set_num_threads(previous)
