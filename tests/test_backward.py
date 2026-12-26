"""Development controls for continuous gradients on a selected route."""

import json
from pathlib import Path
import subprocess

import pytest
import torch

from tools import probe_gradients
from tools.probe_gradients import (
    STEPS,
    assess_sweep,
    difference,
    difference_rows,
    gradient_at,
    observe,
    exact_step,
    one_sided_check,
    outcome,
    replay_gradient,
    replay_settings,
    valid_path,
    verdict,
    waveform_pair,
)
from torchzimtohrli import _filterbank, _perceptual, _resonator
from torchzimtohrli._api import distance_batch
from torchzimtohrli._api import _diagnose
from torchzimtohrli._filterbank import _coefficients, _flush, _initial_state, _process
from torchzimtohrli.functional import zimtohrli


@pytest.fixture(params=["cpu", "cuda"])
def gradient_device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip(
            "CUDA unavailable, CUDA gradient checks remain unmeasured: "
            "https://github.com/turian/torchzimtohrli/issues/8"
        )
    return request.param


def test_centered_slope_hides_a_kink_or_a_wrong_unperturbed_score():
    # The exact dyadic analytic control from directional-f32-v4. Every
    # recorded branch agrees, including at the undisclosed absolute value.
    def point(t, kink):
        return {"distance": 0.5 + t + 64 * t**2 + kink * abs(t), "branch": 0, "strict": True}

    original = point(0, 0)
    for kink in (0, 0.125, 0):
        rows = [difference(h, point(-h, kink), point(h, kink), 1.0, True) for h in STEPS]
        assert all(r["slope"] == r["projection"] == 1 for r in rows)
        check = one_sided_check(original, rows)
        assert check["extrapolated"] == 2 * kink
        assert verdict(original, rows) == ("UNRESOLVED" if kink else "AGREEMENT")
        reasons = assess_sweep(original, rows)["directional_reasons"]
        if kink:
            assert reasons == [{
                "gate": "one_sided", "h": STEPS[-1], "residual": 2 * kink, "budget": check["budget"]
            }]
        else:
            assert reasons == []

    # Keep all perturbations fixed and corrupt only the original observation.
    stale = dict(original, distance=original["distance"] + 2**-10)
    assert verdict(stale, rows) == "UNRESOLVED"
    assert verdict(dict(original, distance=float("nan")), rows) == "NONFINITE"
    assert verdict(original, rows) == "AGREEMENT"


def test_rounded_steps_cannot_certify_a_sweep():
    center = {"distance": 0.5, "branch": 0, "strict": True}

    def point(t):
        return dict(center, distance=0.5 + t)

    for exact, expected in ((True, "AGREEMENT"), (False, "INEXACT_DISPLACEMENT")):
        rows = [difference(h, point(-h), point(h), 1.0, exact) for h in STEPS]
        assert verdict(center, rows) == expected
    # On rounded steps a disagreeing projection is no mismatch either.
    wrong = [dict(r, projection=2.0) for r in rows]
    assert verdict(center, wrong) == "INEXACT_DISPLACEMENT"
    assert verdict(center, [dict(r, exact=True) for r in wrong]) == "MISMATCH"

    h = STEPS[-1]
    x = torch.tensor([0.5, 2.0**-100])
    for direction, expected in (
        ([1.0, 0.0], True),
        ([2.0**-14, 0.0], False),  # The small step rounds away above 1/2.
        ([0.0, 1.0], False),  # float64 also rounds 2**-100 + h.
    ):
        d = torch.tensor(direction)
        assert all(exact_step(x, s, d, x + s * d) for s in (-h, h)) is expected


def test_difference_rows_reports_a_rounded_step(monkeypatch):
    x = torch.tensor([0.25, 0.5])

    def linear(reference, moved, backend):
        distance = 0.5 + float((moved.double() - x.double()).sum())
        return {"distance": distance, "branch": 0, "strict": True}

    monkeypatch.setattr(probe_gradients, "observe", linear)
    # Above 1/2 the second entry's smallest step rounds away.
    for small, exact, expected in (
        (0.0, [True] * 4, "AGREEMENT"),
        (2.0**-14, [True, True, True, False], "INEXACT_DISPLACEMENT"),
    ):
        rows = difference_rows(x, x, torch.tensor([1.0, small]), torch.ones(2))
        assert [row["exact"] for row in rows] == exact
        assert verdict(linear(x, x, "torch"), rows) == expected


def test_sweep_reports_each_bad_step_without_promoting_an_unresolved_mismatch():
    center = {"distance": 0.5, "branch": {"scale": 1}, "strict": True}

    def point(t):
        return dict(center, distance=0.5 + t)

    flat = [difference(h, center, center, 0, True) for h in STEPS]
    report = assess_sweep(center, flat)
    assert report["directional_verdict"] == "UNRESOLVED"
    assert report["directional_reasons"] == [
        {"gate": "resolution_floor", "h": r["h"], "slope": 0, "floor": 4 * r["budget"]}
        for r in flat[-2:]
    ]

    rows = [difference(h, point(-h), point(h), 1, True) for h in STEPS]
    assert assess_sweep(center, rows)["directional_reasons"] == []
    # Replace both endpoints at the finest step with the same off-center score.
    bad = [*rows[:-1], difference(STEPS[-1], point(-2**-15), point(-2**-15), 1, True)]
    report = assess_sweep(center, bad)
    assert report["directional_verdict"] == "UNRESOLVED"
    reasons = report["directional_reasons"]
    assert [r["gate"] for r in reasons] == [
        "convergence", "one_sided", "resolution_floor", "projection"
    ]
    assert [r["residual"] for r in reasons if "residual" in r] == [-1, -0.25, 1]
    assert all(r["h"] == STEPS[-1] for r in reasons)

    # Keep all slopes fixed. A tie and a branch switch invalidate the calculus.
    bad[0] = dict(bad[0], minus=dict(bad[0]["minus"], strict=False))
    bad[-1] = dict(bad[-1], plus=dict(bad[-1]["plus"], branch={"scale": -1}))
    report = assess_sweep(center, bad)
    assert report["directional_verdict"] == "BRANCH_UNSTABLE"
    assert [
        (r["h"], r["side"], r["strict"], r["branch_changed"])
        for r in report["directional_reasons"]
    ] == [
        (STEPS[0], "minus", False, False), (STEPS[-1], "plus", True, True)
    ]
    bad[1] = dict(bad[1], projection=float("inf"))
    assert verdict(center, bad) == "NONFINITE"
    assert verdict(center, rows) == "AGREEMENT"


def test_matching_truncated_or_extended_paths_are_invalid():
    route = [[0, 0], [1, 1], [2, 1]]
    assert valid_path(route, 3, 4) and valid_path([[0, 0]], 1, 4)
    assert not valid_path(route[:-1], 3, 4)
    assert not valid_path(route + [[2, 2]], 3, 4)
    assert not valid_path([[0, 0], [2, 1]], 3, 4)


@pytest.mark.parametrize("field", ["indices", "maxima", "margins"])
@pytest.mark.parametrize("samples", [96, 1137])
def test_in_range_winner_and_margin_must_match_unscaled_bins(monkeypatch, field, samples):
    a, x = waveform_pair(samples)
    original = observe(a, x)
    if samples == 1137:
        assert original["branch"]["winners"][1] >= 128
    fingerprint = probe_gradients.scale_fingerprint

    def corrupt(*args):
        scale = fingerprint(*args)
        values = getattr(scale, field).clone()
        if field == "indices":
            # On multiple frames keep the winning band but lose the frame.
            if samples == 96:
                values[0, 1] += 1
            values[0, 1] %= 128
        else:
            values[0, 1] += 1
        return scale._replace(**{field: values})

    with monkeypatch.context() as patch:
        patch.setattr(probe_gradients, "scale_fingerprint", corrupt)
        with pytest.raises(RuntimeError, match="unscaled spectrogram"):
            observe(a, x)
    assert observe(a, x) == original


def test_seeded_direction_has_a_resolved_nonzero_response(gradient_device):
    report = probe_gradients.run(gradient_device, "signs-96")
    assert report["seed"] == 0 and report["conditioning"]["samples"] == 96
    assert report["direction_sha256"] == (
        "af9e0bca34fb027d42931072f757d030c5adb4db8548e2c66cd2b946b95aa3ff"
    )
    assert outcome(report)[0] == "PASS", outcome(report)
    assert report["directional_verdict"] == "AGREEMENT", report["steps"]
    assert report["directional_reasons"] == []
    assert report["descent"]["decreased"], report["descent"]
    # This control alters recorded projections only. The midpoint test below
    # disconnects an actual sample in the public scorer's graph.
    reversed_rows = [dict(row, projection=-row["projection"]) for row in report["steps"]]
    assert verdict(report["original"], reversed_rows) == "MISMATCH"
    assert verdict(report["original"], report["steps"]) == "AGREEMENT"


def test_cuda_driver_query_rejects_unusable_rows_and_recovers(monkeypatch):
    def query(*args, **kwargs):
        assert kwargs["stderr"] == probe_gradients.subprocess.DEVNULL
        return output

    monkeypatch.setattr(probe_gradients.subprocess, "check_output", query)
    for output in ("", "\n", "N/A\n", "620.70.06\ninvalid\n", "620.70.06\n620.73.04\n"):
        assert probe_gradients._cuda_driver_versions() is None
    output = "620.70.06\n 620.70.06 \n"
    assert probe_gradients._cuda_driver_versions() == ["620.70.06"] * 2


def test_gradient_cli_reason_priority_and_restoration(gradient_device, monkeypatch, capsys):
    # Keep the real public forward and VJP. Corrupt the sweep observations
    # only, so the CLI must retain their reasons alongside device blockers.
    def invoke(code, status, reason):
        actual = probe_gradients.main(["--device", gradient_device, "--case", "signs-96"])
        report = json.loads(capsys.readouterr().out)
        assert (actual, report["verdict"], report["reason"]) == (code, status, reason)
        assert report["device"] == gradient_device and report["case"] == "signs-96"
        return report

    measure = probe_gradients.difference_rows

    def corrupt(*args):
        rows = measure(*args)
        for row in rows:
            row["projection"] *= -1
        if tie:
            rows[-1]["plus"]["strict"] = False
        return rows

    with monkeypatch.context() as patch:
        patch.setattr(probe_gradients, "difference_rows", corrupt)
        patch.setattr(probe_gradients, "_cuda_driver_versions", lambda: None)
        tie = True
        reason = "CUDA driver version unavailable" if gradient_device == "cuda" else "BRANCH_UNSTABLE"
        blocked = invoke(2, "BLOCKED", reason)
        assert blocked["directional_verdict"] == "BRANCH_UNSTABLE"
        assert [(r["gate"], r["h"], r["side"]) for r in blocked["directional_reasons"]] == [
            ("branch", STEPS[-1], "plus")
        ]
        tie = False
        failed = invoke(1, "FAIL", "MISMATCH")
        assert [(r["gate"], r["h"]) for r in failed["directional_reasons"]] == [
            ("projection", h) for h in STEPS[-2:]
        ]
        if gradient_device == "cuda":
            assert blocked["cuda"]["driver_versions"] is failed["cuda"]["driver_versions"] is None

    restored = invoke(0, "PASS", "development splitmix64 probe only")
    assert restored["directional_verdict"] == "AGREEMENT"
    assert restored["directional_reasons"] == []
    for key in ("original", "direction_sha256", "gradient_sha256"):
        assert blocked[key] == failed[key] == restored[key]


def test_directional_sweep_detects_a_missing_gradient_and_a_changed_branch(
    gradient_device, monkeypatch
):
    # The quieter estimate increases the projection above the binary32
    # resolution floor at both fine steps without changing the branch.
    a, x = (v.to(gradient_device) for v in waveform_pair(96))
    x = x / 8
    original, gradient = gradient_at(a, x)
    assert gradient.device == x.device
    assert torch.isfinite(gradient).all() and gradient.abs().amax() > 0
    direction = x / x.abs().amax()
    rows = difference_rows(a, x, direction, gradient)
    assert verdict(original, rows) == "AGREEMENT", rows
    assert verdict(original, [dict(row, projection=0) for row in rows]) == "MISMATCH"
    # Swapping the unequal inputs reverses the pair scale branch.
    altered = [dict(rows[0], minus=observe(x, a)), *rows[1:]]
    assert verdict(original, altered) == "BRANCH_UNSTABLE"
    with pytest.raises(ValueError, match="incomplete"):
        verdict(original, rows[:-1])

    # Detaching only the two factors preserves every forward decision and
    # leaves a nonzero gradient. The directional check must still reject it.
    factors = _perceptual._factors
    with monkeypatch.context() as patch:
        patch.setattr(_perceptual, "_factors", lambda maxima: factors(maxima).detach())
        same, broken = gradient_at(a, x)
    assert same == original
    assert torch.isfinite(broken).all() and broken.abs().amax() > 0
    assert verdict(original, difference_rows(a, x, direction, broken)) == "MISMATCH"
    restored, replay = gradient_at(a, x)
    assert restored == original
    assert torch.equal(replay, gradient)


def test_midpoint_transient_detects_a_disconnection_hidden_from_gain(gradient_device):
    a, x = (v.to(gradient_device) for v in waveform_pair(96))
    x = x / 8
    middle = x.numel() // 2
    x[middle] = 0
    impulse = torch.zeros_like(x)
    impulse[middle] = 1

    def readout(*, detach_middle):
        preds = x.detach().requires_grad_()
        value = torch.where(impulse.bool(), preds.detach(), preds) if detach_middle else preds
        score = zimtohrli(preds=value, target=a)
        (g,) = torch.autograd.grad(score, preds)
        return observe(a, value, score), g

    original, gradient = readout(detach_middle=False)
    rows = difference_rows(a, x, impulse, gradient)
    assert verdict(original, rows) == "AGREEMENT", rows

    # Drop just the center sample from the graph of the predictions-first
    # scorer. The forward bytes and every term of a gain projection survive.
    same, broken = readout(detach_middle=True)
    assert same == original
    assert gradient[middle] != 0 and broken[middle] == 0
    assert torch.equal(gradient[impulse == 0], broken[impulse == 0])
    assert torch.equal(gradient * x, broken * x)
    assert torch.count_nonzero(broken) > 0
    # The actual float32 impulse chord has support only at the missing sample.
    assert verdict(original, difference_rows(a, x, impulse, broken)) == "MISMATCH"


def test_replay_settings_describe_the_current_device(gradient_device):
    settings = replay_settings(gradient_device)
    assert settings["device"] == gradient_device
    assert settings["deterministic_algorithms"] == torch.are_deterministic_algorithms_enabled()
    assert (
        settings["deterministic_warn_only"]
        == torch.is_deterministic_algorithms_warn_only_enabled()
    )
    assert settings["autocast_enabled"] == torch.is_autocast_enabled(gradient_device)
    assert settings["fp32_precision"] == getattr(torch.backends, "fp32_precision", None)
    if gradient_device == "cuda":
        assert settings["cudnn_deterministic"] == torch.backends.cudnn.deterministic
        assert settings["cudnn_benchmark"] == torch.backends.cudnn.benchmark
        assert settings["cuda_matmul_fp32_precision"] == getattr(
            torch.backends.cuda.matmul, "fp32_precision", None
        )
    else:
        assert "cudnn_deterministic" not in settings


def test_settings_change_during_backward_is_visible_after_replay(monkeypatch):
    a, x = waveform_pair(32)
    baseline = replay_settings("cpu")
    enabled = baseline["deterministic_algorithms"]
    score_fn = probe_gradients.zimtohrli

    def change_on_backward(estimate, reference):
        def change(_gradient):
            torch.use_deterministic_algorithms(not enabled, warn_only=True)

        estimate.register_hook(change)
        return score_fn(estimate, reference)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(probe_gradients, "zimtohrli", change_on_backward)
            _, _, snapshots = replay_gradient(a, x)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=baseline["deterministic_warn_only"])
    assert snapshots["settings"] == baseline
    assert snapshots["settings_after"]["deterministic_algorithms"] != enabled
    _, _, restored = replay_gradient(a, x)
    assert restored["settings"] == restored["settings_after"] == baseline


def test_same_device_repeatability_is_separate_from_cross_device_error():
    # Exercise report classification independently of device availability.
    settings = {"device": "cuda", "deterministic_warn_only": False}
    cpu = dict(settings, device="cpu")
    comparison = {"conditioning": {"nonfinite": 0}, "residual": {"linf": 0.0}}
    report = {
        "device": "cuda", "cuda": {"driver_versions": ["control"]},
        "settings": settings, "direction": "gain", "directional_verdict": "AGREEMENT",
        "descent": {"decreased": True},
        "cpu": dict(comparison, residual={"linf": 0.125}, settings=cpu, settings_after=cpu.copy()),
        "repeat": dict(
            comparison, settings=settings.copy(), settings_after=settings.copy(), identical=True
        ),
    }
    assert outcome(report)[0] == "PASS"
    unresolved = dict(report, directional_verdict="UNRESOLVED")
    for key in ("settings", "settings_after"):
        report["repeat"][key]["deterministic_warn_only"] = True
        assert outcome(report) == ("BLOCKED", "same-device settings changed on replay")
        assert outcome(unresolved) == outcome(report)
        failed_step = dict(report, descent={"decreased": False})
        assert outcome(failed_step) == ("FAIL", "bounded decrease or unchanged replay failed")
        report["repeat"][key]["deterministic_warn_only"] = False
        assert outcome(report)[0] == "PASS"
        assert outcome(unresolved) == ("BLOCKED", "UNRESOLVED")
    report["cpu"]["settings_after"]["deterministic_warn_only"] = True
    assert outcome(report) == ("BLOCKED", "CPU settings changed on cross-device replay")
    report["cpu"]["settings_after"] = cpu
    assert outcome(report)[0] == "PASS"
    report["cuda"]["driver_versions"] = None
    assert outcome(report) == ("BLOCKED", "CUDA driver version unavailable")
    assert outcome(unresolved) == outcome(report)
    report["repeat"]["identical"] = False
    assert outcome(report) == ("BLOCKED", "same-device gradient changed on replay")
    assert outcome(unresolved) == outcome(report)
    assert outcome(dict(report, directional_verdict="MISMATCH")) == ("FAIL", "MISMATCH")
    report["repeat"]["identical"] = True
    report["cuda"]["driver_versions"] = ["control"]
    assert outcome(report)[0] == "PASS"


def test_public_vjp_stays_in_one_channel_across_batch_permutation_and_chunking(gradient_device):
    a, x = (v.to(gradient_device) for v in waveform_pair(96))
    silence = torch.zeros_like(a)
    reference = torch.stack((a, x, silence, a)).reshape(2, 2, -1)
    estimate = torch.stack((x, a, silence, a / 2)).reshape(2, 2, -1)
    _, alone = gradient_at(a, x)
    assert torch.isfinite(alone).all() and alone.abs().amax() > 0
    for order in ([0, 1], [1, 0]):
        lane = order.index(0)
        ref = reference[order]
        est = estimate[order].requires_grad_()
        scores = distance_batch(ref, est, reduction="none")
        (g,) = torch.autograd.grad(scores[lane, 0], est)
        assert torch.isfinite(g).all()
        assert not g[1 - lane].count_nonzero() and not g[lane, 1].count_nonzero()
        torch.testing.assert_close(g[lane, 0], alone)
        replay = _diagnose(ref, est, chunk_size=17)
        torch.testing.assert_close(replay.distances, scores)
        (chunked,) = torch.autograd.grad(replay.distances[lane, 0], est)
        torch.testing.assert_close(chunked, g)

        # Pass a strided prediction to the predictions-first interface.
        # Only the even samples belong to the input view.
        storage = estimate[order].repeat_interleave(2, dim=-1).requires_grad_()
        values = zimtohrli(preds=storage[..., ::2], target=ref)
        assert values.device == storage.device
        torch.testing.assert_close(values, scores)
        (owned,) = torch.autograd.grad(values[lane, 0], storage)
        assert not owned[..., 1::2].count_nonzero()
        assert not owned[1 - lane].count_nonzero() and not owned[lane, 1].count_nonzero()
        torch.testing.assert_close(owned[lane, 0, ::2], alone)


def _detach_state(state):
    return type(state)(*(v.detach() if torch.is_tensor(v) else v for v in state))


def test_late_energy_sees_an_earlier_drive_unless_we_detach_state():
    # A supplied drive isolates rotator history from the parallel FIR and IIR.
    drive = torch.zeros(1, 568)
    drive[0, 511] = 0.5
    drive.requires_grad_()
    coeff = _coefficients(drive.device)
    _, state = _process(drive[:, :564], _initial_state(drive, coeff), coeff)
    broken = _detach_state(state)

    def late(carry):
        _, tail = _process(drive[:, 564:], carry, coeff)
        return _flush(tail)[0][0, 63]

    baseline, detached = late(state), late(broken)
    assert baseline == detached and baseline > 0
    (connected,) = torch.autograd.grad(baseline, drive)
    (disconnected,) = torch.autograd.grad(detached, drive)
    # Energy is quadratic in the lone input. At x=0.5, dE/dx = 4E.
    torch.testing.assert_close(connected[0, 511], 4 * baseline, rtol=1e-4, atol=0)
    assert disconnected[0, 511] == 0
    _, restored = _process(drive[:, :564], _initial_state(drive, coeff), coeff)
    (replayed,) = torch.autograd.grad(late(restored), drive)
    assert torch.equal(replayed, connected)


def test_waveform_impulse_reaches_the_last_frame_through_the_chunk_carry(monkeypatch):
    estimate = torch.zeros(1, 1, 565)
    estimate[0, 0, 511] = 0.5
    estimate.requires_grad_()
    reference = torch.zeros_like(estimate)

    def readout():
        trace = _diagnose(reference, estimate, chunk_size=564)
        energy = trace.energy[1, 1, 63]  # estimate lane, last frame, one band
        (gradient,) = torch.autograd.grad(energy, estimate)
        return energy.detach(), gradient[0, 0, 511]

    # The two FIRs and both recurrences are linear before squaring. Thus
    # E(x) = k*x² for this isolated sample and E'(0.5) = 4*E(0.5).
    energy, slope = readout()
    assert energy > 0
    torch.testing.assert_close(slope, 4 * energy, rtol=1e-4, atol=0)

    # Only one sample remains. Its drive enters the first accumulator too
    # late to contribute to this frame, isolating the state at the cut.
    def with_fault(*, reset):
        def process(chunk, state, coeff):
            if chunk.shape[1] == 1:
                state = _initial_state(chunk, coeff) if reset else _detach_state(state)
            return _process(chunk, state, coeff)

        with monkeypatch.context() as patch:
            patch.setattr(_filterbank, "_process", process)
            # A detach is visible only to the recorded graph.
            patch.setattr(_resonator, "_plain_reverse", lambda *tensors: False)
            return readout()

    detached, lost = with_fault(reset=False)
    assert detached == energy and lost == 0
    reset, lost = with_fault(reset=True)
    assert reset == 0 and lost == 0
    assert readout() == (energy, slope)


def test_silence_is_a_tie_diagnostic(gradient_device):
    x = torch.zeros(32, device=gradient_device)
    result, g = gradient_at(x, x)
    assert not result["strict"]
    assert result["branch"]["scale"] == 0
    assert torch.isfinite(g).all() and not g.count_nonzero()
    report = assess_sweep(result, difference_rows(x, x, torch.ones_like(x), g))
    assert report["directional_verdict"] == "BRANCH_UNSTABLE"
    assert report["directional_reasons"][0]["side"] == "original"


@pytest.mark.parametrize("case", ["signs-96", "signs-1137", "gain-1137"])
@pytest.mark.parametrize("plant", [None, "negated", "halved", "changes on replay"])
def test_ci_gate_rejects_a_planted_gradient(monkeypatch, capsys, case, plant):
    real, calls = probe_gradients.zimtohrli, []

    def planted(x, reference, **kwargs):
        if x.requires_grad and plant:
            calls.append(1)
            scale = {"negated": -1.0, "halved": 0.5}.get(plant, 1 + 1e-4 * len(calls))
            x.register_hook(lambda g: g * scale)
        return real(x, reference, **kwargs)

    monkeypatch.setattr(probe_gradients, "zimtohrli", planted)
    status = probe_gradients.main(["--device", "cpu", "--case", case])
    gate = subprocess.run(
        ["jq", "-e", "-c", "--arg", "probe", case, "--argjson", "code", str(status),
         "-f", Path(__file__).parents[1] / "tools/probe_gate.jq"],
        input=capsys.readouterr().out, text=True, capture_output=True,
    )
    # The gain direction's slope is below its own error budget, so it cannot tell half
    # the gradient from all of it. signs-1137 catches that on the same waveforms.
    accepted = plant is None or (case, plant) == ("gain-1137", "halved")
    assert (gate.returncode == 0) == accepted, (status, gate.stdout, gate.stderr)
