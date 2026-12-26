"""Runtime safety guards: torch.amp.autocast, Apple Silicon MPS, and strict input-domain ULP/NaN audit."""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.autograd.forward_ad as forward_ad
from torch.utils.checkpoint import CheckpointError, checkpoint

from torchzimtohrli import _inputs, zimtohrli, zimtohrli_details, zimtohrli_to_mos
from torchzimtohrli._api import distance, distance_batch

_HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
_MPS = pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    reason="MPS unavailable",
)

_MIN_SUBNORMAL = float(np.nextafter(np.float32(0.0), np.float32(1.0)))  # 2^-149
_MAX_SUBNORMAL = float(np.nextafter(np.float32(2.0**-126), np.float32(0.0)))  # 2^-126 - 2^-149
_ONE_MINUS_ULP = float(np.nextafter(np.float32(1.0), np.float32(0.0)))  # 1 - 2^-24
_ONE_PLUS_ULP = float(np.nextafter(np.float32(1.0), np.float32(2.0)))  # 1 + 2^-23
_PCM16_MAX = 32767.0 / 32768.0


def _stereo_pair(samples: int, *, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(366)
    t = torch.arange(samples, dtype=torch.float32)
    ref = torch.stack((
        0.7 * torch.sin(2 * math.pi * 440.0 * t / 48_000.0),
        torch.rand(samples, generator=g) * 1.6 - 0.8,
    ))
    est = torch.stack((
        (ref[0].roll(13) * 0.85).clamp(-1.0, 1.0),
        (ref[1] * 0.6 + 0.1 * torch.sin(2 * math.pi * 1000.0 * t / 48_000.0)).clamp(-1.0, 1.0),
    ))
    return ref.to(device), est.to(device)


# ---------------------------------------------------------------------------
# 1. torch.amp.autocast safety (CPU and CUDA, forward + backward + metric)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("amp_dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_cpu_autocast_has_zero_drift_and_preserves_gradients_and_metric(amp_dtype: torch.dtype):
    ref, est = _stereo_pair(700, device="cpu")
    ref_b, est_b = ref.unsqueeze(0), est.unsqueeze(0)

    base_z = zimtohrli(est, ref)
    base_det = zimtohrli_details(reference=ref, degraded=est, channel_dim=-2, channel_reduction="rms")
    base_d = {r: distance(ref, est, reduction=r) for r in ("mean", "rms", "none")}
    base_db = {r: distance_batch(ref_b, est_b, reduction=r) for r in ("mean", "rms", "none")}

    est_base_grad = est.clone().requires_grad_()
    zimtohrli(est_base_grad, ref).sum().backward()
    assert est_base_grad.grad is not None
    base_grad = est_base_grad.grad.clone()

    probe_a = torch.ones((4, 4), dtype=torch.float32)
    probe_b = torch.ones((4, 4), dtype=torch.float32)

    est_amp = est.clone().requires_grad_()
    with torch.amp.autocast("cpu", dtype=amp_dtype):
        # Positive control: autocast actually lowers matmul inside the context.
        assert torch.mm(probe_a, probe_b).dtype == amp_dtype
        assert torch.is_autocast_enabled("cpu")

        amp_z = zimtohrli(est_amp, ref)
        amp_det = zimtohrli_details(reference=ref, degraded=est, channel_dim=-2, channel_reduction="rms")
        amp_mos = zimtohrli_to_mos(base_det.distance)
        amp_d = {r: distance(ref, est, reduction=r) for r in ("mean", "rms", "none")}
        amp_db = {r: distance_batch(ref_b, est_b, reduction=r) for r in ("mean", "rms", "none")}
        amp_z.sum().backward()

        # Caller autocast must remain active and unaltered after scoring.
        assert torch.is_autocast_enabled("cpu")
        assert torch.mm(probe_a, probe_b).dtype == amp_dtype

    assert amp_z.dtype == torch.float32
    assert torch.equal(amp_z.detach(), base_z)
    assert torch.equal(amp_det.distance, base_det.distance)
    assert torch.equal(amp_det.mos, base_det.mos)
    assert torch.equal(amp_det.channel_distances, base_det.channel_distances)
    assert torch.equal(amp_mos, base_det.mos)
    assert est_amp.grad is not None and torch.equal(est_amp.grad, base_grad)
    for r in ("mean", "rms", "none"):
        assert amp_d[r].dtype == torch.float32 and torch.equal(amp_d[r], base_d[r]), r
        assert amp_db[r].dtype == torch.float32 and torch.equal(amp_db[r], base_db[r]), r

    if _HAS_TORCHMETRICS:
        from torchzimtohrli import Zimtohrli

        base_metric = Zimtohrli()
        base_metric.update(est[:1], ref[:1])
        base_batch = base_metric(est[1:], ref[1:])
        base_mean = base_metric.compute()

        amp_metric = Zimtohrli()
        with torch.amp.autocast("cpu", dtype=amp_dtype):
            amp_metric.update(est[:1], ref[:1])
            amp_batch = amp_metric(est[1:], ref[1:])
            amp_mean = amp_metric.compute()

        assert amp_batch.dtype == torch.float32 and torch.equal(amp_batch, base_batch)
        assert amp_mean.dtype == torch.float32 and torch.equal(amp_mean, base_mean)
        assert amp_metric.sum_distance.dtype == torch.float64
        assert amp_metric.total.dtype == torch.int64
        assert torch.equal(amp_metric.sum_distance, base_metric.sum_distance)


@_CUDA
@pytest.mark.parametrize("amp_dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_cuda_autocast_has_zero_drift_across_fused_eager_grad_and_metric(amp_dtype: torch.dtype):
    # Use 4096 samples so backend="auto" exercises the fused NVRTC CUDA kernels.
    ref, est = _stereo_pair(4096, device="cuda")
    ref_b, est_b = ref.unsqueeze(0), est.unsqueeze(0)

    base_auto = zimtohrli(est, ref, backend="auto")
    base_torch = zimtohrli(est, ref, backend="torch")
    base_fused = zimtohrli(est, ref, backend="cuda_fused")
    base_d = {r: distance(ref, est, reduction=r) for r in ("mean", "rms", "none")}
    base_db = {r: distance_batch(ref_b, est_b, reduction=r) for r in ("mean", "rms", "none")}

    short_ref, short_est = ref[:, :512].contiguous(), est[:, :512].contiguous()
    est_base_grad = short_est.clone().requires_grad_()
    zimtohrli(est_base_grad, short_ref).sum().backward()
    assert est_base_grad.grad is not None
    base_grad = est_base_grad.grad.clone()

    probe_a = torch.ones((4, 4), device="cuda", dtype=torch.float32)
    probe_b = torch.ones((4, 4), device="cuda", dtype=torch.float32)

    est_amp_grad = short_est.clone().requires_grad_()
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        assert torch.mm(probe_a, probe_b).dtype == amp_dtype
        assert torch.is_autocast_enabled("cuda")

        amp_auto = zimtohrli(est, ref, backend="auto")
        amp_torch = zimtohrli(est, ref, backend="torch")
        amp_fused = zimtohrli(est, ref, backend="cuda_fused")
        amp_d = {r: distance(ref, est, reduction=r) for r in ("mean", "rms", "none")}
        amp_db = {r: distance_batch(ref_b, est_b, reduction=r) for r in ("mean", "rms", "none")}
        zimtohrli(est_amp_grad, short_ref).sum().backward()

        assert torch.is_autocast_enabled("cuda")
        assert torch.mm(probe_a, probe_b).dtype == amp_dtype

    assert torch.equal(amp_auto, base_auto)
    assert torch.equal(amp_torch, base_torch)
    assert torch.equal(amp_fused, base_fused)
    assert est_amp_grad.grad is not None and torch.equal(est_amp_grad.grad, base_grad)
    for r in ("mean", "rms", "none"):
        assert amp_d[r].dtype == torch.float32 and torch.equal(amp_d[r], base_d[r]), r
        assert amp_db[r].dtype == torch.float32 and torch.equal(amp_db[r], base_db[r]), r

    if _HAS_TORCHMETRICS:
        from torchzimtohrli import Zimtohrli

        base_metric = Zimtohrli(backend="auto").to("cuda")
        base_metric.update(est[:1], ref[:1])
        base_batch = base_metric(est[1:], ref[1:])
        base_mean = base_metric.compute()

        amp_metric = Zimtohrli(backend="auto").to("cuda")
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            amp_metric.update(est[:1], ref[:1])
            amp_batch = amp_metric(est[1:], ref[1:])
            amp_mean = amp_metric.compute()

        assert amp_batch.dtype == torch.float32 and torch.equal(amp_batch, base_batch)
        assert amp_mean.dtype == torch.float32 and torch.equal(amp_mean, base_mean)
        assert amp_metric.sum_distance.dtype == torch.float64
        assert amp_metric.total.dtype == torch.int64
        assert torch.equal(amp_metric.sum_distance, base_metric.sum_distance)


# ---------------------------------------------------------------------------
# 2. Apple Silicon MPS actionable ValueError guard
# ---------------------------------------------------------------------------


def test_mps_tensors_raise_actionable_value_error_across_public_apis():
    class _FakeMpsTensor(torch.Tensor):
        @property
        def device(self) -> torch.device:
            return torch.device("mps", 0)

    wave = torch.zeros((64,), dtype=torch.float32).as_subclass(_FakeMpsTensor)
    batch = torch.zeros((1, 1, 64), dtype=torch.float32).as_subclass(_FakeMpsTensor)
    pattern = r"CPU or CUDA.*MPS.*unsupported.*\.cpu\(\)"

    with pytest.raises(ValueError, match=pattern):
        zimtohrli(wave, wave)
    with pytest.raises(ValueError, match=pattern):
        zimtohrli_details(reference=wave, degraded=wave)
    with pytest.raises(ValueError, match=pattern):
        distance(wave, wave)
    with pytest.raises(ValueError, match=pattern):
        distance_batch(batch, batch)

    if _HAS_TORCHMETRICS:
        from torchzimtohrli import Zimtohrli

        metric = Zimtohrli()
        with pytest.raises(ValueError, match=pattern):
            metric.update(wave, wave)
        with pytest.raises(ValueError, match=pattern):
            metric(wave, wave)
        assert metric.total.item() == 0
        assert metric.sum_distance.item() == 0.0


@_MPS
def test_real_mps_tensors_raise_actionable_value_error():
    wave = torch.zeros((64,), dtype=torch.float32, device="mps")
    pattern = r"CPU or CUDA.*MPS.*unsupported.*\.cpu\(\)"
    with pytest.raises(ValueError, match=pattern):
        zimtohrli(wave, wave)
    with pytest.raises(ValueError, match=pattern):
        zimtohrli_details(reference=wave, degraded=wave)
    with pytest.raises(ValueError, match=pattern):
        distance(wave, wave)


# ---------------------------------------------------------------------------
# 3. Strict NaN / +-Inf / +-(1 + 1 ULP) input guard audit (verifyzimtohrli#366)
# ---------------------------------------------------------------------------


def _payload_nan(device: str) -> torch.Tensor:
    return torch.tensor(0x7FC0_0001, dtype=torch.int32, device=device).view(torch.float32)


def _devices() -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def test_planted_control_naive_abs_max_has_nan_hole_while_check_samples_rejects():
    """Verify why abs().max() > 1 alone is unsound on NaN while _check_samples fails closed."""
    x = torch.zeros(64, dtype=torch.float32)
    x[17] = float("nan")
    assert not bool((x.abs().max() > 1.0).item()), "planted control: NaN > 1 is False"
    with pytest.raises(ValueError, match="finite samples"):
        _inputs._check_samples("estimate", x)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=_CUDA),
])
def test_valid_boundary_and_subnormal_values_accepted(device: str):
    # Accepted exact boundary values from verifyzimtohrli#366:
    # +-1.0, +-0.0, smallest subnormal +-2^-149, max subnormal +-(2^-126 - 2^-149),
    # +-32767/32768, and +-(1 - 2^-24).
    length = 4096 if device == "cuda" else 64
    valid_scalars = (
        1.0,
        -1.0,
        0.0,
        -0.0,
        _MIN_SUBNORMAL,
        -_MIN_SUBNORMAL,
        _MAX_SUBNORMAL,
        -_MAX_SUBNORMAL,
        _PCM16_MAX,
        -_PCM16_MAX,
        _ONE_MINUS_ULP,
        -_ONE_MINUS_ULP,
    )
    waves = torch.stack([
        torch.full((length,), value, dtype=torch.float32, device=device)
        for value in valid_scalars
    ])
    # Also pack all boundary values together into a single mixed waveform.
    mixed = torch.zeros((length,), dtype=torch.float32, device=device)
    mixed[: len(valid_scalars)] = torch.tensor(valid_scalars, dtype=torch.float32, device=device)
    waves = torch.cat((waves, mixed.unsqueeze(0)), dim=0)

    id_scores = zimtohrli(waves, waves.clone())
    assert torch.isfinite(id_scores).all()
    assert id_scores.eq(0.0).all()

    zero_scores = zimtohrli(waves, torch.zeros_like(waves))
    assert torch.isfinite(zero_scores).all()
    assert (zero_scores >= 0.0).all() and (zero_scores <= 1.0).all()

    dist_val = distance(mixed, torch.zeros_like(mixed))
    assert torch.isfinite(dist_val).all() and 0.0 <= dist_val.item() <= 1.0
    batch_val = distance_batch(waves[:2, None, :], torch.zeros_like(waves[:2, None, :]))
    assert torch.isfinite(batch_val).all()


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=_CUDA),
])
@pytest.mark.parametrize("bad_kind,expected_match", [
    ("plus_one_ulp", "samples must lie in \\[-1, 1\\]"),
    ("minus_one_ulp", "samples must lie in \\[-1, 1\\]"),
    ("nan", "must contain only finite samples"),
    ("neg_nan", "must contain only finite samples"),
    ("payload_nan", "must contain only finite samples"),
    ("pos_inf", "must contain only finite samples"),
    ("neg_inf", "must contain only finite samples"),
])
def test_strict_rejection_of_nonfinite_and_one_ulp_beyond_range(
    device: str, bad_kind: str, expected_match: str
):
    # Use 4096 samples on CUDA so backend="auto" would otherwise route to cuda_fused.
    length = 4096 if device == "cuda" else 64
    clean = torch.linspace(-1.0, 1.0, length, dtype=torch.float32, device=device)

    bad_values = {
        "plus_one_ulp": torch.tensor(_ONE_PLUS_ULP, dtype=torch.float32, device=device),
        "minus_one_ulp": torch.tensor(-_ONE_PLUS_ULP, dtype=torch.float32, device=device),
        "nan": torch.tensor(float("nan"), dtype=torch.float32, device=device),
        "neg_nan": torch.tensor(-float("nan"), dtype=torch.float32, device=device),
        "payload_nan": _payload_nan(device),
        "pos_inf": torch.tensor(float("inf"), dtype=torch.float32, device=device),
        "neg_inf": torch.tensor(-float("inf"), dtype=torch.float32, device=device),
    }
    bad_scalar = bad_values[bad_kind]

    # Check first, middle, and final positions, on both contiguous and strided tensors,
    # for both estimate (preds) and reference (target) roles.
    for pos in (0, length // 2, length - 1):
        poisoned = clean.clone()
        poisoned[pos] = bad_scalar

        with pytest.raises(ValueError, match=expected_match):
            zimtohrli(poisoned, clean)
        with pytest.raises(ValueError, match=expected_match):
            zimtohrli(clean, poisoned)

    # Also verify non-contiguous strided slice and reference-first helpers.
    packed = torch.stack((clean, clean), dim=-1)
    packed[length // 2, 0] = bad_scalar
    strided_bad = packed[:, 0]
    assert not strided_bad.is_contiguous()

    with pytest.raises(ValueError, match=expected_match):
        zimtohrli(strided_bad, clean)
    with pytest.raises(ValueError, match=expected_match):
        distance(clean, strided_bad)
    with pytest.raises(ValueError, match=expected_match):
        distance_batch(clean[None, None], strided_bad[None, None])


def test_autocast_disabled_scoring_keeps_torch_dynamo_unloaded():
    """Verify eager scoring outside and inside autocast does not import torch._dynamo."""
    script = r"""
import sys
import torch
import torchzimtohrli
from torchzimtohrli import zimtohrli, zimtohrli_details
from torchzimtohrli._api import distance, distance_batch

assert "torch._dynamo" not in sys.modules
ref = torch.linspace(-0.5, 0.5, 64, dtype=torch.float32)
est = (ref * 0.7).contiguous()
base = zimtohrli(est, ref)
assert "torch._dynamo" not in sys.modules
with torch.amp.autocast("cpu", dtype=torch.bfloat16):
    amp_z = zimtohrli(est, ref)
    amp_det = zimtohrli_details(reference=ref, degraded=est)
    amp_d = distance(ref, est)
    amp_db = distance_batch(ref[None, None], est[None, None])
assert torch.equal(amp_z, base)
assert torch.equal(amp_det.distance, base)
assert torch.isfinite(amp_d).all() and torch.isfinite(amp_db).all()
assert "torch._dynamo" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# Forward mode over the backward pass of a checkpoint (PyTorch's error, see docs/api.md)
# ---------------------------------------------------------------------------


def _checkpoint(region):  # every checkpoint option at its default
    return lambda *args: checkpoint(region, *args, use_reentrant=False)


def _nested_checkpoints(reference, estimate):
    """Two checkpoints inside a third, fed our score. Returns a gradient function."""
    weight = torch.tensor(1.0, requires_grad=True)
    first = _checkpoint(lambda d, w: d.sin() + w)
    second = _checkpoint(lambda d, w: d.sin() + w.sin())

    def outer(e, w):
        d = zimtohrli(e, reference).sum()
        return first(d, w) + second(d, w)

    out = _checkpoint(outer)(estimate, weight)
    right = 1 + weight.detach().cos()
    return (lambda c: torch.autograd.grad(out, weight, c)[0]), right


def _penalty_in_one_checkpoint(reference, estimate):
    """One checkpoint with a gradient penalty taken at a detached point."""
    weight = torch.ones_like(reference, requires_grad=True)

    def region(e, w):
        point = e.detach()
        point.requires_grad = True
        slope = torch.autograd.grad(zimtohrli(point, reference).sum(), point, create_graph=True)[0]
        return (w * slope).square().sum() + (w * e).sin().sum()

    right = torch.autograd.grad(region(estimate, weight), weight)[0]
    out = _checkpoint(region)(estimate, weight)
    return (lambda c: torch.autograd.grad(out, weight, c)[0]), right


# The first release, per trigger and transform, that returns a wrong value
# instead of raising. TorchVersion orders pre-releases before the release.
_WRONG_FROM = {
    (_nested_checkpoints, "jvp"): "2.5",
    (_nested_checkpoints, "jacfwd"): "2.12",
    (_penalty_in_one_checkpoint, "jvp"): "2.5",
    (_penalty_in_one_checkpoint, "jacfwd"): "2.5",
}


@pytest.mark.parametrize("pullback", ["backward", "dual_level", "jvp", "jacfwd"])
@pytest.mark.parametrize("trigger", [_nested_checkpoints, _penalty_in_one_checkpoint])
def test_checkpoints_give_the_documented_derivative(trigger, pullback):
    gen = torch.Generator().manual_seed(3)
    reference = torch.rand((1, 64), generator=gen) * 1.6 - 0.8
    estimate = (reference * 0.5).requires_grad_()
    row, right = trigger(reference, estimate)
    one = torch.tensor(1.0)

    if pullback == "backward":
        assert torch.allclose(row(one), right)
    elif pullback == "dual_level":
        with forward_ad.dual_level():
            tangent = forward_ad.unpack_dual(row(forward_ad.make_dual(one, one))).tangent
        assert torch.allclose(tangent, right)
    else:
        forward = {
            "jvp": lambda: torch.func.jvp(row, (one,), (one,))[1],
            "jacfwd": lambda: torch.func.jacfwd(row)(one),
        }[pullback]
        if torch.__version__ < _WRONG_FROM[trigger, pullback]:
            with pytest.raises(RuntimeError):
                forward()
        elif trigger is _penalty_in_one_checkpoint and torch.__version__ >= "2.12":
            # Our adjoints save fewer tensors than the recorded operations, which
            # forward mode makes this recomputation use. The checkpoint notices.
            with pytest.raises(CheckpointError):
                forward()
        else:
            # PyTorch returns a wrong value. If it stops, revisit the note in docs/api.md.
            assert (forward() - right).norm() > 0.1 * right.norm()
