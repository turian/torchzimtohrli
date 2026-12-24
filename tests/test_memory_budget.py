"""Pin saved-for-backward storage per channel-second in CPU CI with negative controls.

Saved-tensor hooks measure the recorded graph, which we select and show to them.
We measure the adjoint, which CPU gradients use, by reading its graph.

Tracks https://github.com/turian/torchzimtohrli/issues/251: neither CPU CI nor the
CUDA stress suite previously guarded training-time saved-for-backward storage in
torchzimtohrli.
"""

import inspect
import json
import math
import weakref
from unittest.mock import patch

import pytest
import torch

from torchzimtohrli import _filterbank, _resonator
from torchzimtohrli._api import distance_batch
from torchzimtohrli._inputs import _MAX_GRAD_LANE_SAMPLES
from torchzimtohrli._perceptual import spectrogram_steps

RATE = 48_000
BATCH_SIZE = 2
CHANNELS = 2
SAMPLES = 4_096
CHANNEL_SECONDS = (BATCH_SIZE * CHANNELS * SAMPLES) / float(RATE)
MIB = float(2**20)

# Upper bound on deduplicated live saved-for-backward tensor storage per
# channel-second (excluding caller input storages), derived directly from this
# test's own measurement at base commit c5b7bd9 on the [2, 2, 4_096] stereo
# batch fixture (B*C*T = 16,384 = _MAX_GRAD_LANE_SAMPLES, 128/375 = 0.341333
# channel-seconds, 8 spectrogram frames) under the weakref live-storage counting
# rule (Torch 2.14.1, Linux x86-64 CPU):
# - live path (reference fixed, estimate.requires_grad=True):
#   38,523,940 bytes (36.7393 MiB, 107.6346 MiB/ch-s)
# - negative control (differentiable filterbank decay retaining first and second
#   accumulators alongside third, bitwise identical scores):
#   105,616,452 bytes (100.7237 MiB, 295.0890 MiB/ch-s; 2.7416x live)
# A 125.0 MiB/ch-s ceiling (44,739,242 bytes on this fixture) leaves 16.13%
# headroom (+6,215,302 bytes) above current main for minor PyTorch autograd
# differences, while failing any increase above 16.13% (including +33%
# regressions, widening per-sample filterbank states to float64, or retaining
# extra recurrence states).
# Note: _score currently concatenates reference and estimate before drive and
# frame_energy, so a future split that evaluates reference under torch.no_grad()
# will lower live storage well below this ceiling while the negative control
# still exceeds 125.0 MiB/ch-s.
MAX_SAVED_MIB_PER_CHANNEL_SECOND = 125.0


def _stereo_batch_fixture() -> tuple[torch.Tensor, torch.Tensor]:
    """Build a deterministic [2, 2, 4_096] stereo pair with interior distances."""
    assert BATCH_SIZE * CHANNELS * SAMPLES == _MAX_GRAD_LANE_SAMPLES
    g = torch.Generator().manual_seed(251)
    t = torch.arange(SAMPLES, dtype=torch.float32) / RATE
    freqs = torch.tensor(
        [[[440.0], [660.0]], [[554.37], [880.0]]], dtype=torch.float32
    )
    harmonics = torch.tensor(
        [[[1_320.0], [1_980.0]], [[1_663.1], [2_640.0]]], dtype=torch.float32
    )
    phases = torch.tensor(
        [[[0.0], [0.7]], [[1.4], [2.1]]], dtype=torch.float32
    )
    ref_tones = 0.35 * torch.sin(math.tau * freqs * t + phases) + 0.18 * torch.sin(
        math.tau * harmonics * t
    )
    ref_noise = 0.08 * torch.randn(
        (BATCH_SIZE, CHANNELS, SAMPLES), generator=g, dtype=torch.float32
    )
    reference = (ref_tones + ref_noise).clamp(-1.0, 1.0)

    est_shift = reference.roll(shifts=37, dims=-1) * 0.65
    est_distort = 0.22 * torch.sin(
        math.tau * (freqs * 1.15) * t + phases + 0.5
    ) + 0.12 * torch.randn(
        (BATCH_SIZE, CHANNELS, SAMPLES), generator=g, dtype=torch.float32
    )
    estimate = (est_shift + est_distort).clamp(-1.0, 1.0)
    return reference, estimate


def _measure_saved_storage(
    fn, *, exclude_tensors: tuple[torch.Tensor, ...] = ()
) -> tuple[int, torch.Tensor, set[int]]:
    """Return (saved_bytes, output, live_ptrs) for tensors retained for backward.

    We keep weak references to packed tensors so only tensors still live in the
    returned autograd graph are counted, deduplicate by
    untyped_storage().data_ptr() so views of one storage count once, and exclude
    caller input storages from the byte total.
    """
    exclude_ptrs = {t.detach().untyped_storage().data_ptr() for t in exclude_tensors}
    live: weakref.WeakValueDictionary[int, torch.Tensor] = weakref.WeakValueDictionary()

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        saved = tensor.detach()
        live[id(saved)] = saved
        return saved

    recorded = {"_plain_reverse": lambda *tensors: False}
    with (
        patch.multiple(_filterbank, **recorded),
        # The front end hides what it saves from hooks that it detects.
        patch.multiple(_resonator, _saved_tensors_hooks_active=lambda: False, **recorded),
        torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor),
    ):
        out = fn()

    stores: dict[int, int] = {}
    for tensor in live.values():
        storage = tensor.untyped_storage()
        ptr = storage.data_ptr()
        if storage.nbytes() > 0:
            stores[ptr] = storage.nbytes()
    live_ptrs = set(stores)
    saved_bytes = sum(
        nbytes for ptr, nbytes in stores.items() if ptr not in exclude_ptrs
    )
    return saved_bytes, out, live_ptrs


def test_saved_backward_storage_within_budget_and_negative_control():
    """Verify saved-for-backward storage stays within budget and the negative control fails it."""
    reference, estimate = _stereo_batch_fixture()
    assert spectrogram_steps(SAMPLES) == 8
    assert not reference.requires_grad
    assert reference.grad_fn is None

    # Live training path: reference is fixed (requires_grad=False) and estimate
    # requires gradients. Saved storage must stay within the ceiling while
    # backward produces finite nonzero gradients on every lane and leaves
    # reference untouched.
    x_live = estimate.clone().requires_grad_(True)
    live_bytes, live_scores, live_ptrs = _measure_saved_storage(
        lambda: distance_batch(reference, x_live, reduction="none"),
        exclude_tensors=(reference, x_live),
    )
    live_mib_per_ch_s = live_bytes / MIB / CHANNEL_SECONDS
    live_scores_detached = live_scores.detach().clone()

    live_scores.sum().backward()
    assert not reference.requires_grad
    assert reference.grad_fn is None
    assert reference.grad is None
    assert reference.untyped_storage().data_ptr() not in live_ptrs

    assert x_live.grad is not None
    grad_finite = bool(torch.isfinite(x_live.grad).all())
    lane_grad_max = x_live.grad.abs().amax(dim=-1)
    del live_scores

    # Fail-closed negative control: mark filterbank decay as differentiable so
    # the three-stage recurrence in _filterbank._process must save first and
    # second accumulators in addition to third at every sample. Forward scores
    # stay bitwise identical, while saved-for-backward storage more than doubles
    # and strictly exceeds MAX_SAVED_MIB_PER_CHANNEL_SECOND.
    orig_coefficients = _filterbank._coefficients

    def _differentiable_decay_coefficients(device: torch.device):
        coeff = orig_coefficients(device)
        return coeff._replace(decay=coeff.decay.detach().requires_grad_(True))

    x_control = estimate.clone().requires_grad_(True)
    with patch.object(_filterbank, "_coefficients", _differentiable_decay_coefficients):
        control_bytes, control_scores, _ = _measure_saved_storage(
            lambda: distance_batch(reference, x_control, reduction="none"),
            exclude_tensors=(reference, x_control),
        )
    control_mib_per_ch_s = control_bytes / MIB / CHANNEL_SECONDS
    control_scores_detached = control_scores.detach().clone()
    del control_scores

    max_score_diff = (control_scores_detached - live_scores_detached).abs().max().item()
    ratio = control_bytes / live_bytes if live_bytes else float("inf")
    print(
        "MEMORY_BUDGET "
        + json.dumps(
            {
                "torch": torch.__version__,
                "shape": [BATCH_SIZE, CHANNELS, SAMPLES],
                "channel_seconds": round(CHANNEL_SECONDS, 6),
                "live_bytes": live_bytes,
                "live_mib_per_ch_s": round(live_mib_per_ch_s, 4),
                "control_bytes": control_bytes,
                "control_mib_per_ch_s": round(control_mib_per_ch_s, 4),
                "control_to_live_ratio": round(ratio, 4),
                "budget_mib_per_ch_s": MAX_SAVED_MIB_PER_CHANNEL_SECOND,
                "scores": [
                    round(float(v), 6) for v in live_scores_detached.flatten().tolist()
                ],
                "max_score_diff": max_score_diff,
            },
            sort_keys=True,
        ),
        flush=True,
    )

    assert live_scores_detached.shape == (BATCH_SIZE, CHANNELS)
    assert torch.isfinite(live_scores_detached).all()
    assert ((live_scores_detached > 0.0) & (live_scores_detached < 1.0)).all(), (
        f"Expected strictly interior raw distances, got {live_scores_detached}"
    )
    assert grad_finite
    assert (lane_grad_max > 0.0).all(), (
        f"Expected nonzero gradients on every lane, got {lane_grad_max}"
    )
    assert live_bytes > 0
    assert live_mib_per_ch_s <= MAX_SAVED_MIB_PER_CHANNEL_SECOND, (
        f"Saved-for-backward storage ({live_mib_per_ch_s:.2f} MiB/ch-s) exceeded "
        f"{MAX_SAVED_MIB_PER_CHANNEL_SECOND:.2f} MiB/ch-s budget"
    )
    assert torch.equal(control_scores_detached, live_scores_detached), (
        f"Negative control changed scores by {max_score_diff}"
    )
    assert control_mib_per_ch_s > MAX_SAVED_MIB_PER_CHANNEL_SECOND, (
        f"Negative control ({control_mib_per_ch_s:.2f} MiB/ch-s) did not exceed "
        f"{MAX_SAVED_MIB_PER_CHANNEL_SECOND:.2f} MiB/ch-s budget"
    )
    # Retaining first and second accumulators alongside third triples the
    # dominant per-sample filterbank storage, so the control must exceed 2x live.
    assert control_mib_per_ch_s > 2.0 * live_mib_per_ch_s, (
        f"Expected negative control ({control_mib_per_ch_s:.2f} MiB/ch-s) to "
        f"exceed 2x live storage ({live_mib_per_ch_s:.2f} MiB/ch-s)"
    )


def _graph_storage(output: torch.Tensor, exclude: tuple[torch.Tensor, ...]) -> int:
    """Bytes of distinct storage that the graph behind output holds.

    The front end hides the adjoint's tensors from saved-tensor hooks. We read
    what each node holds instead.
    """
    skipped = {t.untyped_storage().data_ptr() for t in exclude}
    stores: dict[int, int] = {}
    nodes, seen = [output.grad_fn], set()
    while nodes:
        node = nodes.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        nodes.extend(parent for parent, _ in node.next_functions)
        held = list(getattr(node, "saved_tensors", ()))
        for name in dir(node):
            if name.startswith("_saved_"):
                value = getattr(node, name)
                held.extend(value if isinstance(value, (list, tuple)) else [value])
        for tensor in held:
            if isinstance(tensor, torch.Tensor):
                storage = tensor.untyped_storage()
                if storage.data_ptr() not in skipped:
                    stores[storage.data_ptr()] = storage.nbytes()
    return sum(stores.values())


def test_graph_storage_agrees_with_hooks_on_the_recorded_graph():
    reference, estimate = (x[:1, :1, :600] for x in _stereo_batch_fixture())
    x = estimate.clone().requires_grad_(True)
    by_hooks, scores, _ = _measure_saved_storage(
        lambda: distance_batch(reference, x, reduction="none"), exclude_tensors=(reference, x)
    )
    assert by_hooks > 600 * 1024
    # Observed 0.5% above the hooks on Linux x86-64.
    assert _graph_storage(scores, (reference, x)) == pytest.approx(by_hooks, rel=0.01)


def test_adjoint_storage_stays_within_the_budget(monkeypatch):
    # The adjoint saves the third accumulator and the shared phase, the same
    # words the recorded graph needs, so the same ceiling applies.
    reference, estimate = _stereo_batch_fixture()

    def measure():
        x = estimate.clone().requires_grad_(True)
        scores = distance_batch(reference, x, reduction="none")
        held = _graph_storage(scores, (reference, x))
        return scores.detach(), held / MIB / CHANNEL_SECONDS

    with monkeypatch.context() as patch:
        # Fail if this call falls back to the recorded graph.
        patch.setattr(_resonator, "_replay_stacked", _counted(_resonator._replay_stacked, calls := []))
        scores, live = measure()
    assert calls
    # Negative control: also save the first and second accumulators.
    source = inspect.getsource(_filterbank._process)
    correct, mistake = "tape.append((phase, third))", "tape.extend(((phase, third), (first, second)))"
    assert source.count(correct) == 1
    scope = dict(vars(_filterbank))
    exec(source.replace(correct, mistake), scope)
    monkeypatch.setattr(_filterbank, "_process", scope["_process"])
    same, control = measure()
    print("ADJOINT_BUDGET " + json.dumps({"live_mib_per_ch_s": live, "control_mib_per_ch_s": control}))
    assert torch.equal(scores, same)
    assert 0 < live <= MAX_SAVED_MIB_PER_CHANNEL_SECOND < control
    assert control > 2 * live


def _counted(function, calls):
    def wrapper(*args):
        calls.append(1)
        return function(*args)

    return wrapper


def test_no_grad_and_detached_inputs_save_zero_bytes():
    """Verify torch.no_grad() and requires_grad=False save zero backward bytes."""
    reference, estimate = _stereo_batch_fixture()

    x_grad = estimate.clone().requires_grad_(True)
    with torch.no_grad():
        no_grad_bytes, scores_no_grad, no_grad_ptrs = _measure_saved_storage(
            lambda: distance_batch(reference, x_grad, reduction="none"),
            exclude_tensors=(reference, x_grad),
        )
    assert no_grad_bytes == 0
    assert no_grad_ptrs == set()
    assert not scores_no_grad.requires_grad
    assert scores_no_grad.grad_fn is None

    x_detached = estimate.clone().requires_grad_(False)
    detached_bytes, scores_detached, detached_ptrs = _measure_saved_storage(
        lambda: distance_batch(reference, x_detached, reduction="none"),
        exclude_tensors=(reference, x_detached),
    )
    assert detached_bytes == 0
    assert detached_ptrs == set()
    assert not scores_detached.requires_grad
    assert scores_detached.grad_fn is None
    assert torch.equal(scores_no_grad, scores_detached)
