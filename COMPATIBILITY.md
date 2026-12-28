# Compatibility and Semantic Versioning Policy

**torchzimtohrli `0.9.4` is a micro release that breaks code written for
`0.9.3`.** It removes the reference-first functions `distance` and
`distance_batch` from the top-level namespace and adds no aliases for them.
This page gives the migration first, then the `0.9.4` public API, then the
Semantic Versioning policy we plan for the `1.x` series. That policy starts at
`1.0.0` and covers no `0.9.x` release.

<a id="migration-guide-09x--10"></a>

## Upgrading from 0.9.3 to 0.9.4

Through `0.9.3`, the top-level `torchzimtohrli` namespace mixed prediction-first
entry points (`zimtohrli(preds, target)`, `Zimtohrli()(preds, target)`) with
reference-first entry points (`distance(reference, estimate)`,
`distance_batch(reference, estimate)`). Zimtohrli alignment tie-breaking
and perceptual scaling are asymmetric, so exposing both positional orders at the
top level allowed silent argument swaps. For example, swapping a 5,640-sample
[pair](https://github.com/turian/torchzimtohrli/issues/180) changes Google's dissimilarity score from `0.01363` to `0.00958`.

In `0.9.4`, all positional tensor calls use **`(preds, target)`**
(degraded/estimate first, clean reference second), and DSP-oriented
reference-first calls use strictly keyword-only
**`zimtohrli_details(reference=..., degraded=...)`**.

Code written for `0.9.3` shows four symptoms after the upgrade.

- `from torchzimtohrli import distance` or `distance_batch` raises
  `ImportError`, and `torchzimtohrli.distance` raises `AttributeError`.
- `zimtohrli` and `zimtohrli_details` reject the `0.9.3` keywords
  `sample_rate` and `reduction` with `TypeError`.
- A call renamed from `distance` to `zimtohrli` with the reference still first
  raises no error and scores the swapped pair.
- A `[C, T]` or `[B, C, T]` call that relied on the `0.9.3` default
  `reduction="mean"` returns one score per channel until we pass
  `channel_dim=-2`.

We migrate each call in four steps.

1. **Roles.** We replace `distance(reference, estimate)` and
   `distance_batch(reference, estimate)` with
   `zimtohrli_details(reference=reference, degraded=estimate)` and read
   `.distance`. Its keyword-only arguments keep each tensor in its `0.9.3`
   role. The positional equivalent is `zimtohrli(estimate, reference)`.
2. **Sample rate.** We rename `sample_rate=48_000` to `fs=48_000`.
3. **Channel pooling.** For `[C, T]` and batched `[B, C, T]` inputs we
   pass `channel_dim=-2` to keep the `0.9.3` channel mean, with
   `channel_reduction="rms"` where the old call passed `reduction="rms"`.
   Where it passed `reduction="none"`, we omit `channel_dim`.
4. **Pin.** Until every call is migrated, we pin `torchzimtohrli==0.9.3`.

```python
import torch
from torchzimtohrli import zimtohrli, zimtohrli_details

t = torch.arange(192, dtype=torch.float32)
tone = 0.5 * torch.sin(2 * torch.pi * 440 * t / 48_000)
refs = tone.repeat(3, 2, 1)                                  # [B, C, T] = [3, 2, 192]
ests = refs * torch.tensor([1.0, 0.8, 0.6]).view(3, 1, 1)
ests[:, 0] = refs[:, 0].roll(23, dims=-1)  # Make channel mean and RMS distinguishable.

# 0.9.3: distance_batch(refs, ests, reduction="rms")
rms = zimtohrli(ests, refs, fs=48_000, channel_dim=-2, channel_reduction="rms")
assert rms.shape == (3,)

# 0.9.3: distance_batch(refs, ests, reduction="none")
details = zimtohrli_details(reference=refs, degraded=ests, fs=48_000, channel_dim=-2)
per_channel = zimtohrli(ests, refs, fs=48_000)
assert per_channel.shape == details.channel_distances.shape == (3, 2)
```

| `0.9.3` top-level API | `0.9.4` replacement | Notes |
| --- | --- | --- |
| `zimtohrli(preds, target, fs=48_000, backend=...)` | `zimtohrli(preds, target, fs=48_000, backend=...)` | Unchanged. Mono `[..., T]` returns `[...]`. Pass `channel_dim=-2` to pool stereo `[B, 2, T]` to `[B]`. |
| `Zimtohrli(fs=48_000, backend=...)` | `Zimtohrli(fs=48_000, backend=...)` | Unchanged. Requires `torchzimtohrli[metrics]`. Also accepts `channel_dim` and `channel_reduction`. |
| `distance(reference, estimate)` (mono `[T]`) | `zimtohrli(estimate, reference, fs=48_000)` or `zimtohrli_details(reference=reference, degraded=estimate).distance` | **Argument order reversed** in `zimtohrli(preds, target)`. Use keyword-only `zimtohrli_details` to keep explicit `reference=` / `degraded=` roles. |
| `distance(reference, estimate, reduction="none")` (mono `[T]`) | `zimtohrli_details(reference=reference, degraded=estimate).channel_distances` | Preserves the one-element shape `[1]`. The `.distance` field is a scalar. |
| `distance(..., sample_rate=48_000)` | `zimtohrli(..., fs=48_000)` or `zimtohrli_details(..., fs=48_000)` | Both functions name the sample rate `fs` and raise `TypeError` for `sample_rate`. |
| `distance(reference, estimate, reduction="mean")` (stereo `[2, T]`) | `zimtohrli(estimate, reference, fs=48_000, channel_dim=-2)` | Returns scalar arithmetic channel mean. `reduction="mean"` was the `0.9.3` default. |
| `distance(reference, estimate, reduction="rms")` (stereo `[2, T]`) | `zimtohrli(estimate, reference, fs=48_000, channel_dim=-2, channel_reduction="rms")` | Returns scalar stereo RMS (Google CLI / ODAQ convention). |
| `distance(reference, estimate, reduction="none")` (stereo `[2, T]`) | `zimtohrli(estimate, reference, fs=48_000)` or `zimtohrli_details(reference=reference, degraded=estimate, channel_dim=-2).channel_distances` | Returns unreduced `[2]` per-channel dissimilarities. |
| `distance_batch(refs, ests, reduction="mean")` (`[B, C, T]`) | `zimtohrli(ests, refs, fs=48_000, channel_dim=-2)` | **Argument order reversed** (`preds=ests`, `target=refs`). Returns `[B]`. `reduction="mean"` was the `0.9.3` default. |
| `distance_batch(refs, ests, reduction="rms")` (`[B, C, T]`) | `zimtohrli(ests, refs, fs=48_000, channel_dim=-2, channel_reduction="rms")` | Returns `[B]` stereo RMS per example. |
| `distance_batch(refs, ests, reduction="none")` (`[B, C, T]`) | `zimtohrli(ests, refs, fs=48_000)` or `zimtohrli_details(reference=refs, degraded=ests, channel_dim=-2).channel_distances` | Returns `[B, C]` per-channel dissimilarities. |
| `from torchzimtohrli import distance, distance_batch` | Removed from the top-level namespace | Migrate to `zimtohrli` or `zimtohrli_details`. Internal `_api.distance` and `_api.distance_batch` remain only for repository tests and verification harnesses. They sit outside the public API and can change in any release. |

## Public API surface

In `0.9.4`, the public namespace of torchzimtohrli consists of the five names
exported in `torchzimtohrli.__all__` plus the lazily resolved module attribute
`torchzimtohrli.__version__` (kept outside `__all__` so `from torchzimtohrli import *`
never overwrites a caller's `__version__`):

| Symbol | Kind | Contract |
| --- | --- | --- |
| `zimtohrli(preds, target, fs=48_000, *, channel_dim=None, channel_reduction="mean", backend="auto")` | Function | Full-reference psychoacoustic dissimilarity score (`1 - NSIM`, `higher_is_better=False`; lower indicates closer perceptual match). Strictly PyTorch/TorchMetrics `(preds, target)` positional order (degraded/estimate first, clean reference second). |
| `zimtohrli_details(*, reference, degraded, fs=48_000, channel_dim=None, channel_reduction="mean", backend="auto")` | Function | Strictly keyword-only diagnostic helper returning `ZimtohrliDetails`. Rejects positional arguments with `TypeError` so DSP callers cannot swap asymmetric inputs. |
| `ZimtohrliDetails` | `NamedTuple` | Typed return container of `zimtohrli_details` with fields `(distance, mos, channel_distances, sample_rate)`. |
| `zimtohrli_to_mos(distance)` | Function | Maps non-negative Zimtohrli dissimilarity (`Tensor` or `float`) to Google's approximate 1–5 MOS curve from pinned `cpp/zimt/mos.h` (`bca3c9cd`). |
| `Zimtohrli(fs=48_000, *, channel_dim=None, channel_reduction="mean", backend="auto", **kwargs)` | `torchmetrics.Metric` | Stateful metric subclass (`higher_is_better=False`, `is_differentiable=True`, `full_state_update=False`) using `(preds, target)` order in `forward` and `update`. Lazily imported; requires the optional `torchzimtohrli[metrics]` extra. |
| `__version__` | `str` | Installed package version string. |

Without the `metrics` extra, `from torchzimtohrli import *`,
`hasattr(torchzimtohrli, "Zimtohrli")` and `inspect.getmembers(torchzimtohrli)`
raise `ModuleNotFoundError`, because `Zimtohrli` stays in `__all__` and the module
imports it on first access. We import
the functional names explicitly in Torch-only installations.

### Alignment results from 0.9.6

`zimtohrli_details(..., return_alignment=True)` returns result types named
`ZimtohrliAlignment` and `AlignmentWindows`. We do not yet call these types or
their fields stable. Neither is a top-level name, and we do not support
importing them from `torchzimtohrli.functional`. We read their
[fields by name](docs/api.md#inspecting-the-alignment) on the returned objects.

`AlignmentWindows.total_frames` is a broadcast view. All examples and channels
share one row in memory, so an in-place write to one changes all of them. We
call `windows.total_frames.clone()` before writing.

We maintain internal submodules under `torchzimtohrli.*` (including `torchzimtohrli._api`,
`torchzimtohrli._alignment`, `torchzimtohrli._cuda_fused`,
`torchzimtohrli._filterbank`, `torchzimtohrli._inputs`, `torchzimtohrli._nsim`,
`torchzimtohrli._perceptual`, and `torchzimtohrli._resonator`) for internal
tests and [verifyzimtohrli](https://github.com/turian/verifyzimtohrli)
observers. They fall outside the public API and the planned `1.x` guarantee
below, and they can change or be reorganized in any release.

## Semantic Versioning (`1.x`): API + reference-tolerance SemVer

This section states the policy we plan for `1.0.0` and later. It does not
apply to `0.9.x` releases, which can change the public API in a micro release,
as `0.9.4` does. Beginning with `1.0.0`, we plan to keep public names and
signatures stable within a major version and to keep scores within the pinned
reference tolerances.

Across `1.x` we follow **API + reference-tolerance Semantic Versioning**. The
version number tracks the public API and agreement with the pinned reference
within its tolerances. Trailing floating-point bits and tie-sensitive alignment
moves may still change between releases, as the baseline section below explains.

- **Major (`2.0.0`):** Breaking changes to `torchzimtohrli.__all__`, public
  signatures, argument ordering, return container fields, input validation
  contracts, or the pinned reference model profile.
- **Minor (`1.Y.0`):** Backward-compatible additions (new optional keyword
  arguments with defaults, new supported devices or backends, or performance
  improvements) that preserve numerical agreement with the pinned reference
  baseline within the documented reference tolerances.
- **Patch (`1.Y.Z`):** Bug fixes, packaging and compatibility fixes, and
  internal numerical stability improvements that preserve the public API and
  stay within the pinned reference tolerances (or fix documented bugs where the
  prior output violated the reference baseline).

### Pinned reference baseline (`google_bca3c9cd`)

The `1.x` series defaults to the canonical **`google_bca3c9cd`** baseline:

- **Pinned upstream source:** Google's C++ `Zimtohrli::Distance` and
  `MOSFromZimtohrli` at
  [`google/zimtohrli@bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94)
  (48,000 Hz, two parallel 32-tap FIR filters with linear resonator bypass,
  128-band rotator filterbank, 85 frames/s loudness spectrum, pair energy
  scaling, forward greedy alignment walk, and `1 - NSIM`).
- **Numerical tolerances:** Within `1.x`, ordinary `float32` CPU and CUDA
  scores remain anchored to the pinned `google_bca3c9cd` numerical budgets
  verified by [verifyzimtohrli](https://github.com/turian/verifyzimtohrli/blob/main/docs/budgets.md).
- **No cross-version bitwise guarantee:** Compiler, PyTorch, BLAS, NVRTC, and
  kernel changes across `1.x` (or across CPU vs. CUDA and GPU architectures)
  can shift trailing IEEE-754 bits or tie-sensitive discrete alignment moves
  without constituting a SemVer breaking change.

### How we check forward scores

For the `1.x` contract we compare CPU and CUDA separately against the
pinned Google build on aligned 48 kHz inputs. We record the wheel digest,
device, backend, reference build and [registered limits](https://github.com/turian/verifyzimtohrli/issues/17#issuecomment-7877575915)
with each release. We freeze the limits before scoring a candidate.
We report any missing configuration as unmeasured.

For the 210 ODAQ trials we use the following acceptance criteria on each
registered device.

- We set an absolute tolerance of `2^-24` and zero relative tolerance for each
  of the 420 channel distances and each of the 210 stereo RMS distances.
  We check both, including near zero. The default channel mean and the
  approximate MOS conversion are separate outputs.
- We require two identical Google runs and a minimum positive reference
  RMS gap above `1.48e-7`. We require two fresh processes on each device
  to agree exactly.
  We check all 21,945 trial pairs for reversals, new ties and split ties.
  We require all three counts to be zero and every midrank to stay unchanged.

The [0.9.4 replay](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-7878203306)
met these limits on one AVX512 CPU thread and an A100. Changing one
channel by `2^-10` made both the channel and RMS checks fail. This comparison
covers that benchmark and those execution profiles. On other inputs a
small rounding difference can select a different [alignment path](https://github.com/turian/torchzimtohrli/issues/180).
We check paths separately on the cases that specify them. We treat
backpropagation as experimental. A forward score within tolerance gives
no bound on its derivative.

### Numerical-behavior release notes

Every release that changes floating-point evaluation, discrete alignment
tie-breaking, gradient numerics, or edge-case behavior documents the exact
change, witness, and measured drift against `google_bca3c9cd` in the GitHub
Release notes and records pinned-reference findings in
[verifyzimtohrli's reference ledger](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md).
