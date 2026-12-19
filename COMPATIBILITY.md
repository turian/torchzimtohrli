# Compatibility and Semantic Versioning Policy

Beginning with the `1.0.0` series, torchzimtohrli keeps its public names and
signatures stable within a major version and keeps scores within the pinned
reference tolerances. This page states that contract and gives a migration
guide from `0.9.x`.

## Public API surface

The stable public namespace of torchzimtohrli consists of the five names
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

We maintain internal submodules under `torchzimtohrli.*` (including `torchzimtohrli._api`,
`torchzimtohrli._alignment`, `torchzimtohrli._cuda_fused`,
`torchzimtohrli._filterbank`, `torchzimtohrli._inputs`, `torchzimtohrli._nsim`,
`torchzimtohrli._perceptual`, and `torchzimtohrli._resonator`) for internal
tests and [verifyzimtohrli](https://github.com/turian/verifyzimtohrli)
observers. They fall outside the SemVer `1.0` stability guarantee and may
change or be reorganized without a major version bump.

## Semantic Versioning (`1.x`): API + reference-tolerance SemVer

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

### Numerical-behavior release notes

Every release that changes floating-point evaluation, discrete alignment
tie-breaking, gradient numerics, or edge-case behavior documents the exact
change, witness, and measured drift against `google_bca3c9cd` in the GitHub
Release notes and records pinned-reference findings in
[verifyzimtohrli's reference ledger](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md).

## Migration guide: `0.9.x` → `1.0`

Prior to `1.0`, the top-level `torchzimtohrli` namespace mixed prediction-first
entry points (`zimtohrli(preds, target)`, `Zimtohrli()(preds, target)`) with
reference-first entry points (`distance(reference, estimate)`,
`distance_batch(reference, estimate)`). Zimtohrli alignment tie-breaking
and perceptual scaling are asymmetric, so exposing both positional orders at the
top level allowed silent argument swaps. For example, swapping a 5,640-sample
pair changes Google's dissimilarity score from `0.01363` to `0.00958`.

In the unified API, all positional tensor calls use **`(preds, target)`**
(degraded/estimate first, clean reference second), and DSP-oriented
reference-first calls use strictly keyword-only
**`zimtohrli_details(reference=..., degraded=...)`**.

| `0.9.x` top-level API | `1.0` replacement | Notes |
| --- | --- | --- |
| `zimtohrli(preds, target, fs=48_000, backend=...)` | `zimtohrli(preds, target, fs=48_000, backend=...)` | Unchanged; mono `[..., T]` returns `[...]`. Pass `channel_dim=-2` to pool stereo `[B, 2, T]` to `[B]`. |
| `Zimtohrli(fs=48_000, backend=...)` | `Zimtohrli(fs=48_000, backend=...)` | Unchanged; requires `torchzimtohrli[metrics]`. Also accepts `channel_dim` and `channel_reduction`. |
| `distance(reference, estimate)` (mono `[T]`) | `zimtohrli(estimate, reference, fs=48_000)` or `zimtohrli_details(reference=reference, degraded=estimate).distance` | **Argument order reversed** in `zimtohrli(preds, target)`. Use keyword-only `zimtohrli_details` to keep explicit `reference=` / `degraded=` roles. |
| `distance(reference, estimate, reduction="mean")` (stereo `[2, T]`) | `zimtohrli(estimate, reference, fs=48_000, channel_dim=-2)` | Returns scalar arithmetic channel mean. |
| `distance(reference, estimate, reduction="rms")` (stereo `[2, T]`) | `zimtohrli(estimate, reference, fs=48_000, channel_dim=-2, channel_reduction="rms")` | Returns scalar stereo RMS (Google CLI / ODAQ convention). |
| `distance(reference, estimate, reduction="none")` (stereo `[2, T]`) | `zimtohrli(estimate, reference, fs=48_000)` or `zimtohrli_details(reference=reference, degraded=estimate, channel_dim=-2).channel_distances` | Returns unreduced `[2]` per-channel dissimilarities. |
| `distance_batch(refs, ests, reduction="mean")` (`[B, C, T]`) | `zimtohrli(ests, refs, fs=48_000, channel_dim=-2)` | **Argument order reversed** (`preds=ests`, `target=refs`). Returns `[B]`. |
| `distance_batch(refs, ests, reduction="rms")` (`[B, C, T]`) | `zimtohrli(ests, refs, fs=48_000, channel_dim=-2, channel_reduction="rms")` | Returns `[B]` stereo RMS per example. |
| `distance_batch(refs, ests, reduction="none")` (`[B, C, T]`) | `zimtohrli(ests, refs, fs=48_000)` or `zimtohrli_details(reference=refs, degraded=ests, channel_dim=-2).channel_distances` | Returns `[B, C]` per-channel dissimilarities. |
| `from torchzimtohrli import distance, distance_batch` | Removed from `torchzimtohrli.__all__` | Migrate to `zimtohrli` or `zimtohrli_details`. Internal `_api.distance` and `_api.distance_batch` remain only for repository tests and verification harnesses without a SemVer stability guarantee. |
