# Changelog

## [0.9.2] - 2026-12-18

### Numerical precision and stateful metric hardening

- We evaluated the filterbank window exponential in IEEE-754 binary64 before
  rounding to binary32, matching the pinned reference rounding across CPU and
  CUDA, and evaluated binary32 NSIM and RMS `sqrt` operations in binary64
  before binary32 rounding for IEEE-754 fidelity across platforms; some
  distances and gradients differ from `0.9.1` in the last bits
  ([#297](https://github.com/turian/torchzimtohrli/pull/297),
  [#307](https://github.com/turian/torchzimtohrli/pull/307)).
- We hardened `Zimtohrli._load_from_state_dict` to preserve `float64`/`int64`
  accumulator dtypes and reject invalid serialized state, updated
  `Zimtohrli.merge_state` to raise `TypeError` for state that is not
  `float64`/`int64`, and added an unpackaged metric-state observer for paired
  checkpoint verification
  ([#305](https://github.com/turian/torchzimtohrli/pull/305),
  [#311](https://github.com/turian/torchzimtohrli/pull/311)).

### CUDA execution contracts, multi-GPU safety and verification tooling

- Public scorers (`zimtohrli`, `distance`, `distance_batch` and `Zimtohrli`)
  now run eagerly behind `@torch.compiler.disable`. Under `torch.compile`, the
  surrounding model compiles around a graph break (`fullgraph=False`); with
  `fullgraph=True`, TorchDynamo raises `torch._dynamo.exc.Unsupported`. Because
  this loads `torch._dynamo`, `import torchzimtohrli` takes about 0.8 s on CPU
  instead of a few milliseconds
  ([#316](https://github.com/turian/torchzimtohrli/pull/316); a lazy import is
  tracked in [#320](https://github.com/turian/torchzimtohrli/issues/320)).
- Concurrent first calls on a device now probe CUDA availability once, under a
  per-device lock ([#316](https://github.com/turian/torchzimtohrli/pull/316)).
- We added tests that lock existing `Zimtohrli` state dtypes under module
  casts, static and runtime checks of the existing 32-bit CUDA index-bound caps
  (`check_extent` and `_fits_walk`), and `compute-sanitizer --tool synccheck`
  coverage ([#316](https://github.com/turian/torchzimtohrli/pull/316)).
- We added defensive CUDA boundary device guards across public and internal
  scoring entry points (`main` already passed five of six multi-GPU checks) and
  an `L4:2` multi-GPU audit suite
  ([#321](https://github.com/turian/torchzimtohrli/pull/321)).
- We added a device-independent constants parity check and a Modal L4
  `cuda_audit.py` runner with `compute-sanitizer` coverage
  ([#299](https://github.com/turian/torchzimtohrli/pull/299)).
- We added a persistent `Hypothesis` differential fuzzer against pinned Google
  C++ `Pyohrli` ([#314](https://github.com/turian/torchzimtohrli/pull/314)).

### Release workflows and documentation

- We extended the `publish.yml` post-upload PyPI `/json` verification retry
  window to 200 seconds across 18 attempts so Fastly negative-cache 404
  responses expire cleanly
  ([#324](https://github.com/turian/torchzimtohrli/pull/324)).
- We clarified perceptual dissimilarity terminology in `README.md`
  ([#323](https://github.com/turian/torchzimtohrli/pull/323)).
- We updated the optional unpackaged `integrations/audio_factors/score_pairs.py`
  adapter (excluded from the wheel and sdist) to clip finite float32 samples
  outside `[−1, 1]` on CPU before scoring and emit the four raw excursion
  outputs (`reference_peak_absolute`, `reference_samples_outside_unit_range`,
  `estimate_peak_absolute` and `estimate_samples_outside_unit_range`), matching
  [turian-2027/audio-factors#7795](https://github.com/turian-2027/audio-factors/pull/7795)
  and [turian/verifyzimtohrli#364](https://github.com/turian/verifyzimtohrli/pull/364);
  the public `torchzimtohrli` library API is unchanged and remains strictly
  fail-closed on `|x| > 1` ([#327](https://github.com/turian/torchzimtohrli/issues/327)).

## [0.9.1] - 2026-12-17

### Packaging and optional dependencies

Published `torchzimtohrli 0.9.0` on PyPI still installs `torchmetrics>=1.9`
unconditionally. Starting in `0.9.1`, TorchMetrics is an optional extra:

- We moved `torchmetrics>=1.9` out of core dependencies into the optional
  `metrics` extra (`pip install "torchzimtohrli[metrics]"`), leaving
  `torch>=2.14.1` as the sole required runtime dependency
  ([#249](https://github.com/turian/torchzimtohrli/issues/249),
  [#252](https://github.com/turian/torchzimtohrli/pull/252)).
- We now import `Zimtohrli` lazily via PEP 562 module `__getattr__` so
  `import torchzimtohrli`, `zimtohrli`, `distance` and `distance_batch` work
  with PyTorch alone without importing or installing TorchMetrics.
- Importing or accessing `Zimtohrli` without the `metrics` extra now raises
  `ModuleNotFoundError` directing callers to install
  `torchzimtohrli[metrics]`.
- Users upgrading from published `0.9.0` who import `Zimtohrli` must switch
  from `pip install torchzimtohrli` to `pip install "torchzimtohrli[metrics]"`
  (or `uv sync --locked --extra metrics` in a checkout).
- We added an empty PEP 561 `py.typed` marker and tightened package metadata
  and CI workflow hygiene
  ([#233](https://github.com/turian/torchzimtohrli/pull/233)).

### CUDA compilation, loader and kernel hardening

- We switched NVRTC kernel compilation to target device SASS/CUBIN
  (`--gpu-architecture=sm_XY`) with a fail-closed host-driver versus NVRTC
  compatibility check, resolving driver 580 plus NVRTC 13.2 PTX
  incompatibility. We verified this path on H200 with driver `580.196.11` and
  NVRTC `13.2.86`, across seven NVIDIA architectures (`sm_75` through
  `sm_120`), and on `2×L40S` multi-GPU hosts
  ([#245](https://github.com/turian/torchzimtohrli/pull/245),
  [#270](https://github.com/turian/torchzimtohrli/pull/270),
  [#278](https://github.com/turian/torchzimtohrli/pull/278)).
- We added explicit CUDA graph-capture refusal (`RuntimeError`) across all
  public and internal scoring entry points, lock-deduplicated concurrent cold
  module loading, fresh-thread context binding, and fail-closed handling when
  the host CUDA driver version cannot be determined
  ([#273](https://github.com/turian/torchzimtohrli/pull/273)).
- We chunked bounded CUDA alignment walks into 28-lane slices when legal
  batches exceed the grid cell limit
  ([#226](https://github.com/turian/torchzimtohrli/pull/226)).
- We fixed `resolve_neg()` view safety and non-blocking CUDA synchronization
  in `_nsim`, and added non-default CUDA stream hazard controls, CUPTI
  stream-ID verification and `compute-sanitizer` coverage
  ([#247](https://github.com/turian/torchzimtohrli/pull/247),
  [#259](https://github.com/turian/torchzimtohrli/pull/259),
  [#266](https://github.com/turian/torchzimtohrli/pull/266)).

### Stateful `Zimtohrli` metric and autograd hardening

- We updated `Zimtohrli.merge_state` to keep merged totals on the receiving
  metric's device and to refuse dataless `meta` merges
  ([#260](https://github.com/turian/torchzimtohrli/pull/260)).
- We fixed `Zimtohrli` under PyTorch activation checkpointing so recomputation
  does not double-count waveforms
  ([#274](https://github.com/turian/torchzimtohrli/pull/274)).
- We hardened `Zimtohrli` for float32 accumulation, mixed precision,
  distributed synchronization, forward-mode AD tangent isolation,
  interrupt-safe state and grad-mode restoration, and explicit
  `torch.func.vmap` refusal
  ([#192](https://github.com/turian/torchzimtohrli/pull/192),
  [#219](https://github.com/turian/torchzimtohrli/pull/219),
  [#225](https://github.com/turian/torchzimtohrli/pull/225),
  [#235](https://github.com/turian/torchzimtohrli/pull/235)).
- We fixed `scale_pair` peak-tie detachment, `_trailing_sum` backward locality
  and `_nsim` boundary handling, and pinned a CPU CI saved-for-backward memory
  budget with a negative control
  ([#215](https://github.com/turian/torchzimtohrli/pull/215),
  [#261](https://github.com/turian/torchzimtohrli/pull/261),
  [#264](https://github.com/turian/torchzimtohrli/pull/264)).

### Development tooling

- We added `make box-test` for locked `uv` test runs on Linux devboxes and CI
  workers ([#281](https://github.com/turian/torchzimtohrli/pull/281)).

## 0.9.0

- Published on PyPI ([`v0.9.0`](https://github.com/turian/torchzimtohrli/releases/tag/v0.9.0))
  with `torch>=2.14.1` and `torchmetrics>=1.9` both listed as required
  dependencies.
