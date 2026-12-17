# Changelog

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
