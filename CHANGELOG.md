# Changelog

## Unreleased (changes since 0.9.0)

### Packaging change for releases after 0.9.0 (`> 0.9.0`, e.g. `0.9.1`)

Published `torchzimtohrli 0.9.0` on PyPI still installs `torchmetrics>=1.9`
unconditionally. Starting in subsequent releases (`> 0.9.0`), TorchMetrics
becomes an optional extra:

- We moved `torchmetrics>=1.9` out of core dependencies into the optional
  `metrics` extra (`pip install "torchzimtohrli[metrics]"`), leaving
  `torch>=2.14.1` as the sole required runtime dependency
  ([#249](https://github.com/turian/torchzimtohrli/issues/249)).
- We now import `Zimtohrli` lazily via module `__getattr__` so
  `import torchzimtohrli`, `zimtohrli`, `distance` and `distance_batch` work
  with PyTorch alone without importing or installing TorchMetrics.
- Importing or accessing `Zimtohrli` without the `metrics` extra now raises
  `ModuleNotFoundError` directing callers to install
  `torchzimtohrli[metrics]`.
- Users upgrading from published `0.9.0` who import `Zimtohrli` must switch
  from `pip install torchzimtohrli` to `pip install "torchzimtohrli[metrics]"`
  (or `uv sync --locked --extra metrics` in a checkout).

## 0.9.0

- Published on PyPI ([`v0.9.0`](https://github.com/turian/torchzimtohrli/releases/tag/v0.9.0))
  with `torch>=2.14.1` and `torchmetrics>=1.9` both listed as required
  dependencies.
