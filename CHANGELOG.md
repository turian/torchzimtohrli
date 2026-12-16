# Changelog

## Unreleased (0.9.0 development)

### Packaging change for 0.9.x users who import `Zimtohrli`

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
- Users of 0.9.x snapshots who import `Zimtohrli` must switch from
  `pip install torchzimtohrli` to `pip install "torchzimtohrli[metrics]"`
  (or `uv sync --locked --extra metrics` in a checkout).
