# Persistent Google C++ Pyohrli differential fuzzer

We provide a persistent Google C++ reference worker and `Hypothesis` differential fuzzing harness for comparing `torchzimtohrli` (CPU `torch`, CUDA `torch`, and CUDA `cuda_fused`) against unmodified `google/zimtohrli@bca3c9cd` and `google/highway@7fff3c66`. The harness lives in `tools/pyohrli_fuzz/` outside the installed `torchzimtohrli` package and runs off PR CI on a digest-pinned Modal Linux sandbox (`docker.io/library/gcc:14.2.0-bookworm@sha256:82549aa8f90ada3236a8be70c74543132a76662ef33f0c3271ed802b81584a82`, 16 vCPU, NVIDIA L4 GPU, 32 GiB RAM). Only fast, pure-stdlib offline unit tests (`tests/test_pyohrli_fuzz_protocol.py`) run in PR CI.

## Pinned reference and guardrails

- **Compiler and flags:** GCC 14.2.0 (`gcc:14.2.0-bookworm`) with `-std=c++17 -O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC`.
- **SHA-256 verified inputs:** `google/zimtohrli@bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`, `google/highway@7fff3c667fb62475cdfb2b6c441452c8223c1a67`, and `cpython-3.13.9+20251014` standalone runtime matching `verifyzimtohrli/adapters/reference/pins.json`.
- **Startup SSE2 verification:** [`worker.cc`](worker.cc) enforces `static_assert(HWY_TARGETS == HWY_SSE2)` and `static_assert(HWY_STATIC_TARGET == HWY_SSE2)` at compile time and emits the active target in its `READY` handshake; [`protocol.py`](protocol.py) fails closed on any non-`SSE2` target or commit mismatch.
- **Resource and IPC isolation:** [`worker.cc`](worker.cc) and [`protocol.py`](protocol.py) enforce `RLIMIT_AS` (4 GiB default), redirect `stderr` to a bounded temporary file (preventing pipe-buffer deadlocks), verify exact echoed request IDs, and restart the worker automatically on `ERR`, timeout, EOF, or stderr-cap rotation.

## Files

- [`worker.cc`](worker.cc): Zero-logic persistent C++ worker returning big-endian IEEE-754 binary32 and binary64 hex distances, DTW alignment path length, and packed `<2I` SHA-256 path digest, plus a `VERIFY_DISTANCE` mode checking decomposed `RescaleToMatchEnergy + DTW + 1 - NSIM` against `Zimtohrli::Distance`.
- [`protocol.py`](protocol.py): Pure-stdlib IPC client, strict IEEE-754 hex codec, order-permutation state-leakage gate, and `±1 ULP` DTW tie-flip classifier.
- [`fuzz_driver.py`](fuzz_driver.py): Runs startup/state-leakage/816,001-rejection gates, planted negative controls (`+1e-4` distance bias, off-by-one sample shift, and CUDA `--fmad=true`), deterministic boundary/DTW-plateau/stereo checks (`1..816,000` samples), and `Hypothesis` short (`0.01 s–1 s` plus `1..4,097` and `564 ± 1` boundaries) and long (`1 s–17 s`, up to `815,999` and `816,000` samples) differential campaigns.
- [`modal_fuzz.py`](modal_fuzz.py): Modal launcher (`uv run --script tools/pyohrli_fuzz/modal_fuzz.py`). Dry-runs staging unless `--run` is passed.

## Tie-flip classification

Whenever `|torch - cpp|` exceeds `abs_tol`, we compare exact DTW alignment path hashes (`SHA-256` over little-endian `(uint32, uint32)` pairs). Disagreements on an identical DTW path are always classified as `same_path_divergence`. When paths differ, we evaluate four `±1 ULP` float32 input perturbations (`ref ± 1 ULP`, `est ± 1 ULP`, clamped to `[-1, 1]`):

- If any `±1 ULP` probe reaches an agreeing DTW path yet still exceeds `abs_tol`, we classify the case as `same_path_divergence`.
- Otherwise, if `±1 ULP` flips the C++ reference path or switches either side onto the other's path, we classify the case as a legal discrete `dtw_tie_flip`.
- Otherwise, both paths are locally stable under `±1 ULP` perturbation and we classify the case as a genuine `path_divergence`.

## Usage

Dry-run staging (allocates no Modal resources):

```sh
python3 tools/pyohrli_fuzz/modal_fuzz.py --scorer-commit HEAD
```

Execute the full campaign (`2,000` short + `100` long cases plus gates and planted controls) on Modal L4 + 16 vCPU:

```sh
MODAL_PROFILE=turian python3 tools/pyohrli_fuzz/modal_fuzz.py --scorer-commit HEAD --run
```
