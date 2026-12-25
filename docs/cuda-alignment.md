# Can a device change the path without changing its endpoint?

We extend the [alignment precision example](alignment.md) to four frames.
One of 128 bins carries the values below. We set all other bins to zero.
The inputs are supplied, scaled frames, so the check isolates the
[rolling walk](https://github.com/turian/torchzimtohrli/issues/5).

| Reference | Estimate | Expected ordered pairs |
| --- | --- | --- |
| `0 0 0 0` | `0 0 0 0` | `00 11 22 33` |
| `0 0 4 0` | `0 3 1 1` | `00 11 21 22 32` |
| `0 0 4 0` | `0 3 (1 − 2⁻²⁴) 1` | `00 11 12 22 32` |

We write `ij` for the pair of frame indices $(i,j)$. The last two walks
differ only at their third point. At $(1,1)$ the second case has an axial
tie. In the third, advancing the estimate alone costs about
$3.85\times10^{-8}$ less. We round the interior prefix costs to binary32
as a negative control. The tie returns, and the checker must report the
wrong successor at step 1 even though the length and final pair agree.

We run `uv run --locked python -m pytest -q -rs tests/test_cuda_alignment.py`
for the CPU control. In a staged CUDA environment we use
`uv run --locked --no-sync python -m pytest -q -rs tests/test_cuda_alignment.py::test_cuda_alignment_controls`.
We require an executed CUDA test for a device observation. A skip leaves
that observation unmeasured.

We check the ordinary walk and its diagnostic replay on strided inputs
with repeated and permuted lanes, then run the near tie alone. We inspect
the output device and count scalar reads inside the walks. After the calls
we copy the results back for an independent row-major replay and require
exact ordered paths and lengths. These checks cover supplied frames only.
The [CUDA qualification](https://github.com/turian/torchzimtohrli/issues/22)
also requires the complete waveform corpus and a named hardware record.

## Rerunning the CUDA stress battery

[`tests/test_cuda_stress.py`](../tests/test_cuda_stress.py) checks dispatch,
CPU and CUDA parity on stress inputs, fused against eager kernels,
gradients, repeatability, training-loop settings, metric state, memory,
threads and validation. Each check prints one `CUDA_STRESS` JSON line.
[`tests/test_cuda_loader.py`](../tests/test_cuda_loader.py) checks per-device
SASS/CUBIN compilation (`--gpu-architecture=sm_XY` via `nvrtcGetCUBIN`) for
both `frontend.cu` and `walk.cu`, plus driver-versus-NVRTC compatibility
checks (`cuDriverGetVersion` against `nvrtcVersion`) and negative controls.
[`tests/test_cuda_streams.py`](../tests/test_cuda_streams.py) checks that the
fused kernels follow the current stream,
[`tests/test_cuda_walk_chunking.py`](../tests/test_cuda_walk_chunking.py) checks
split walks and
[`tests/test_cuda_invariants.py`](../tests/test_cuda_invariants.py) checks index
bounds, compile output and walk edge cases. The stress battery compares CPU and
CUDA distances within `1e-4`, far above the gaps measured so far. Its
sensitivity to small numerical errors therefore rests on the exact alignment
decisions.

CPU CI skips the CUDA-only tests. [`tools/modal_cuda.py`](../tools/modal_cuda.py) runs
the tests of a public commit in one ephemeral Modal sandbox (by default one A100-40GB, two
CPU cores, 16 GiB, 600 seconds) on a digest-pinned PyTorch 2.14.1+cu130
image. Without `--run` it only stages the commit.

```sh
git fetch origin pull/219/head   # --run needs a commit public on GitHub
uv run --script tools/modal_cuda.py --commit "$(git rev-parse FETCH_HEAD)" --run
uv run --script tools/modal_cuda.py --commit "$sha" --gpu none --run   # CPU dry run
uv run --script tools/modal_cuda.py --commit "$sha" --platform hf --flavor t4-small --run
```

Arguments after `--` replace the default selection of CUDA test files. The
default leaves out the CPU guards, the execution contracts and the two
multi-GPU files. `--gpu` accepts the release matrix's devices, `L40S:2` or `none`. The worker
stops before the tests unless CUDA, the fused kernels and the requested device
name, compute capability, memory size and count are present. A Hugging Face job checks CUDA
and the fused kernels only. We have
not timed the default selection since the stream, chunking and invariant files
joined it, so it may not fit the 600-second sandbox.

The GPU worker does not install from `uv.lock`, which resolves the CPU build of
Torch on Linux. It keeps the Torch of the image, installs the script’s
`PACKAGES` with pip, and then installs the staged commit with
`pip install --no-deps --no-build-isolation --no-index -e .`. A test keeps the
`PACKAGES` versions equal to `uv.lock`. Their transitive dependencies are not
pinned.

`--gpu none`, or a `cpu-` `--flavor` on Hugging Face, sets
`TORCHZIMTOHRLI_STRESS_DEVICE=cpu`, so the stress battery runs its
device-neutral checks on CPU. CI runs the same dry run on Python 3.13.

`--env TORCHZIMTOHRLI_FULL_CUDA=1` passes an opt-in switch. The script
header pins the Modal client to 1.7.0, and `make check-deps` scans it. Each
invocation is one metered attempt, so we record its app or job ID, exit
status and the printed environment line with the result. The Hugging Face
route downloads the pushed public commit. It rents the `--flavor` hardware and
refuses `--gpu`. The
[CUDA stress catalog](https://github.com/turian/torchzimtohrli/issues/229)
holds the measured receipts.

## Compact GPU qualification and constant parity

[`tests/test_constants_parity.py`](../tests/test_constants_parity.py) walks every
module-level numeric table, registered module buffer, metric state tensor, and
device-computed coefficient table in torchzimtohrli to check determinism on CPU
and zero-ULP bitwise parity between CPU and CUDA when a GPU is available. Its
CPU negative controls (one ULP and signed zero) exercise the comparison
function on synthetic tensors. On CPU alone the file checks inventory
completeness and determinism, so a constant that changes identically on every
device goes unnoticed. Most collected tensors are host values copied to the
device, whose parity holds by construction. The filterbank coefficients and the
initial phase are computed there. Integer constants are skipped, and a new
table computed inside a function must be added to `collect_device_constants` by
hand.

[`tools/cuda_audit.py`](../tools/cuda_audit.py) runs a compact GPU qualification
pass outside the installed package on a Modal L4 sandbox, or locally via
`--worker` on a CUDA host. This is self-qualification: the script holds its own
tolerances and verdicts inside this repository, and paired-verification claims
belong to [verifyzimtohrli](https://github.com/turian/verifyzimtohrli). It runs
under `PYTORCH_NO_CUDA_MEMORY_CACHING=1` and
NVRTC `-lineinfo` and performs these checks.

- It verifies four planted `compute-sanitizer` positive controls. They are a
  `memcheck` out-of-bounds global read, an `initcheck` uninitialized
  global-memory read from `torch.empty`, a `racecheck` missing
  `__syncthreads()` barrier, and a `synccheck` invalid active-lane
  `__syncwarp(mask)` barrier with `-G` line info.
- Explicit scope probes document `initcheck` on `__shared__` memory and
  `synccheck` on divergent `__syncthreads()` under Volta+ independent thread
  scheduling. On `sm_89` with Compute Sanitizer `2025.3.1.0`, the divergent
  `__syncthreads()` probe compiled with `-lineinfo` empirically reports
  `0 errors`, while the `-G` invalid-mask `__syncwarp` control exits `42`.
  `walk.cu`'s sole `__syncthreads()` sits outside every thread-divergent branch.
- It runs all four sanitizer tools against `_cuda_fused.py` and
  `_alignment._WALK_SOURCE`, and checks planted `--fmad=true` and off-by-one
  `_FIR` stride controls.
- It compares fused and unfused CUDA (`0 ULP`), CPU and CUDA
  drive, energy and paths exactly and CPU and CUDA distances within `1e-6`
  absolute (measured runs have shown `0 ULP`), six non-contiguous or special views, eight-lane heterogeneous
  batch isolation, backward finiteness, and pinned Google C++ `Pyohrli` scores.

To check a published wheel on the CUDA worker we install it in a clean
environment and run from the root of the reviewed test checkout. We use
the archive digest from the release record.

```sh
python -I -u tools/cuda_audit.py --worker --wheel "$WHEEL" --wheel-sha256 "$SHA256"
TORCHZIMTOHRLI_FULL_CUDA=1 python -m pytest -q tests/test_cuda_exec_contracts.py::test_cuda_max_extent_816k_and_64x384k_runtime_probe
python -m pytest -q -s tests/test_cuda_loader.py tests/test_cuda_streams.py tests/test_cuda_stress.py
```

We bind the worker and each sanitizer workload to the archive and the
installed Python module bytes. The worker needs Compute Sanitizer and
the pinned C++ build in the audit image, with `--skip-cpp` available
for a CUDA-only run. The four sanitizer workloads use a non-default
stream and run the 28-lane (14, 14) schedule on six frames to bound
instrumentation cost. The separate opt-in public probe covers the full
816,000- and 384,000-sample inputs without instrumentation. We retain
the tool output and worker digest for the [independent diagnostic
check](https://github.com/turian/verifyzimtohrli/issues/275).

[`tests/test_cuda_exec_contracts.py`](../tests/test_cuda_exec_contracts.py) adds
a deterministic static lint and an analytic 32-bit signed `int` index bound
check. The bound check covers every subscript in `fir`, `resonate`, `bank` and
`walk` up to the admitted API ceilings. At `28` channel pairs at `816,000`
samples the max flat index is `91,391,999`, and at `64` channel pairs at
`384,000` samples it is `98,303,999`. Each has more than `21x` headroom below
`2^31 - 1`. The file also runs CPU and CUDA single-flight verification of
`available` and `_kernels` under 16-thread cold NVRTC compilation races, and
CUDA Inductor outer-loop smoke checks.

```sh
uv run --script tools/cuda_audit.py --commit "$(git rev-parse HEAD)" --run
```

The audit image checks NVIDIA's repository key package and the
`cuda-sanitizer-13-0` package, at one pinned version, against recorded SHA-256
digests. We read both digests from NVIDIA's package index and have not built
the image with these checks. Both launchers share the base image, commit
staging and sandbox lifetime in `tools/modal_cuda.py`.

With `--run` the commit must be public on GitHub. The launcher accepts only an
L4 and a timeout of at most 900 seconds. We post a receipt for each GPU run on
the [CUDA stress catalog](https://github.com/turian/torchzimtohrli/issues/229).
