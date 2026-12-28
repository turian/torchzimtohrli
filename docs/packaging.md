# Which package did we test?

We identify each tested archive by its SHA-256 and keep the source commit and
lock digest alongside it, because a version string alone can refer to many
builds. The latest release is [0.9.9](https://github.com/turian/torchzimtohrli/releases/tag/v0.9.9)
([PyPI files](https://pypi.org/project/torchzimtohrli/0.9.9/#files)), and the
[citation](../CITATION.cff) names 0.9.10, which we are preparing. Main can contain
later changes under the same version string until the next version bump.
Each published tag retains its own build backend and archive hashes.
The [0.9.9 results](https://github.com/turian/torchzimtohrli/releases/tag/v0.9.9)
apply only to those archives. The
[installed-distribution checks](https://github.com/turian/torchzimtohrli/issues/10)
cover the Python package. The
[independent numerical checks](https://github.com/turian/verifyzimtohrli/issues/9)
require their own frozen fixtures, budgets, hardware and candidate digest.

## Which checks need committed source?

A receipt that names a commit is only useful if the bytes came from that
commit.

| Check | What it requires |
| --- | --- |
| The CI package build and the [distribution audit](../tools/check_dist.py) | No modified or untracked files. The audit also compares the archived module digests with the `HEAD` objects. |
| [`make cite`](../tools/citation.py) | No modified tracked files. |
| [Recurrence drift report](recurrence.md#recording-the-drift) | No modified or untracked files. |
| [Modal fuzzing with `--local-repo`](../tools/pyohrli_fuzz/modal_fuzz.py) | No uncommitted files outside its listed overlay paths. |
| [Publication tests](../tests/test_publish.py) | Modules as committed at `HEAD`, because they build candidates from the working tree. |

The [detached verification](installed.md) of a retrieved manifest and archives
needs no Git checkout. The distribution unit test for it reads its module
fixtures from `HEAD`, so uncommitted module edits do not change them.

The lock keeps Torch 2.14.1 on CPython through 3.14, although newer releases
exist, so that replays run on the version behind our recorded bit-level
results. We move it in a reviewed change and check 2.15 separately.

## Reproduce the development checks

We run `make test` or `make verify` at a pushed commit to wait for the
[CI workflow](../.github/workflows/ci.yml). Both commands require the
installed `bakery ci-wait` and GitHub read access. We can also inspect the
workflow directly on GitHub. We use `make help` to see the available targets.
We leave deployment disabled.

We pin the uv installer to 0.13.10 and the
[build backend](https://docs.astral.sh/uv/concepts/build-backend/) to 0.13.13.
We pin Torch separately for Python 3.15. The [lock](../uv.lock) holds
TorchMetrics at 1.9.0.
We run the same source suite, package build and offline installation checks
for both formats on every listed version on GitHub-hosted Ubuntu 24.04 x86-64.
One job tests the source. A second job builds and installs the archives at the
same time.

| CPython | Pull request | Merged main |
| --- | --- | --- |
| 3.12.16 | | Yes |
| 3.13.18 | Yes | Yes |
| 3.14.10 | | Yes |
| 3.15.2 | Yes | Yes |

We keep the primary job names `CPU compatibility` for the source and
`Installed package` for the archives stable across patch updates. We check and print the actual interpreter, Torch and TorchMetrics
versions before testing.

The [lock](../uv.lock) covers Linux x86-64 and macOS arm64 on CPython `>=3.12`
and selects Torch 2.14.1+cpu through Python 3.14 and 2.15.0+cpu on Python
3.15 from the
[CPU index](https://download.pytorch.org/whl/cpu/torch/) on Linux and
TorchMetrics 1.9.0 from PyPI. For CPython 3.15 we also take the macOS arm64
Torch wheel from the CPU index. The source selection in uv does not travel
in wheel metadata. Separately from the locked Linux x86-64 suite, the
[cross-platform smoke workflow](../.github/workflows/platform-smoke.yml)
verifies installation, warm import speed and core CPU smoke tests on Linux
x86-64 at the minimum floor (Python 3.11 and Torch 2.4.0), macOS arm64
(including the MPS rejection guard), Windows x86-64 and Linux arm64. These
smoke runs establish cross-platform installation and API sanity. They do not
qualify numerical agreement with Google’s C++ reference on every platform or
CUDA driver.

### Which Python and Torch versions can we install?

We require Python `>=3.11,<3.16`. Role-annotated validation errors use
`BaseException.add_note`, which requires Python 3.11+, and PyTorch wheels
currently span through Python 3.15. Published `0.9.0` on PyPI still installs
`torchmetrics>=1.9` unconditionally, and `0.9.1`–`0.9.2` pinned
`torch>=2.14.1`. We require `torch>=2.4.0` on Python 3.11–3.14 and
`torch>=2.15` on Python 3.15 following the
[PyTorch worker-thread crash](https://github.com/pytorch/pytorch/issues/200779).
We run a single Torch operation on one worker and compare concurrent scores
bitwise with serial scores in the [installed API tests](../tests/test_api.py).
We keep `torchmetrics>=1.9` under the optional `metrics` extra
(`pip install "torchzimtohrli[metrics]"`). PyTorch 2.4.0 is the lowest release
that provides the device-typed `torch.is_autocast_enabled(device_type)`,
CPU `float16` autocast and `torch.OutOfMemoryError` APIs used by our guards
while passing the full CPU test suite on Python 3.11. Four upstream PyTorch
differences apply below 2.14.

- With a default install on Linux x86-64, our CUDA kernels need PyTorch 2.10 or
  later. With `cuda-bindings` installed as well, 2.8 is enough. Earlier releases
  lack the loader that we use. Without the kernels, `backend="auto"` scores with
  ordinary PyTorch, and `backend="cuda_fused"` raises an error.
- On PyTorch 2.4 to 2.7 a program that uses the `gloo` backend can hang in
  `destroy_process_group`, after it has its results. This is a deadlock in PyTorch, which
  we also saw without our package. Use PyTorch 2.8 or later for distributed evaluation on
  CPU, or pause for a second before that call, as our
  [example](../examples/distributed_eval.py) does. The pause makes the hang unlikely but
  cannot rule it out. When output goes to a file, a rank that hangs can lose the result it
  printed, so flush it or write it out first.
- `torch.compiler.disable` does not accept `reason=` before PyTorch 2.8, so we
  fall back to `torch.compiler.disable(fn)`.
- `torch.clamp(0, 1)` returns subgradient 1 at the boundary `1.0` on PyTorch
  2.4–2.13 and subgradient 0 on PyTorch 2.14+.

On Python 3.11 and 3.12 a rank that uses the `gloo` backend can abort as Python exits, after
it has its results, with "terminate called without an active exception". A `gloo` thread that
frees a tensor while Python shuts down ends the process. PyTorch does this without our package.
We saw it in about one run in ten on two CPUs with PyTorch 2.8 to 2.16, when
`DistributedDataParallel.join()` had run or a reference to the process group remained. With
Python 3.13 and PyTorch 2.10 the same thread can hang the process instead. In 200 runs each of
Python 3.13 and 3.14 with PyTorch 2.16 we saw neither. A pause of a second before
`destroy_process_group` prevented the abort in all 500 runs that we tried on Python 3.12.

The bounds on our
[locked environment](../pyproject.toml) apply to development and replay.
As in [TorchMetrics](https://github.com/Lightning-AI/torchmetrics/blob/1802f1d2798181cb3deca1fb9c406e0c1dcd4b52/setup.py#L46-L75),
we let applications resolve newer dependencies. We would add an upper
bound for a reproducible incompatibility and document the affected range.

On CPython 3.13.18 we also install the built wheel in a separate Linux
environment with Torch 2.15.0+cpu. We verify the [CPU wheel](https://download.pytorch.org/whl/cpu/torch/)
by SHA-256, keep the other dependencies locked, check the resolved
requirements and check all installed module digests against the manifest
from the earlier installation step. With networking disabled, we reject
checkout imports and a changed module hash. We run and count the public
API, metric and WAV tests outside the checkout. This covers one additional combination. It leaves the primary
matrix and the provenance of previous runs unchanged.

[PyTorch’s advisory](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83)
affects untrusted checkpoint loading on 2.14.0 and 2.14.1 and lists
2.15.0 as patched. We recommend using a patched release. Our tests score
tensors and WAV files. They establish neither checkpoint safety nor
numerical qualification of every newer release. We review lock updates
and the two-week dependency cutoff separately from the public minima.

For a small local consistency check we run `uv lock --check`. We run the
following sequence on a clean CI worker with the requested interpreter.
The workflow sets the thread limits and isolates the final step in a
network namespace with no external interfaces.

```sh
# First put the four compiled files into src/torchzimtohrli/. The CI run of this commit keeps them for a day.
# After that we take them from its candidate archives.
uv sync --locked --extra metrics
uv run --locked --offline --no-sync python -m pytest -q
build_env="$(mktemp -d)/package-build"
UV_PROJECT_ENVIRONMENT="$build_env" uv sync --locked --offline --only-group build
uv build --offline --no-build-isolation --python "$build_env/bin/python" --sdist
uv build --offline --no-build-isolation --python "$build_env/bin/python" \
  --wheel dist/*.tar.gz --out-dir dist
uv run --locked --offline --no-sync python -I tools/check_dist.py
```

A later `uv sync --locked` without `--extra metrics` removes TorchMetrics, as
does `uv run --locked --exact`. The metric test modules then skip. A plain
`uv run --locked` keeps an installed extra (we checked uv 0.13.10), and
`--no-sync` leaves the environment exactly as we synced it.

CI runs the whole source suite without TorchMetrics on every matrix
interpreter. We considered keeping only the import and error probe on all but
one interpreter. We keep the whole suite, because the two source suites now run
side by side, so dropping one would save little wall time and lose coverage.

We use a separate environment containing only the locked build backend.
Installing it directly from the lock lets us build offline without a cached
package index. We compare the original project file and the backend’s
TOML 1.0 transcription in the source archive.

We audit both archives against an explicit list of modules, notices, licenses,
the empty [PEP 561](https://peps.python.org/pep-0561/) `py.typed` typing marker,
the GPU capability manifest and metadata. We check that an added recording would fail. We install each
archive in its own temporary environment outside the checkout. We remove
the sdist build backend before exercising the installed code. The
[installation probe](../tools/check_dist.py) checks the import location and
injects the checkout to confirm rejection. With Torch alone, it verifies that
`import torchzimtohrli` and the [PCM16 WAV](../examples/score_wav.py),
[resampling](../examples/resample.py), [training](../examples/train.py) and
[long clip](../examples/long_clips.py) examples run and that accessing
`Zimtohrli` raises `ModuleNotFoundError` naming
`torchzimtohrli[metrics]`. It then installs the locked `metrics` extra and runs
the [tensor](../examples/tensors.py), [evaluation](../examples/evaluate.py) and
[batched backward](../examples/batched_backward.py) examples before adding test
dependencies. We write a small generated batch for the last one. We do not run the
[two-rank evaluation](../examples/distributed_eval.py) here, because it needs the
loopback interface, which is down in the offline job's network namespace. The
[platform workflow](../.github/workflows/platform-smoke.yml) runs the two-rank
example on Linux and macOS with a separate installation built from the same commit.
We then add the locked test group and check the
[0.9.4 public names and signatures](../tests/test_public_api_snapshot.py)
against both installations. We require executed public API, TorchMetrics and
WAV decoding tests in each environment.

Both archives hold one compiled file per system for the sample loops. In each run, one job per system
compiles [the C source](../src/torchzimtohrli/_cpu_loops.c) with
[our build script](../tools/build_cpu_loops.py), compares its scores with the PyTorch loops and hands
that file to the package jobs. The audit checks that each file is for the system in its name and that
the Linux files need no newer glibc than 2.28. The manifest records their SHA-256 digests. No single
machine can build all four, so a release uses the archives of its main commit's CI run. We keep them
for seven days as the `candidate` artifact. `make cpu-loops` builds only the file for
the machine it runs on.

The workflow prints `dist/manifest.json` to the job log. CI discards the archives of a pull
request with the worker. We upload no source audio or native reference binaries. The
[candidate freeze](https://github.com/turian/torchzimtohrli/issues/25)
requires separately retained, reviewed bytes and a retrieval check. A rebuild
requires fresh qualification.

We check [the installed module bytes](installed.md) before scoring and
exercise [an alignment tie at zero distance](installed-tie.md). For the
listening benchmark we also [check the complete ODAQ stage](odaq.md).
