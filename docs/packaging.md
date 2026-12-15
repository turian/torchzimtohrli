# Which package did we test?

We build a private development snapshot with version `0.9.0`. A version string
can refer to many builds. We identify each archive by its SHA-256 and keep
the source commit and lock digest alongside it. The
[installed-distribution checks](https://github.com/turian/torchzimtohrli/issues/10)
cover the Python package. The
[independent numerical checks](https://github.com/turian/verifyzimtohrli/issues/9)
require their own frozen fixtures, budgets, hardware and candidate digest.

## Reproduce the development checks

We run `make test` or `make verify` at a pushed commit to wait for the
[CI workflow](../.github/workflows/ci.yml). Both commands need Go, the
installed `bakery ci-wait` and GitHub read access. We can also inspect the
workflow directly on GitHub. We use `make help` to see the available targets.
We leave deployment disabled.

We pin uv and its [build backend](https://docs.astral.sh/uv/concepts/build-backend/)
to 0.13.8. On GitHub-hosted Ubuntu 24.04 x86-64 we request CPython 3.13.18
for pull requests and add 3.12.16 on main. The [lock](../uv.lock) selects
Torch 2.14.1+cpu from the [CPU index](https://download.pytorch.org/whl/cpu/)
on Linux and TorchMetrics 1.9.0 from PyPI. It also resolves macOS arm64 for
development. We make no macOS or CUDA qualification claim from Linux CI.
The [installation constraints](../pyproject.toml) allow compatible patch
updates. We report test results only for the exact environment exercised.

For a small local consistency check we run `uv lock --check`. We run the
following sequence on a clean CI worker with the requested interpreter.
The workflow sets the thread limits and isolates the final step in a
network namespace with no external interfaces.

```sh
uv sync --locked
uv run --locked --offline python -m pytest -q
build_env="$(mktemp -d)/package-build"
UV_PROJECT_ENVIRONMENT="$build_env" uv sync --locked --offline --only-group build
uv build --offline --no-build-isolation --python "$build_env/bin/python" --sdist
uv build --offline --no-build-isolation --python "$build_env/bin/python" \
  --wheel dist/*.tar.gz --out-dir dist
uv run --locked --offline --no-sync python -I tools/check_dist.py
```

We use a separate environment containing only the locked build backend.
Installing it directly from the lock lets us build offline without a cached
package index. We compare the original project file and the backend’s
TOML 1.0 transcription in the source archive.

We audit both archives against an explicit list of modules, notices, licenses
and metadata. We check that an added recording would fail. We install each
archive in its own temporary environment outside the checkout. We remove
the sdist build backend before exercising the installed code. The
[installation probe](../tools/check_dist.py) checks the import location,
injects the checkout to confirm rejection and runs the
[tensor](../examples/tensors.py) and [PCM16 WAV](../examples/score_wav.py)
examples with only runtime dependencies. We then add the locked test group
and require executed public API, TorchMetrics and WAV decoding tests in each
environment.

The workflow prints `dist/manifest.json` to the job log. CI discards the
development archives with the worker. We upload no package, source audio
or native reference binaries. The
[candidate freeze](https://github.com/turian/torchzimtohrli/issues/25)
requires separately retained, reviewed bytes and a retrieval check. A rebuild
requires fresh qualification.

We check [the installed module bytes](installed.md) before scoring. For the
listening benchmark we also [check the complete ODAQ stage](odaq.md).
