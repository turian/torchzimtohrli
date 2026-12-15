# Development guide

The [product roadmap](https://github.com/turian/torchzimtohrli/issues/1)
tracks scope and dependencies. The identifiers below are stable planning
references. Follow the links for acceptance criteria and current results.

## Where to start

| Question | Work items |
| --- | --- |
| What do the caller and the reference agree on? | [T01 · Tensor contract](https://github.com/turian/torchzimtohrli/issues/2) and [V05 · Profile comparison](https://github.com/turian/verifyzimtohrli/issues/15) |
| Where does the baseline spend its time? | [T02 · Native baselines](https://github.com/turian/torchzimtohrli/issues/15), [T03 · Filterbank prototype](https://github.com/turian/torchzimtohrli/issues/16) and [T04 · Alignment prototype](https://github.com/turian/torchzimtohrli/issues/17) |
| How do samples become perceptual frames? | [T05 · Input validation](https://github.com/turian/torchzimtohrli/issues/18), [T06 · Rotators](https://github.com/turian/torchzimtohrli/issues/3), [T07 · Resonator](https://github.com/turian/torchzimtohrli/issues/19) and [T08 · Perceptual mapping](https://github.com/turian/torchzimtohrli/issues/4) |
| How do frames become a distance? | [T09 · Alignment](https://github.com/turian/torchzimtohrli/issues/5), [T10 · Modified NSIM](https://github.com/turian/torchzimtohrli/issues/6) and [T11 · Single-pair scoring](https://github.com/turian/torchzimtohrli/issues/20) |
| What must accelerated execution preserve? | [T12 · CPU agreement](https://github.com/turian/torchzimtohrli/issues/21), [T13 · Batching](https://github.com/turian/torchzimtohrli/issues/7), [T14 · CUDA](https://github.com/turian/torchzimtohrli/issues/22), [T15 · Memory](https://github.com/turian/torchzimtohrli/issues/13) and [T16 · Gradients](https://github.com/turian/torchzimtohrli/issues/8) |
| Which changes improve the actual workload? | [T17 · Optimization](https://github.com/turian/torchzimtohrli/issues/23), [T18 · Measurements](https://github.com/turian/torchzimtohrli/issues/11) and [T19 · Application adapter](https://github.com/turian/torchzimtohrli/issues/9) |
| Which bytes did we check? | [T20 · Public examples](https://github.com/turian/torchzimtohrli/issues/24), [T21 · Distribution tests](https://github.com/turian/torchzimtohrli/issues/10), [T22 · Candidate](https://github.com/turian/torchzimtohrli/issues/25), [V20 · Independent checks](https://github.com/turian/verifyzimtohrli/issues/9) and [T23 · Release](https://github.com/turian/torchzimtohrli/issues/12) |

## The first implementation decision

The order in which we develop stages differs from their signal flow.
[Google’s analyzer](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L481-L500) combines the resonator output
and a linear filter output before driving the 128 rotators. We can first
replay the rotators on recorded inputs, then verify the composed waveform
path against the same trace.

We’ll keep the Torch runtime independent of the verification suite. An
[optional JAX investigation](https://github.com/turian/torchzimtohrli/issues/14)
can reuse the numerical fixtures after the release.

## Working in this checkout

We run `make help` for the available checks and use the
[installation guide](packaging.md) for the locked environment and the
two independent distribution installs. We follow the [release procedure](release.md)
to retain the candidate, qualify it and verify the published bytes. We follow TorchMetrics Audio
for the main [functional and stateful interfaces](../README.md).
We retain [reference-first helpers](api.md) for explicit channel folds.

We can trace a waveform through [FIR and resonance](resonator.md),
[rotators](filterbank.md), [perceptual mapping](perceptual.md),
[alignment](alignment.md) and [similarity](nsim.md). We separate the
[derivative probes](backward.md), [staged application](adapter.md) and
[benchmark harness](benchmark.md) from release qualification.

We prioritize [automatic forward scoring](streaming.md#automatic-cuda-forward-scoring)
for the first release. We retain short-window autograd regression tests and
track [accelerated backward and derivative qualification](https://github.com/turian/torchzimtohrli/issues/8)
after that release.

For device work we check the [full batch](batch.md) and the
[ordered alignment decisions](cuda-alignment.md) separately. We record
[device and timing settings](measurement.md) with each measurement.
We use [forward stage timings](stages.md) to locate expensive operations.
For the filterbank we [replay coefficients](coefficient-replay.md) to isolate
device differences and [compare recurrences](recurrence.md) to measure drift.
The [compact alignment prototype](compact-alignment.md) compares storage
for the same path decisions.

## Dependency updates

[Dependabot](../.github/dependabot.yml) waits 14 days for routine updates.
The bot's delay excludes security proposals. Our [uv cutoff](../pyproject.toml)
also covers transitive packages and **does apply to security fixes**. A recent
fix may need a manual PR before the bot can resolve it.

For an urgent fix we record the advisory, exact package and version, reason and
expiry in the PR. In `[tool.uv]` we constrain that package to the reviewed
`name==version` in `constraint-dependencies` and set
`exclude-newer-package = { name = false }` using its actual name. We keep the
global cutoff, run `uv lock` and `uv lock --check`, review the diff and run
the installed-wheel tests. Once the version reaches 14 days we remove the
temporary exception and constraint, then regenerate and recheck the lock.

## Checking dependencies

Use `make lock` to resolve with uv 0.13.10. We pin the installer in CI and
check its version before running the maintenance commands. Dependabot uses
its own uv to propose changes. A direct `uv lock` skips the Makefile version
check. We check the resulting lock with the pinned installer in CI. The
separate `uv_build` backend stays at 0.13.8.

We run `make check-deps` in CI to check weekly Dependabot coverage, the
14-day cooldown for routine proposals and consistent GitHub Action pins.
We also check the uv cutoff.

Run `make audit` in a trusted checkout with uv and the GitHub CLI. We look
up release tags for action commits and send package names, ecosystems and
versions to [OSV](https://osv.dev/). The [audit script](../scripts/dependencies.py)
checks registry entries in uv and Cargo locks, pinned experiment requirements,
citation tools and Actions. A match makes the command fail so we can review
the affected code. An empty result applies only to the versions we queried
that day. System packages, toolchain binaries and vendored sources require
separate checks.

## Software citation

We read the software version from `pyproject.toml`.
We keep the author and repository URL in `CITATION.cff`.
Run `make update-citation` to refresh the citation and `make cite` to print
BibTeX for a clean checkout.
CI checks for drift, validates the file
against the [CFF 1.2.0 schema](https://github.com/citation-file-format/citation-file-format/blob/396f738fb025b1d8acdb02a56ffc923f95dc8999/schema.json) and rejects a numeric family name.
Until we set `date-released` in the citation file, the entry describes a
development snapshot. Include a top-level `doi` only for that release.

[Back to the project](../README.md)
