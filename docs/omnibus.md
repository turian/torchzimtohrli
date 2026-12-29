# Development guide

This guide routes each development question to the work item that answers it
and each scorer stage to its reference page. The
[product roadmap](https://github.com/turian/torchzimtohrli/issues/1)
tracks scope and dependencies. Each linked work item holds its acceptance
criteria and current results.

We [migrate reference-first calls](../COMPATIBILITY.md#upgrading-from-093-to-094)
before upgrading to [the published 0.9.10 files](https://pypi.org/project/torchzimtohrli/0.9.10/#files).
The [release notes](https://github.com/turian/torchzimtohrli/releases/tag/v0.9.10)
identify the archives and the [paired verifier](https://github.com/turian/verifyzimtohrli/releases/tag/v0.9.10).
We propose to keep the [public scoring API](../README.md#what-we-plan-to-keep-stable-in-1x)
in 1.x. [Training](../README.md#what-changes-for-training) remains experimental.
Alignment can leave part of the prediction unexamined, and clipping can
suppress gradients.

## Where to start

| Question | Work items |
| --- | --- |
| Which Python, Torch, CPU and GPU configurations did we test? | [0.9.10 support matrix and 1.0 checks](support-matrix.md) |
| What do the caller and the reference agree on? | [Tensor contract](https://github.com/turian/torchzimtohrli/issues/2) and [Profile comparison](https://github.com/turian/verifyzimtohrli/issues/15) |
| Where does the baseline spend its time? | [Native baselines](https://github.com/turian/torchzimtohrli/issues/15), [Filterbank prototype](https://github.com/turian/torchzimtohrli/issues/16) and [Alignment prototype](https://github.com/turian/torchzimtohrli/issues/17) |
| How do samples become perceptual frames? | [Input validation](https://github.com/turian/torchzimtohrli/issues/18), [Rotators](https://github.com/turian/torchzimtohrli/issues/3), [Resonator](https://github.com/turian/torchzimtohrli/issues/19) and [Perceptual mapping](https://github.com/turian/torchzimtohrli/issues/4) |
| How do frames become a distance? | [Alignment](https://github.com/turian/torchzimtohrli/issues/5), [Modified NSIM](https://github.com/turian/torchzimtohrli/issues/6) and [Single-pair scoring](https://github.com/turian/torchzimtohrli/issues/20) |
| What must accelerated execution preserve? | [CPU agreement](https://github.com/turian/torchzimtohrli/issues/21), [Batching](https://github.com/turian/torchzimtohrli/issues/7), [CUDA](https://github.com/turian/torchzimtohrli/issues/22), [Memory](https://github.com/turian/torchzimtohrli/issues/13) and [Gradients](https://github.com/turian/torchzimtohrli/issues/8) |
| Which changes improve the actual workload? | [Optimization](https://github.com/turian/torchzimtohrli/issues/23), [Measurements](https://github.com/turian/torchzimtohrli/issues/11) and [Application adapter](https://github.com/turian/torchzimtohrli/issues/9) |
| Which bytes did we check? | [Public examples](https://github.com/turian/torchzimtohrli/issues/24), [Distribution tests](https://github.com/turian/torchzimtohrli/issues/10), [Candidate](https://github.com/turian/torchzimtohrli/issues/25), [Independent checks](https://github.com/turian/verifyzimtohrli/issues/9) and [Release](https://github.com/turian/torchzimtohrli/issues/12) |

## The first implementation decision

We develop the stages in a different order from the signal flow.
[Google’s analyzer](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L481-L500) combines the resonator output
and a linear filter output before driving the 128 rotators. We can therefore
replay the rotators on recorded inputs first, then verify the composed waveform
path against the same trace.

We keep the Torch runtime independent of the verification suite. An
[optional JAX investigation](https://github.com/turian/torchzimtohrli/issues/14)
can reuse the numerical fixtures after the release.

## Working in this checkout

We run `make help` for the available checks and use the
[installation guide](packaging.md) for the locked environment and the
two independent distribution installs. We follow the [release procedure](release.md)
to retain the candidate, qualify it and verify the published bytes. The main
[functional and stateful interfaces](../README.md) follow TorchMetrics Audio.
The [API reference](api.md) describes the keyword-only reference-first helper
and the channel folds.

We can trace a waveform through [FIR and resonance](resonator.md),
[rotators](filterbank.md), [perceptual mapping](perceptual.md),
[alignment](alignment.md) and [similarity](nsim.md). We separate the
[derivative probes](backward.md),
[staged application replay](https://github.com/turian/verifyzimtohrli/blob/809cb609ec4e765130abb71e59d764113341db60/docs/application.md) and
[benchmark harness](benchmark.md) from release qualification.

We require finite float32 waveforms in [−1, 1] on both sides.
We [moved the staged worker](https://github.com/turian/torchzimtohrli/issues/329)
to `metric_environments/torchzimtohrli/score_pairs.py` in audio-factors.
There we clip copies of the staged waveforms for scoring and report the
original levels alongside each pair's channel distances.

We prioritize [automatic forward scoring](streaming.md#automatic-cuda-forward-scoring)
for the first release. We retain short-window autograd regression tests and
track [accelerated backward and derivative qualification](https://github.com/turian/torchzimtohrli/issues/8)
after that release.

For device work we check the [full batch](batch.md) and the
[ordered alignment decisions](cuda-alignment.md) separately. We record
[device and timing settings](measurement.md) with each measurement.
We use [forward stage timings](stages.md) to locate expensive operations. We [time Google's CPU scorer and our CUDA call on one host](paired.md).
For the filterbank we [replay coefficients](coefficient-replay.md) to isolate
device differences and [compare recurrences](recurrence.md) to measure drift.
To locate where two CPU replays first differ we record the
[two-control CPU witness](cpu-witness.md).
The [compact alignment prototype](compact-alignment.md) compares storage
for the same path decisions.

## Dependency updates

[Dependabot](../.github/dependabot.yml) waits 14 days for routine updates.
The bot's delay excludes security proposals. Our [uv cutoff](../pyproject.toml)
also covers transitive packages and **does apply to security fixes**. A recent
fix may need a manual PR before the bot can resolve it.

We keep Torch out of `constraint-dependencies`, because an exact pin there makes
every Torch proposal fail without opening a PR. `uv.lock` holds the tested
versions, and `uv lock` keeps them until someone asks for an upgrade. The bot
moves only the lock. Our [CI workflow](../.github/workflows/ci.yml) names the
versions it expects, so the bot's PR fails until we review the new release and
update them.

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
check. We check the resulting lock with the pinned installer in CI.
We use `uv_build` 0.13.15 to build the package in CI and on GPU workers.
CI's package build installs the backend from `uv.lock`, which checks its SHA-256
hash. Update the lock, the build group and the GPU launchers with the pin in
`pyproject.toml`, or `make check-deps` fails.

We run `make check-deps` in CI to check weekly Dependabot coverage, the
14-day cooldown for routine proposals and consistent GitHub Action pins.
We also check the uv cutoff.

Run `make audit` in a trusted checkout with uv. We send `GH_TOKEN` or
`GITHUB_TOKEN` to GitHub when either is set and otherwise query without
authentication. We withhold the token from redirected requests. We look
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
