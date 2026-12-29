# Releasing torchzimtohrli

## Scope

[0.9.10](https://github.com/turian/torchzimtohrli/releases/tag/v0.9.10) is published, along with its
[paired verifier](https://github.com/turian/verifyzimtohrli/releases/tag/v0.9.10). We follow this guide for the next release.
CI keeps the archives of a main commit for seven days and discards those of a pull request. A release publishes
the kept archives. Public release needs a retained wheel and sdist, independent [artifact qualification](https://github.com/turian/verifyzimtohrli/issues/9) and owner approval on [the release tracking issue](https://github.com/turian/torchzimtohrli/issues/12).

## Which CUDA kernels do we ship?

We compare the [GPU manifest](../src/torchzimtohrli/gpu-capabilities.json)
with the expected bytes in both the wheel and the source archive.
The custom tier lists the bank, bank_adjoint, fir, local_grid, repeat_sum,
resonate, resonate_adjoint, trailing_sum and walk kernels compiled with NVRTC.
We check the pinned wheel independently in
[verifyzimtohrli](https://github.com/turian/verifyzimtohrli/issues/300).
Only runtime observations establish which code actually ran.

## Coordinate the pair

We follow the [shared release procedure](https://github.com/turian/verifyzimtohrli/blob/main/docs/release.md#coordinate-the-pair)
for matching version tags, worker timing, evidence and approvals.
We bump the version in three steps so the installed-tie cross-check stays green.

1. **verifyzimtohrli first.** We bump `Cargo.toml`, `Cargo.lock`,
   `fuzz/Cargo.lock`, `lakefile.toml` and `CITATION.cff`. `src/bin/tie.rs`, `src/bin/candidate.rs`
   and `scripts/check_permissions.rs` accept the crate version on their own.
   In each we add the outgoing version as a literal, because the bump
   otherwise drops support for it. We also add it to the two `matches!` in
   `candidate.rs` and to `VERSIONS` in `scripts/gpu_sweep/capabilities.rs`, or we
   would stop opening its published archives. We update the version cases in
   `tests/tie.rs`, `tests/candidate.rs`, `tests/permissions.rs` and
   `tests/application.rs`. We remove `date-released` from `CITATION.cff` and run
   `make update-citation`. The tag needs a dated citation, so once we know the
   release day we add the date and run it again.
2. **torchzimtohrli second.** We pin the merged verifyzimtohrli commit in
   [the CI workflow](../.github/workflows/ci.yml) and in
   [`compare_tie.py`](../scripts/compare_tie.py), which must agree, and bump these
   places in the same change.
   - `pyproject.toml`, then `uv.lock` with `make lock`.
   - `version` in `CITATION.cff`, then the README citation with
     `make update-citation`.
   - `VERSION` in `tools/check_dist.py`.
   - Every version in [the publisher](../.github/workflows/publish.yml),
     [the staging workflow](../.github/workflows/stage.yml) and the
     [publishing section](#publish-and-verify) below.
   - The expected and rejected versions in `tests/test_dist.py`,
     `tests/test_installed_tie.py`, `tests/test_publish.py` and
     `tests/test_release.py`.
3. **After publication.** The [installed-gradient check](https://github.com/turian/verifyzimtohrli/blob/main/src/bin/installed-gradient.rs)
   and the [score laws](https://github.com/turian/verifyzimtohrli/blob/main/src/bin/score-laws.rs)
   each name one published wheel by version and SHA-256. Their
   [workflow](https://github.com/turian/verifyzimtohrli/blob/main/.github/workflows/pinned-claims.yml)
   downloads that wheel from PyPI, [their lanes](https://github.com/turian/verifyzimtohrli/blob/main/.github/wheel-claims.mk)
   name its file, and the [checkpoint claim](https://github.com/turian/verifyzimtohrli/blob/main/.github/workflows/metric-subclass.yml)
   downloads it too. We move them all to the new wheel and keep the older wheels that must
   show a known failure. `FIXED_VERSION` and `FIXED_WHEEL` in
   `src/claim_provenance.rs` move with the workflow. We add the new digests to
   `PUBLISHED` in `check_permissions.rs` and extend the download loop in
   `candidate.yml`. We then update the [support matrix](support-matrix.md), README, `docs/omnibus.md`
   and `docs/packaging.md` with the published links and results.

Before each step we search both repositories for the outgoing version with
`git grep -nF "$OLD_VERSION"` to catch any place this list misses.

The [publisher](../.github/workflows/publish.yml) requires the staged commit,
the product tag and Torch main to agree. We land all changes before freezing
the archives and keep main at that revision through the download check.

## Prepare

We start in a clean checkout of the reviewed main commit with authenticated
`gh`, jq, GNU sha256sum, Python 3.11 or later and uv. We set the variables
once and keep them in the same shell throughout the checks.

```sh
set -eu
VERSION=$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')
TAG="v$VERSION"
SDIST="torchzimtohrli-$VERSION.tar.gz"
WHEEL="torchzimtohrli-$VERSION-py3-none-any.whl"
SHA=$(git rev-parse HEAD)
test "$SHA" = "$(gh api repos/turian/torchzimtohrli/git/ref/heads/main --jq .object.sha)"
python3 scripts/release.py --ref "$SHA"
# To resume instead, run python3 scripts/release.py --ref "$SHA" --run "$RUN_ID"
```

We require one successful installation step and one successful 31-sample
CPU control step per Python version. The first runs in the job that installs
the package and the second in the job that tests the source. A commit with
these two kinds of job needs all eight to pass, two for each of the four Python
versions. If it ships the C loops, the four jobs that compile them must pass too. Older
commits ran both in one job, and we read either layout. We
recognize the recorded names before and after the
[cosine sensitivity check](cpu-witness.md) was added. An earlier run
provides evidence only for the controls it executed. We derive the applicable
steps from the reviewed workflow and require the [minimum set](../scripts/release.py)
from [the workflow qualification change](https://github.com/turian/torchzimtohrli/pull/365)
onward. To apply the earlier rules we require local Git history proving the
commit predates that change. Missing, duplicate, skipped or failure-tolerant
required steps fail the check. We compare the installed
alignment receipts with the source commit, archive and module hashes
in the primary manifest and require identical original observations for
the sdist and wheel on each interpreter. We check the deliberate tie fault and the
restored execution. For workflows that include the extra Torch 2.15
step we also require that step to pass on the shared interpreter.
That step logs one `INSTALLED_WHEEL` receipt. We require Torch 2.15.0+cpu, the
TorchMetrics version in the commit's `uv.lock`, and the primary manifest's
commit, interpreter, manifest and wheel digests, module count and test counts.
One earlier revision ran the step without the receipt, and there we check only
that the step passed. We read workflow and lock files from the local checkout,
so we run the command inside a clone that holds the commit. A missing Git
object blocks the check. GitHub may serve only a combined log per job. A
missing combined log fails with `expected one job log`. A failed step fails
the run, so the check stops first with `concluded failure`. A skipped step in
a successful job fails with `did not pass`.
The historical log reader reports step completion separately from the
primary manifest. It cannot recover any discarded package bytes.

The read-only check prints the run, attempt and digests per interpreter. Exit 0 means the hosted package rehearsal passed, 1 means a check failed, 2 means blocked and 3 means pending. We [reject private classifiers](../tools/check_dist.py) in both archives. We keep the files private until separate publication approval. Follow the [sdist → wheel build and offline examples](packaging.md). We [retain and restore](retain.md) one reviewed manifest, sdist and wheel.
We record the three digests and suite and policy pins on
[the release-candidate issue](https://github.com/turian/torchzimtohrli/issues/25).

We fetch the archives that the job `Installed package` tested, within seven days of the run. We
cannot build them again, because each system compiles its own file. `RUN_ID` is the run that the check above
printed. The last line below prints the folder with the three files, which the next step needs. We compare the
manifest's digest with the one that the job printed in its log.

```sh
CANDIDATE=$(mktemp -d)
gh run download "$RUN_ID" --repo turian/torchzimtohrli --pattern 'candidate-*' --dir "$CANDIDATE"
ls -d "$CANDIDATE"/candidate-*
```

On the approved build worker we follow the [retention procedure](retain.md)
with independent private destinations. We check each digest from the freeze
record on the restored copies. We stop on the first failure.

```sh
printf '%s  %s\n' "$MANIFEST_SHA256" "$RESTORED/manifest.json" | sha256sum --check --strict
printf '%s  %s\n' "$SDIST_SHA256" "$RESTORED/$SDIST" | sha256sum --check --strict
printf '%s  %s\n' "$WHEEL_SHA256" "$RESTORED/$WHEEL" | sha256sum --check --strict
```

## Qualify the exact artifacts

We recheck the restored files with the independent manifest pin.

```sh
uv run --locked --offline --no-sync python -I -S -B tools/check_dist.py \
  --verify-manifest "$RESTORED/manifest.json" --expected-sha256 "$MANIFEST_SHA256"
```

We install that wheel outside both checkouts. We pin the reference,
inputs, profiles and independent CPU and CUDA budgets before comparison.
We follow [independent artifact qualification](https://github.com/turian/verifyzimtohrli/issues/9)
and record run IDs, devices, verdicts and any missing evidence on
[the release-candidate issue](https://github.com/turian/torchzimtohrli/issues/25).

* We run [full ODAQ](odaq.md) only for a permitted purpose under all
  source terms. On each device we score 210 full-length trial rows
  covering 194 distinct ordered PCM pairs and 22 references. We keep
  anchors and repeated trials, omit hidden references and compare all
  420 raw channel distances before stereo RMS. We report signed and
  absolute Spearman correlations against the [pooled mean](https://github.com/turian/verifyzimtohrli/blob/main/docs/odaq.md#what-we-measure)
  of 26 original and 16 BSU ratings per trial–file pair.
* We run at least 64 separate diagnostic controls. We check stages and
  paths, demonstrate failures and restored passes, and repeat the
  short-window gradient checks and [downstream application replay](https://github.com/turian/verifyzimtohrli/issues/21).
  We record forward speed and peak memory on the tested systems.
* We defer the [192-pair, 32-reference holdout](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-7735597021)
  to follow-up research. We draw no conclusion about unheard material.

### Custom CUDA verification matrix

Before tagging a release that changes CUDA kernel compilation, loading or
execution, we run four standalone GPU checks and record their run IDs and
environments alongside the qualification receipts:

1. **Multi-architecture SASS/CUBIN sweep.** We run
   `tools/modal_cuda.py --gpu <T4|A10|A100-40GB|L40S|H200|B200|RTX-PRO-6000>`
   across the target architectures (`sm_75` through `sm_120`), verifying
   `\x7fELF` CUBIN module loads and fused-versus-eager parity across
   `tests/test_cuda_*.py`. On each architecture we also run the sweep and
   gradient [observers](../tools/verification/README.md#observe-the-cuda-gradient-kernels)
   on the retained wheel for the [verifier's sweep](https://github.com/turian/verifyzimtohrli/blob/main/docs/gpu-sweep.md).
2. **Older-driver / newer-NVRTC compatibility.** We test a host driver older
   than the bundled NVRTC within the same CUDA major release (for example,
   driver `580` / CUDA `13.0` with NVRTC `13.2.x` on H200), together with a
   forced-PTX crash negative control and a PTX-gate fallback control.
3. **Sanitizer checks.** We run `compute-sanitizer` (`memcheck`, `racecheck`,
   `initcheck` and `synccheck`) with `PYTORCH_NO_CUDA_MEMORY_CACHING=1` and a
   fail-closed out-of-bounds negative control.
4. **Multi-GPU device and stream isolation.** We run `tests/test_cuda_multigpu.py`
   on a multi-GPU host (`2×L40S` via `--gpu L40S:2 -- tests/test_cuda_multigpu.py`) with CUPTI device and
   stream-ID assertions. Our recorded pairs (L4 and L40S) have no NVLink, so NVLink
   pairs with peer access enabled are untested.

### Search for differences from Google

Before a release, and whenever we change the pinned Google revision, we run the
[shrinking search](../tools/pyohrli_fuzz/README.md#shorten-a-difference) on the
commit to be released and record its verdict, Modal run and cost.

We keep restricted inputs, predictions and private worker details out of public artifacts.

## Decide

We reinstall the retained wheel and replay a reference pair. We stop on
missing evidence. We record owner approval for these hashes on
[the release tracking issue](https://github.com/turian/torchzimtohrli/issues/12). Changed bytes
or required policy restart qualification. We link the
[verifier runbook](https://github.com/turian/verifyzimtohrli/blob/main/docs/release.md)
for the Lake and Cargo consumer checks. Only the Torch package goes to PyPI.

## Publish and verify

We keep `make deploy` blocked. The [manual workflow](../.github/workflows/publish.yml)
can publish **only 0.9.10** from `refs/tags/v0.9.10`, paired with the
[staging workflow](../.github/workflows/stage.yml) for approved release assets.
Before dispatch we need a frozen pair, the independent
[artifact qualification pass](https://github.com/turian/verifyzimtohrli/issues/9),
[release authorization](https://github.com/turian/torchzimtohrli/issues/12),
the GitHub `pypi` environment deployment-branch policy rotated
from `tag: v0.9.9` to `tag: v0.9.10`, and the
[PyPI Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
for `turian/torchzimtohrli`, workflow `publish.yml`, environment `pypi`.

1. **Stage only after permission to share.** This repository is public.
   We keep the [private copy](retain.md) separate. A future successful push
   or manual workflow on `main` at the frozen commit must stage a single
   immutable Actions artifact containing exactly `manifest.json`,
   `$SDIST` and `$WHEEL`
   at its root. We copy the original files unchanged and record the run,
   attempt and artifact ID on the release-candidate issue. We exclude private evidence.
2. **Review the dispatch.** After the tag check below, we supply `artifact_id` and take `manifest_sha256` independently from
   the release-candidate issue. We compare the run summary with the authorized commit and all three
   hashes before approving the `pypi` deployment. We review the producer and
   independent qualification receipt ourselves. The workflow checks provenance and bytes but
   cannot decide qualification or sharing rights.
3. **Check the result.** Only the protected job can request OIDC. It requires
   recorded approval from `turian`, rechecks both files and refs and requires
   a PyPI version lookup to return 404. We inspect the separate download
   check even after upload failure. It requires exactly two unyanked files
   with matching registry and downloaded SHA-256 values. On partial upload
   or uncertainty we stop and reconcile on the release tracking issue. We require a new dispatch
   and approval for any retry. We cannot reuse uploaded filenames.
   We can [yank](https://docs.pypi.org/project-management/yanking/)
   a withdrawn release.

Before dispatch we fetch the public tag and set `FROZEN_SHA` from the
independent freeze record. In the product checkout we run

```sh
test "$SHA" = "$FROZEN_SHA"
test "$(git cat-file -t "refs/tags/$TAG")" = tag
test "$(git rev-parse "refs/tags/$TAG^{commit}")" = "$FROZEN_SHA"
test "$(gh api repos/turian/torchzimtohrli/git/ref/heads/main --jq .object.sha)" = "$FROZEN_SHA"
```

**In the first minutes after an upload PyPI can still give an old answer.** It lets caches keep
the index that `uv` and `pip` read for 10 minutes (`cache-control: max-age=600`). `uv` can then stop with
"there is no version of torchzimtohrli==X.Y.Z". [Three installs of torch2fmodel 0.9.10](https://github.com/turian/torch2fmodel/issues/743#issuecomment-8174119653)
met this error while others worked, and we infer that some servers still gave out an old index.
So we wait 12 minutes after the upload before our own clean installs. If one still misses the version,
we keep its log and repeat the whole check, not only the part that failed.

After upload we download both files into a fresh directory with the reviewed
manifest and repeat the manifest command above with `RESTORED` set to
that directory. We finish outside both checkouts in an empty environment.
We set `WHEEL_SHA256` from the release-candidate issue. We use copies of the [tensor](../examples/tensors.py) and
[WAV](../examples/score_wav.py) examples from the tag and an aligned
48 kHz PCM16 pair.

```sh
uv venv --python 3.13.18
printf 'torchzimtohrli==%s --hash=sha256:%s\n' "$VERSION" "$WHEEL_SHA256" > wheel.txt
uv --no-config --no-cache pip install --no-deps --only-binary :all: --require-hashes -r wheel.txt
uv --no-config pip install "torchzimtohrli==$VERSION"
uv pip check
.venv/bin/python -I score_wav.py reference.wav prediction.wav
uv --no-config pip install "torchzimtohrli[metrics]==$VERSION"
uv pip check
.venv/bin/python -I tensors.py
```

We record the registry links, hashes, resolved versions and example results on the release tracking issue.

We check that the published GitHub Release names the reviewed tag.

```sh
gh release view "$TAG" --repo turian/torchzimtohrli --json url,tagName,isDraft |
  jq -er --arg tag "$TAG" 'select(.tagName == $tag and .isDraft == false) | .url'
```

We check both links and the published hashes against the freeze record before closing the release tracking issue.
