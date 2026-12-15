# Releasing torchzimtohrli 0.9.0

## Scope

We rehearse privately. CI discards its archives. Public release needs a retained wheel and sdist, independent [V20 qualification](https://github.com/turian/verifyzimtohrli/issues/9) and owner approval on [T23](https://github.com/turian/torchzimtohrli/issues/12).

## Prepare

```sh
python3 scripts/release.py --ref "$SHA"                      # full main commit
python3 scripts/release.py --ref "$SHA" --run "$RUN_ID"      # resume a specific CI run
```

We require one successful installation step and one successful 31-sample
CPU control step per job. We recognize the recorded names before and after
the [cosine sensitivity check](cpu-witness.md) was added. An earlier run
provides evidence only for the controls it executed. Missing, duplicate
or skipped required steps fail the check. We compare the installed
alignment receipts with the source commit, archive and module hashes
in the primary manifest. We check the deliberate tie fault and the
restored execution. For workflows that include the extra Torch 2.15
step we also require that step to pass on the shared interpreter.
The historical log reader reports step completion separately from the
primary manifest. It cannot recover any discarded package bytes.

The read-only check prints the run, attempt and digests per interpreter. Exit 0 means the hosted package rehearsal passed, 1 means a check failed, 2 means blocked and 3 means pending. For a publishable candidate, change the [private classifier](../pyproject.toml) and its [audit](../tools/check_dist.py) before building. Follow the [sdist → wheel build and offline examples](packaging.md). We [retain and restore](retain.md) one reviewed manifest, sdist and wheel.
We record the three digests and suite and policy pins on
[T22](https://github.com/turian/torchzimtohrli/issues/25).

## Qualify the exact artifacts

We recheck the restored files with the independent manifest pin.

```sh
uv run --locked --offline --no-sync python -I -S -B tools/check_dist.py \
  --verify-manifest "$RESTORED/manifest.json" --expected-sha256 "$MANIFEST_SHA256"
```

We install that wheel outside both checkouts. We pin the reference,
inputs, profiles and independent CPU and CUDA budgets before comparison.
We follow [V20](https://github.com/turian/verifyzimtohrli/issues/9)
and record run IDs, devices, verdicts and any missing evidence on T22.

* We run [full ODAQ](odaq.md) only for a permitted purpose under all
  source terms. On each device we score 210 full-length trial rows
  covering 194 distinct ordered PCM pairs and 22 references. We keep
  anchors and repeated trials, omit hidden references and compare all
  420 raw channel distances before stereo RMS. We report signed and
  absolute Spearman correlations for the original and BSU ratings.
* We run at least 64 separate diagnostic controls. We check stages and
  paths, demonstrate failures and restored passes, and repeat the
  short-window gradient checks and [downstream application replay](https://github.com/turian/verifyzimtohrli/issues/21).
  We record forward speed and peak memory on the tested systems.
* We defer the [192-pair, 32-reference holdout](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-7735597021)
  to follow-up research. We draw no conclusion about unheard material.

We keep restricted inputs, predictions and private worker details out of public artifacts.

## Decide

Reinstall the retained wheel and replay a reference pair. Stop on missing evidence. Record owner approval for these hashes on T23. Changed bytes or required policy restart qualification.

## Publish and verify

We keep `make deploy` blocked. The [manual workflow](../.github/workflows/publish.yml)
can publish **only 0.9.0**. We have no staging producer yet. Before dispatch we need
the [classifier change](https://github.com/turian/torchzimtohrli/pull/145),
a frozen pair, the independent pass, T23 authorization and a
[PyPI Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
for `turian/torchzimtohrli`, workflow `publish.yml`, environment `pypi`.

1. **Stage only after permission to share.** This repository is public.
   We keep the [private copy](retain.md) separate. A future successful push
   or manual workflow on `main` at the frozen commit must stage a single
   immutable Actions artifact containing exactly `manifest.json`,
   `torchzimtohrli-0.9.0.tar.gz` and `torchzimtohrli-0.9.0-py3-none-any.whl`
   at its root. We copy the original files unchanged and record the run,
   attempt and artifact ID on T22. We exclude private evidence.
2. **Review the dispatch.** We select tag `v0.9.0` at the current tip of
   `main`, supply `artifact_id` and take `manifest_sha256` independently from
   T22. We compare the run summary with the authorized commit and all three
   hashes before approving the `pypi` deployment. We review the producer and
   V20 receipt ourselves. The workflow checks provenance and bytes but
   cannot decide qualification or sharing rights.
3. **Check the result.** Only the protected job can request OIDC. It requires
   recorded approval from `turian`, rechecks both files and refs and requires
   a PyPI version lookup to return 404. We inspect the separate download
   check even after upload failure. It requires exactly two unyanked files
   with matching registry and downloaded SHA-256 values. On partial upload
   or uncertainty we stop and reconcile on T23. We require a new dispatch
   and approval for any retry. We cannot reuse uploaded filenames.
   We can [yank](https://docs.pypi.org/project-management/yanking/)
   a withdrawn release.

We also download both files into a fresh directory with the reviewed
manifest and repeat the manifest command above with `RESTORED` set to
that directory. We finish outside both checkouts in an empty environment.
We set `WHEEL_SHA256` from T22. We use copies of the [tensor](../examples/tensors.py) and
[WAV](../examples/score_wav.py) examples from the tag and an aligned
48 kHz PCM16 pair.

```sh
uv venv --python 3.13.18
printf 'torchzimtohrli==0.9.0 --hash=sha256:%s\n' "$WHEEL_SHA256" > wheel.txt
uv --no-config --no-cache pip install --no-deps --only-binary :all: --require-hashes -r wheel.txt
uv --no-config pip install torchzimtohrli==0.9.0
uv pip check
.venv/bin/python -I tensors.py
.venv/bin/python -I score_wav.py reference.wav prediction.wav
```

We record the registry links, hashes, resolved versions and example results on T23.
