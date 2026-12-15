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

The read-only check prints the run, attempt and digests per interpreter. Exit 0 means the hosted package rehearsal passed, 1 means a check failed, 2 means blocked and 3 means pending. We [reject private classifiers](../tools/check_dist.py) in both archives. We keep the files private until separate publication approval. Follow the [sdist → wheel build and offline examples](packaging.md). We [retain and restore](retain.md) one reviewed manifest, sdist and wheel.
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

`make deploy` currently exits 2. Once T23 authorizes a PyPI path, publish the retained files, download both from PyPI into a fresh directory with the reviewed manifest and repeat the manifest command above with `RESTORED` set to that directory. Install by version outside both checkouts, rerun the [tensor](../examples/tensors.py) and [WAV](../examples/score_wav.py) examples, and record both hashes, their registry links and example results on T23. PyPI reserves uploaded filenames. A withdrawn version can be [yanked](https://docs.pypi.org/project-management/yanking/).
