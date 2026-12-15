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

The read-only check prints the run, attempt and digests per interpreter. Exit 0 means the hosted package rehearsal passed, 1 means a check failed, 2 means blocked and 3 means pending. For a publishable candidate, change the [private classifier](../pyproject.toml) and its [audit](../tools/check_dist.py) before building. Follow the [sdist → wheel build and offline examples](packaging.md). Privately retain the reviewed bytes, manifest, trusted manifest digest and suite/policy pins on [T22](https://github.com/turian/torchzimtohrli/issues/25).

## Qualify the exact artifacts

```sh
uv run --locked --offline --no-sync python -I tools/check_dist.py --verify-manifest "$STAGE/manifest.json" --expected-sha256 "$EXPECTED_SHA256"
```

Hand the verified wheel to [V20](https://github.com/turian/verifyzimtohrli/issues/9) with the pinned CPU/GPU profiles. Reuse an authorized worker or provision and release one under existing permissions. Record run IDs, devices and verdicts on T22. Keep the [210 ODAQ listening trials](odaq.md) separate from the 192 real-pair, 32-reference qualification minimum and 64 diagnostic controls. [Shared hardware profiles](https://github.com/turian/torch2fmodel/issues/244)

## Decide

Reinstall the retained wheel and replay a reference pair. Stop on missing evidence. Record owner approval for these hashes on T23. Changed bytes restart qualification.

## Publish and verify

`make deploy` currently exits 2. Once T23 authorizes a PyPI path, publish the retained files, download both from PyPI and repeat the manifest command above. Install by version outside both checkouts, rerun the [tensor](../examples/tensors.py) and [WAV](../examples/score_wav.py) examples, and record both hashes, their registry links and example results on T23. PyPI reserves uploaded filenames. A withdrawn version can be [yanked](https://docs.pypi.org/project-management/yanking/).
