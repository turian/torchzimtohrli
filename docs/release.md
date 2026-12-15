# Releasing torchzimtohrli

## Scope

We plan to publish two files for 0.9.0, the wheel and source distribution
(sdist). In a dry run we build, stage and qualify privately, then stop before
upload. A public release requires its own final-version bytes and approval.
Our CI exercises development packages. Its workers discard the archives after
printing the manifest. We still need a retained candidate, an independent
verdict on its wheel and an authorized PyPI publication path. [Product roadmap](https://github.com/turian/torchzimtohrli/issues/1)

## Prepare

1. From a clean, reviewed commit, run the [offline build and installation sequence](packaging.md#reproduce-the-development-checks) on an approved build box or CI worker. Build the sdist first, then the wheel from that sdist. `make verify` reports the hosted CI result for a pushed commit.
2. Audit file lists, dependency metadata, citation, licenses and notices. Run both archives in separate clean environments outside the checkout, with networking disabled. The [distribution checker](../tools/check_dist.py) checks installed module hashes, runs the tensor and WAV examples and rejects a shadowing checkout. [T21 distribution checks](https://github.com/turian/torchzimtohrli/issues/10)
3. For the release dry run, retain those exact archives and `dist/manifest.json` privately. Record the trusted manifest SHA-256 separately with the source commit, lock, support matrix, benchmark and adapter revisions, verifier revision and reference, corpus and policy digests. For a publishable candidate, a separate change must first update both the [private classifier](../pyproject.toml) and the [audit that requires it](../tools/check_dist.py). Rebuild and repeat the dry run after that change. [T22 candidate freeze](https://github.com/turian/torchzimtohrli/issues/25)

## Qualify the exact artifacts

Set `STAGE` to a clean private staging directory and retrieve both archives
beside the manifest there. Set
`EXPECTED_SHA256` from the trusted candidate record. From the pinned product
checkout, in the prepared environment, run the [read-only retrieval check](installed.md#recheck-a-retrieved-pair).

```sh
uv run --locked --offline --no-sync python -I tools/check_dist.py \
  --verify-manifest "$STAGE/manifest.json" --expected-sha256 "$EXPECTED_SHA256"
```

The verifier installs the retrieved wheel outside both checkouts. We compare it
to frozen expectations on CPU and CUDA using at least 192 licensed real pairs
across at least 32 distinct references. At least 64 diagnostic controls have
their own count. We also check intermediate results and alignment paths, the
application adapter and branch-aware waveform gradients. We record the device,
runtime and limits of the measured speed and memory profile. [V20 independent qualification](https://github.com/turian/verifyzimtohrli/issues/9)

For ODAQ we score 210 full-length stereo trials with anchors, exclude hidden
references and retain repeated trials. The verifier reduces channel distances
by RMS and reports absolute Spearman against the pooled original and BSU
ratings. A development build completed all 210 on CPU with 22 distinct
references. SciPy reproduced the verifier’s rank statistic for each profile.
The study publishes no correlation value and leaves direct Torch–Google
parity and unseen confirmation to their own checks. [ODAQ replay](odaq.md) · [Study results and limits](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7726921328)

## Decide

Match the independent verdict to the candidate SHA-256 values, source, suite
and policy. Reinstall the retained wheel from staging and replay a reference
pair. Keep the candidate private if a required verdict is unresolved or missing.
Changed archive bytes require fresh qualification. A changed reference policy
requires the affected checks again. Record the scoped results, permissions
review, rollback plan and the project owner’s explicit publication approval for
these hashes on T23. [T23 release decision](https://github.com/turian/torchzimtohrli/issues/12)

## Publish and verify

Our current `make deploy` exits 2 and the [CI workflow](../.github/workflows/ci.yml)
has read-only permissions. After qualification and explicit approval, publish
the **retained wheel and sdist** through the authorized PyPI path. Download
both files from PyPI, place them beside the frozen manifest and rerun the
retrieval check above. Install the published version in an empty environment
outside either checkout, confirm the imported path and replay the public
[tensor](../examples/tensors.py) and [WAV](../examples/score_wav.py) examples.
Record the registry links, both hashes, example results and versioned
qualification report on the release decision. PyPI permanently reserves uploaded
filenames. If we must withdraw a release, we can yank it and qualify a fix
under a new version. [PyPI filename rules](https://docs.pypi.org/publishing/troubleshooting/) · [Yanking](https://docs.pypi.org/project-management/yanking/) [T23 publication and verification](https://github.com/turian/torchzimtohrli/issues/12)
