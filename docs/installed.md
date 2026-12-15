# Which code did the installed checks exercise?

We run the [distribution audit](../tools/check_dist.py) in the
[offline packaging job](packaging.md) for the wheel and the source archive.
We compute each archive’s SHA-256 and its module hashes from the same bytes.
We check the archive digest again before staging its installation. The source
archive has an extra `src/` prefix, so we compare module names relative to
the package directory in both formats.

We locate the package in each fresh environment before importing it. We
require the expected installation path and compare each top-level Python
module’s SHA-256 with its archive entry. We run two negative controls.
In the first we put the checkout ahead of the installation. In the second
we substitute the expected hash of an empty file for the hash of `metric.py`.
A failure must identify the checkout or the affected module, respectively.
We repeat the original probe after adding the locked test dependencies.

We record `module_sha256` and the number of executed tests per suite in
`installed_tests` for each archive in `dist/manifest.json`. The
[metric tests](../tests/test_metric.py) check that a validation error with
a specialized constructor retains its identity, arguments and operand
context. We also pass valid CPU waveforms to a metric on the meta device
and check that rejection preserves the update count. This exercises
placement validation without a GPU.

We also check [local recovery](api.md#recovering-the-running-mean) after a scoring
error or a failing synchronization callback in each installation. A callback
with one participant cannot establish recovery across ranks.
We still require [independent numerical qualification](https://github.com/turian/verifyzimtohrli/issues/9)
of the retained candidate.

## Recheck a retrieved pair

The default audit checks the wheel’s pure-Python tag and every file name,
length and SHA-256 in its `RECORD`. We compare module and license hashes,
package identity and dependency metadata across both formats. We write
`dist/manifest.json` and a detached `dist/manifest.json.sha256` after
testing the installations. The manifest identifies the source commit,
lock, interpreter, platform and package versions for that run.

We keep the manifest digest with the trusted review record. A checksum
copied alongside the files alone cannot establish who approved them.
Given that independent digest in `EXPECTED_SHA256`, we place the two archives
beside the retrieved manifest and run the read-only check.

```sh
uv run --locked --offline --no-sync python -I tools/check_dist.py \
  --verify-manifest dist/manifest.json --expected-sha256 "$EXPECTED_SHA256"
```

This mode uses only the standard library. It checks the exact manifest
bytes before resolving either archive. We require POSIX no-follow support
and hash the same regular file we opened and inspected. We reject symbolic
links and named pipes. In CI we copy the pair to a fresh
directory, replace each archive in turn with the other archive’s bytes,
require a digest failure naming that file, and verify the restored copy.
This checks local retrieval. [Candidate retention and approval](https://github.com/turian/torchzimtohrli/issues/25)
remain separate.
