# Which code did the installed checks exercise?

The installed checks exercise the exact archive bytes we hashed, imported from
a fresh environment outside the checkout. We run the
[distribution audit](../tools/check_dist.py) in the
[offline packaging job](packaging.md) for the wheel and the source archive.
We compute each archive’s SHA-256 and its module hashes from the same bytes.
We check the archive digest again before installation and write those
verified bytes to a new file in the private installation directory. We give
uv that copy so replacing the original archive after the check cannot
change the installation input. The source archive has an extra `src/`
prefix, so we compare module names relative to the package directory in
both formats.

We locate the package in each fresh environment before importing it. We
require the expected installation path and compare each top-level Python
module’s SHA-256 with its archive entry. We run two negative controls.
In the first we put the checkout ahead of the installation. In the second
we substitute the expected hash of an empty file for the hash of `metric.py`.
A failure must identify the checkout or the affected module, respectively.
We repeat the original probe after adding the locked test dependencies.

On CPython 3.13 we also run the [`signs-96` probe](backward.md) offline
on CPU against the installed wheel. We check the script against the
recorded Git commit before staging it. We require both `PASS` and
`AGREEMENT` and log the finest projected gradient, finite difference and
budget with the wheel SHA-256 in `INSTALLED_GRADIENT`. This checks one
96-sample direction. Both 1,137-sample cases remain unresolved.

For the [hosted rehearsal](release.md) we read the requested commit’s
`tools/check_dist.py` from local Git. A missing Git object blocks replay.
For commits that log `INSTALLED_GRADIENT` we require exactly one receipt
in the CPython 3.13 installation step. We check its identity, wheel digest,
verdicts, finest step and decrease. For earlier commits and the other
interpreters we report `installed_gradient` as `null`.

The primary package job also installs the same wheel beside Torch 2.15.0+cpu and logs
`INSTALLED_WHEEL`. The [hosted rehearsal](release.md) binds that receipt to the
primary manifest.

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

This mode uses only the standard library and, unlike the audit that writes
the manifest, reads no Git objects. It can run on retrieved files without a
checkout. It checks the archives against the reviewed manifest, not against
source. We check the exact manifest
bytes before opening either archive. For the manifest and both archives,
we require POSIX `O_NOFOLLOW` and `O_NONBLOCK`. We inspect the open
descriptor and read only regular files through that descriptor. This
rejects a symbolic link at the final filename and avoids waiting for a
writer on a named pipe. We allow links in parent directories, so we choose
a trusted staging directory. We preserve the operating system's errors for
missing paths and denied access. We apply the same checks when auditing
archives, staging each installation and copying the manifest and archives
for the retrieval test.

In CI we copy the pair to a fresh directory and replace each archive in turn
with the other archive’s bytes. We require a digest failure naming that file
and verify the restored copy.
This checks local retrieval. [Candidate retention and approval](https://github.com/turian/torchzimtohrli/issues/25)
remain separate.
