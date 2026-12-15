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

These checks cover package contents, import resolution and input validation.
Recovery after scoring or distributed synchronization fails remains a
[separate question](https://github.com/turian/torchzimtohrli/issues/43).
We still require [independent numerical qualification](https://github.com/turian/verifyzimtohrli/issues/9)
of the retained candidate.
