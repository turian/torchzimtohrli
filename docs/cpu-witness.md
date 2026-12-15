# Where do the two CPU replays first differ?

The [independent recount](https://github.com/turian/verifyzimtohrli/issues/17#issuecomment-7729565718)
observed 15 or 27 unequal channel words among 154 comparisons with the
same candidate revision. We replay the two controls that appeared first
in those disagreement lists. We check both input hashes against the
[synthetic-v1 inventory](https://github.com/turian/verifyzimtohrli/blob/4d513c1698c6a5a62cd514fd297da02dcbd2907c/fixtures/synthetic/v1.json).
Each mono pair has 31 samples at 48 kHz, with zeros everywhere except
one reference sample of +0.75 at index 0 for `first-31` or one estimate
sample of −0.75 at index 30 for `final-31`.

On a staged worker we run the [witness](../tests/test_cpu_witness.py)
in a fresh process with the CPU job's thread settings.

```sh
TORCHZIMTOHRLI_CPU_WITNESS=1 uv run --locked --offline --no-sync python -m pytest -q -s tests/test_cpu_witness.py::test_cpu_witness
```

We compare the `CPU_WITNESS` JSON records by revision, scorer digest,
CPU dispatch and thread settings. For each case we follow the fields
from drive through energy, perceptual mapping, scaling, alignment and
similarity. We hash row-major little-endian binary32 values with SHA-256.
For paired arrays we concatenate reference then estimate, for scale we
use maxima then factors, and for moments we use both variances then
covariance. We record the generated filter coefficients once per worker
in [field order](../src/torchzimtohrli/_filterbank.py).

We require the diagnostic distance to match the public
`zimtohrli(estimate, reference)` word exactly. Changing the silent lane's
first energy bin to 2⁻¹⁰ must change only the energy hash because addition
to the noise floor rounds away that increment. We then restore the
original scorer and require the entire record to repeat.

The first unequal hash identifies a stage to inspect. It cannot identify
the responsible instruction. We report the observed Google and candidate
distance words without setting a tolerance. These controls contribute
zero benchmark pairs to [CPU qualification](https://github.com/turian/torchzimtohrli/issues/21).
