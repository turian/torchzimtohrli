# Where do the two CPU replays first differ?

The [independent recount](https://github.com/turian/verifyzimtohrli/issues/17#issuecomment-7729565718)
observed 15 or 27 unequal channel words among 154 comparisons with the
same candidate revision. We replay the two controls that appeared first
in those disagreement lists. We check both input hashes against the
[synthetic-v1 inventory](https://github.com/turian/verifyzimtohrli/blob/48eb2a1404e3ed3bf165b50dcc2f2b8c257cacb7/fixtures/synthetic/v1.json)
used by the [full replay](replay-controls.md).
Each mono pair has 31 samples at 48 kHz, with zeros everywhere except
one reference sample of +0.75 at index 0 for `first-31` or one estimate
sample of −0.75 at index 30 for `final-31`.

We also [check the two-control selector](../tests/test_cpu_witness.py)
with a four-row inventory. We interleave the one- and 31-sample pairs,
damage both unselected files and add an unrelated file. The diagnostic
must return the same two pairs in order. We require the full replay to
reject the extra file and then the damaged data. After restoration we
require all four pairs in inventory order.

On a staged worker we run the [witness](../tests/test_cpu_witness.py)
in a fresh process with the CPU job's thread settings.

```sh
TORCHZIMTOHRLI_CPU_WITNESS=1 uv run --locked --offline --no-sync python -m pytest -q -s \
  tests/test_cpu_witness.py::test_cpu_witness \
  tests/test_coefficient_sensitivity.py::test_one_ulp_cosine_sensitivity
```

We label these intermediate operands `observation_origin: diagnostic_replay`.
We reconstruct them on the same inputs. They cannot establish which
backend ran during a separate public call. We record that dispatch in
[the stream benchmark](streaming.md).

We compare the `CPU_WITNESS` JSON records by revision, scorer digest,
CPU dispatch and thread settings. For each case we follow the fields
from drive through energy, perceptual mapping, scaling, alignment and
similarity. We hash row-major little-endian binary32 values with SHA-256.
For paired arrays we concatenate reference then estimate, for scale we
use maxima then factors, and for moments we use both variances then
covariance.

## Which coefficients differ?

The answer depended on the scorer revision. Across
[eight CPU jobs](https://github.com/turian/torchzimtohrli/issues/21#issuecomment-7730291153)
we saw identical drive hashes but two groups of coefficient and energy
hashes, and both groups included AVX512 jobs. Those jobs ran a scorer
that evaluated the filter-boundary square roots, the rotations and the
window exponential with PyTorch's binary32 kernels. We now evaluate all
three in binary64 and round once to binary32, so those two groups do not
describe the current coefficients.

We re-measured on one AMD Ryzen 9 7950X3D host with PyTorch 2.14.1+cpu,
setting `ATEN_CPU_CAPABILITY` to `default`, `avx2` and `avx512` in turn.
All three gave these digests.

| Field | SHA-256 |
| --- | --- |
| `coefficients` | `38ad9b6f1d7415b20ae0a24706f4678049789a2a8b47e3e14db21b71d5b280f0` |
| `decay` | `a24f184385387463a425ef27cbdd3869f85534ec45039a17496f4ee8ef44060b` |
| `gain` | `54583500eb2971926b3f81b32b9dc227aab7d3f14b1efa8ba44ead47e7420579` |
| `cosine` | `9b6408637c0be0c65af7ac44c3d65355c5d73f32c8d5b3bf0f373a050c14e35f` |
| `negative_sine` | `362c4984a4e097bf56038f8a435394d97f2be7d98c594919fa66b5551cd1a3c9` |
| `weight` | `fa41277f6ff4940e18a30a8894c370b0d9dbcc81bc112d3dc4806ac65349c944` |
| `complement` | `a3c3581391cd494a94a4fdf2d896c05a4719faa10c1b0c4093bf43b75bffbeea` |

The `weight` and `complement` digests are those of Google's pinned build,
which the [filterbank test](../tests/test_filterbank.py) requires. One
host cannot show that hosted runners agree. The capability setting
selects PyTorch's kernels and leaves the processor and C library fixed,
and we have not compared runners since the change. Each CPU job prints its
record, so we can compare them.

We retain the combined
`coefficients` digest in [field order](../src/torchzimtohrli/_filterbank.py)
and compare the six full digests in `coefficient_components` separately.
We regenerate them after scoring and require exact agreement within a run.

For each component, `words` maps fixed zero-based indices to hexadecimal
binary32 values. We include band 21 and window offset 119 from a
[two-frame device comparison](https://github.com/turian/torchzimtohrli/issues/22#issuecomment-7727599518).
We compare `coefficient_inputs` at the same indices using the
[reconstructed](../tests/test_coefficient_replay.py) bandwidths, angles
and window exponents. A difference outside the sampled indices can change
a digest without changing any listed word. The first unequal sampled
word need not be the first unequal element.

The two short controls use only offsets 0 through 30 of the window.
We check `used_sha256` for this prefix of both weight and complement
before attributing energy changes to the window. In separate controls
we advance a weight by one binary32 step. At offset 14 we require the
prefix and full digests to change while the sampled words stay fixed.
At offset 119 we require the full digest and that single sampled word
to change while the prefix stays fixed. We restore each original weight
and require every component record to match again.

## How far does a one-step cosine change propagate?

For each pair the [sensitivity test](../tests/test_coefficient_sensitivity.py)
advances the runner's own band-21 cosine by one binary32 step toward
positive infinity. We require exactly two coefficient lookups during
the substitution, one by the public scorer and one by the diagnostic
replay. We check each active lane against the partial frame obtained by
processing one sample at a time. The drive and the single-position path
must stay fixed. After restoring the generator we require the original
coefficients, phase history, frame energy and score trace. The test prints its
record only after these restoration checks pass.

We match the two `COEFFICIENT_SENSITIVITY` JSON records to `CPU_WITNESS`
by revision, settings and unmodified coefficient digest. We read
`first_phase` in sample, real-or-imaginary component, band order and
`first_energy` in lane, frame, band order. A null energy difference
means the changed phase was masked before the frame output.
`changed_stages` lists the differing fields of the waveform trace on
that runner. We compare the original and perturbed `distance_words`
even when several intermediate stages change.

## Can a score hide a difference?

We require the diagnostic distance to match the public
`zimtohrli(estimate, reference)` word exactly. Changing the silent lane's
first energy bin to 2⁻¹⁰ must change only the energy hash because addition
to the noise floor rounds away that increment. We then restore the
original scorer and require the entire record to repeat.

The first unequal hash identifies a stage to inspect. It cannot identify
the responsible instruction. We report the observed Google and candidate
distance words without setting a tolerance. These controls contribute
zero benchmark pairs to [CPU qualification](https://github.com/turian/torchzimtohrli/issues/21).
