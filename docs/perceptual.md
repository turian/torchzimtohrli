# From frame energy to a scaled pair

We follow the [pinned Google analyzer](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L624-L657).
We can supply frame energies or unscaled spectrograms directly to
[`_perceptual.py`](../src/torchzimtohrli/_perceptual.py) to separate a
mapping error from an upstream error in the filter state.

## Which rows reach the distance calculation?

We keep three quantities separate.

1. We count physical samples at 48 kHz. The 31 zeros supplied for FIR
   lookahead complete those samples. They add no new sample positions.
2. We emit one row for each 564 samples and one for a nonempty remainder.
   We carry overlap energy into the next row. We merge the pending energy
   into the current row only at a partial final block, following
   [`Flush`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L286-L317).
3. We allocate rows using [`SpectrogramSteps`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L518-L523).
   The nominal 85 Hz sets the block length by truncating 48,000 / 85.
   The effective rate is 48,000 / 564 Hz. We round this rate, the sample
   count, their product and the quotient by 48,000 to binary32, then take
   the ceiling.

The last two counts can differ. We predict the following rows by evaluating
the source arithmetic under round-to-nearest. These examples test allocation
without attempting to align long recordings.

| Physical samples | Emitted | Allocated | Last allocated row |
| ---: | ---: | ---: | --- |
| 564 | 1 | 1 | Complete block |
| 565 | 2 | 2 | Partial block |
| 384,000 | 681 | 681 | Partial block |
| 16,777,309 | 29,748 | 29,747 | Complete block, final partial row omitted |
| 25,233,924 | 44,741 | 44,742 | Zero-filled after loudness mapping |

## What does a silent row contain?

We evaluate [`LoudnessDb`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L687-L725)
as the natural logarithm of the energy plus a band-specific floor, multiplied
by a band-specific gain. The floor starts at 766068.03396368888 rounded
to binary32. After band *k*, we add slope ⌊*k* / 4⌋ and round again.
Each bin uses only its own energy at this stage. Adding another spectral
spreading operation would change its neighbors.

For zero energy, the first and 93rd bins are approximately 9.363868 and
23.888506. These values also agree to the shown source precision with
[the upstream silence example](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/pyohrli_test.py#L83-L85).
We derived the test operands with a scalar evaluation of the table and loop,
rounding each arithmetic result to binary32. A literal zero-filled row
therefore means something different from a silent frame.

The largest of these 128 values is at zero-based band 92, the 93rd bin. Each
value is the band's gain times the logarithm of its floor. The floors stay
close to one another, so their logarithms lie between about 13.520 and 13.549.
The gains differ far more, and the pinned table's largest gain, 1.7663,
belongs to band 92.

## What can we reuse across pairs?

We can reuse unscaled bins. For each channel pair we find the two absolute
maxima over all frames and bands. For positive unequal maxima *s* < *l*,
we multiply the smaller side by (*l* / *s*)^0.6310239126768997 and the
larger by (*s* / *l*)^0.5828284197882053. We round the exponents to
binary32, compute the ratios and powers in binary64, then round the factors
to binary32. For maxima 1 and 4 the two new maxima are approximately
2.39836 and 1.78305. We leave equal maxima or a pair containing a zero
maximum unchanged in the forward pass. At equal positive maxima we
differentiate with the midpoint exponent between the downward and upward
powers so the gradient stays inside the Clarke generalized Jacobian. Pairs
containing a zero maximum stay detached.

We inspect `scale_fingerprint(reference, estimate)` on **unscaled** bins.
The two columns give the reference and estimate maxima, first winning
indices in frame-major order, gaps to the runners-up and scale factors.
The branch code is −1 for a smaller reference, +1 for a larger reference
and 0 for inactive scaling. A zero gap warns that the winner is tied.

We test the strict comparison using a reference maximum of 1 and three
estimate maxima, the binary32 values immediately below, at and above 1.
The branch codes must be +1, 0 and −1 even though one of the active
scale factors rounds to 1. We put two equal absolute peaks on either
side of a frame boundary to check which coordinate we report first.

We also supply 14 lanes with a shared reference. Only the last estimate
has a fourfold peak in its second frame. Its reference must change in
the first frame. Reusing the first lane’s reference scale misses that
change, while pooling maxima across lanes changes the other 13 references.
We inject each fault, check the affected coordinates and restore the
original calculation. These are supplied spectra for a stage check.
The full eight-second batch remains a separate waveform test.

## Can the alignment hide a scaling error?

We derive the factors in [the scalar prediction and replay](../tests/test_perceptual.py)
from the types in [`RescaleToMatchEnergy`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L636-L656)
and [`Spectrogram::rescale`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L459-L462).
We use Python `math.pow` with `ctypes.c_float` at the exponent and result.
For maxima 1 and 7 we predict binary32 words `405a80b8` and `3ea4b609`.
Keeping the growth exponent in binary64 raises the first by one step.
Rounding 1/7 to binary32 before the power raises the second by one step.
We independently derive the two words using Python decimal arithmetic.
With 65 significant digits we evaluate
`Decimal.from_float(ratio) ** Decimal.from_float(c_float(power).value)`
for the binary64 ratios `7.0` and `1 / 7` and their respective powers.
We convert each result to a Python float and use `struct.pack(">f", value).hex()`
to display the binary32 word. We pin these predictions in the scalar check.

We pass one frame with bins (1, ½) and (1, 7) to `scale_pair` in both
orders. For the control we round only the ratio to binary32 and widen it
again immediately before `torch.pow`. The first difference is the reciprocal
base, which changes from `0x1.2492492492492p-3` to `0x1.24924a0000000p-3`.
The two bins on the larger side change from `3ea4b609`, `40101f48` to
`3ea4b60a`, `40101f49`. The smaller side stays fixed. We restore the
original operation and require both scaled spectra to agree exactly with
the initial CPU replay. These are supplied inputs and predicted words.

We then supply three frames with one nonzero band, (1, ¼, ¾) and
(4, 4, 1½). At (1, 1) we subtract the common prefix cost from all three
[successors](alignment.md). The two axial increments are the local costs.
For these inputs the diagonal takes the discounted local cost.

| Powers on smaller and larger sides | Diagonal | Reference only | Estimate only | Last pair |
| --- | ---: | ---: | ---: | --- |
| Source order | 0.9782 | 0.0686 | 0.1782 | (2, 1) |
| Swapped | 0.9369 | 0.0657 | 0.1707 | (2, 1) |
| Both ½ | 0.7508 | 0.6394 | 0.4088 | (1, 2) |

Swapping the exponents multiplies both spectra by the same constant in
exact arithmetic. Here we detect changed bins even though the walk agrees.
Equalizing the maxima changes the walk itself. We inject each change into
the scaling code and replay the original powers after each check.
We reproduce the predictions and CPU checks with
`uv run --locked pytest -q tests/test_perceptual.py`. The rounded costs
illustrate the choice and set no numerical thresholds.

[The stage tests](../tests/test_perceptual.py) exercise supplied operands,
lane independence, rejected frame counts and the derivative of a scaled
reference bin with respect to an estimate maximum. We still need
[pristine-controlled native traces](https://github.com/turian/verifyzimtohrli/issues/16)
and [independent numerical budgets](https://github.com/turian/verifyzimtohrli/issues/17)
to establish agreement on the release cases.
