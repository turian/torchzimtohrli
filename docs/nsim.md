# Similarity along an alignment

We compare the scaled perceptual frames on the ordered path chosen by
[alignment](https://github.com/turian/torchzimtohrli/issues/5). One lane is
one waveform pair and channel. We gather a frame again each time its index
appears. The padded suffix contributes no observations, weight or gradient.

## Local statistics

We follow Google's [WindowMean](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L387-L481)
and [NSIMImpl](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L223-L392).
For a path with $P$ valid pairs and $D$ frequency bins, we set
$h=\min(8,P)$ and $w=\min(5,D)$. At position $(t,k)$, we sum
the rectangle ending there with at most $h$ rows and $w$ bins. We divide
by $hw$ even at the leading edge. The first bin of the first step on a
three-step path with 128 bins therefore contributes its value divided by 15.

We compute the trailing mean $M$ with sequential float32 prefix sums along
time and then frequency. For aligned input $x$, the variance term is
$M((x-M(x))^2)$. Each cell uses its own mean before we apply the window
again. Covariance uses the product of the two corresponding residuals.
We apply the native structure floor, widen the two nonlinear factors to
float64 before multiplying, average over valid cells and apply Google's
final float32 similarity clamp. Each channel distance is one minus this
similarity. We expose the individual distances, their arithmetic mean or
their root mean square. For distances 0.3 and 0.4 the latter two are 0.35
and approximately 0.35355.

## Checking the operands

In a checkout with the locked dependencies, we run
`uv run --locked pytest tests/test_nsim.py`. We compare tiny examples with
direct rectangle sums. We also check all 25 float32 means in
[Google's three-by-three window example](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/nsim_test.cc#L35-L60)
for exact equality before comparing similarity.
Passing a dictionary as `trace=` to the internal `nsim` function captures
aligned frames, the valid mask, reciprocal area, moments, nonlinear terms
and unclamped lane similarity. We inspect the first differing valid position
before comparing the final score.

We replay [Google's gain test](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/nsim_test.cc#L87-L100)
with ten frames, five bins and a doubled estimate. We supply a diagonal
path to match the [pre-aligned entry point](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L672-L685).
We use its expected distance of 0.000929296 and absolute tolerance of
$10^{-7}$ for this example alone. Omitting pair scaling must fail the same
comparison. This check leaves the choice of alignment untested.

We also test where the eight-step window first drops an observation. We
supply seven values of 16 followed by two values of $16 + 3\cdot 2^{-19}$.
The float32 prefixes round to 128 and 144. Subtracting the first value and
dividing by eight gives 16. A deliberately widened prefix changes this mean
by $2^{-19}$. In a neighboring lane with only eight valid steps, the ninth
position stays masked in both runs.

We use a zero gradient convention at a zero square-root argument, including
zero RMS. This keeps inactive entries finite. It supplies no evidence of
differentiability at a branch boundary. SIMD fused operations, powers and
reduction order can change rounding. We still require native traces and
frozen tolerances for [numerical qualification](https://github.com/turian/torchzimtohrli/issues/21).
