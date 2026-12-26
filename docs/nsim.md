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
We raise the intensity and structure factors to powers with Google's binary32
exponents, which we pass to Torch as tensors. A Python float exponent is
binary64, and Torch versions narrow it at different points: 2.14.1 does so in
its vector kernel and 2.16.0 does not, so their scores could differ by one
float32 step. We apply the native structure floor, widen the two nonlinear factors to
float64 before multiplying, average over valid cells and apply Google's
final float32 similarity clamp. Each channel distance is one minus this
similarity. We expose the individual distances, their arithmetic mean or
their root mean square. For distances 0.3 and 0.4 the latter two are 0.35
and approximately 0.35355.

## What happens to an out-of-range operand?

The internal `nsim` function takes a length per lane and path coordinates. An
eager CPU call raises `ValueError` when a length or an active coordinate is out
of range. Reading these values takes a device-to-host transfer on CUDA and
data-dependent control flow under `torch.func.vmap` or `torch.compile`, so
`nsim` does not read them on a CUDA call, under `torch.compile`, or under `vmap`
over `lengths` (also around `torch.func.grad`). A bad lane then has a NaN
similarity and NaN derivatives of every order with respect to every element of its `reference`
and `estimate`, and the other lanes are unchanged. We make them NaN
because `torch.func.grad` returns no similarity to inspect, and a zero gradient
would pass for a real one. The derivative stays NaN when a caller drops the bad
lane's similarity after the call, so we filter bad lanes out of the operands
instead.

`nsim` recognizes `vmap` from `lengths` alone. On CPU, a `vmap` over `paths`
with a shared `lengths` therefore raises PyTorch's data-dependent control-flow
error, even for valid operands. On CPU, a `vmap` that shares both `paths` and
`lengths` behaves like an eager call and raises `ValueError` for a bad one.

With `validate_operands=True`, an eager call raises `ValueError` on any device,
and a call under `vmap` over `lengths` raises `RuntimeError`. `torch.compile`
with `fullgraph=True` cannot compile such a call. Without `fullgraph`, PyTorch
runs the check eagerly, so valid operands return the score and bad ones raise
`ValueError`. The public scorer builds its own lengths and paths and refuses
`vmap` over waveforms.

## Checking the operands

In a checkout with the locked dependencies, we run
`uv run --locked python -m pytest -s tests/test_nsim.py`. We compare tiny examples with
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

## Where must the stereo channels stay separate?

We reconstruct three [synthetic stereo pairs](https://github.com/turian/verifyzimtohrli/blob/4d513c1698c6a5a62cd514fd297da02dcbd2907c/docs/synthetic.md)
and check their channel-major float32 bytes against the
[pinned hashes](https://github.com/turian/verifyzimtohrli/blob/4d513c1698c6a5a62cd514fd297da02dcbd2907c/fixtures/synthetic/v1.json).
Each channel has 3,948 samples, or seven complete frames. We use C for
the 1,001.04 Hz tone and A and D for the two seeded noise sequences.

| Pair | Reference | Estimate | Distinguishing property |
| --- | --- | --- | --- |
| `exchange-3948` | C, A | A, C | Averaging the two spectra gives the same input on both sides. |
| `asymmetric-3948` | C, A | C, D | Only the right channel changes. |
| `permuted-3948` | A, C | D, C | The two channel distances exchange positions. |

In the [public batch test](../tests/test_stereo_nsim.py) we average left
and right after loudness mapping and before pair scaling, then duplicate
the result. We require the exchanged pair’s distances to decrease and the
asymmetric pair to lose its channel contrast. After restoring the channels,
we separately omit division by two inside the RMS reduction. We check
that the channel distances stay fixed, the fold becomes the Euclidean norm
and restoring the divisor recovers the original RMS. We run
`uv run --locked python -m pytest -q tests/test_stereo_nsim.py`.
These are regression inputs. They add zero listening-study pairs and
establish no numerical budget against Google.

## Does a window error reach the waveform score?

We pass the [96-sample waveform pair](../tools/probe_gradients.py) to
`zimtohrli(preds, target)` at 48 kHz. Each signal produces one frame with
128 bins. The only pair is (0, 0), so the first reference mean must be
the first scaled bin multiplied by the float32 reciprocal of five.
We change only the NSIM frequency window to one bin. We require the path,
mask and gathered operands to stay fixed, the first mean check to fail and
the public distance to change. We check `1 - similarity` in both runs and
repeat the ordinary public call after restoring the window.

On CUDA we also replay the gathered frames and path on CPU. We report the
first differing operands and maximum absolute difference at each stage.
To isolate reduction order, we copy the same two float32 nonlinear factors
from CUDA, widen before multiplying on each device and compare both sums
with `math.fsum` before the quotient rounds to float32. These are diagnostic
measurements for [the device comparison](https://github.com/turian/torchzimtohrli/issues/40).
They set no cross-device tolerance. The CUDA check skips without a CUDA
build and device. We use `--offline --no-sync` with the command above in an
already provisioned CUDA environment to preserve its Torch build.

## Which channel used the repeated frame?

We supply the [alignment-tie one-bin sequences](https://github.com/turian/verifyzimtohrli/blob/217f45e2ec3a92c26873258f1630d1dab09da94d/docs/alignment.md#which-axis-advances-on-a-tie)
(0, 1, 0) and (0, 0, 1) in opposite orders on two stereo channels.
From (1, 1) both axial successors have the same cost, half the diagonal
cost. Advancing the reference gives (2, 1). The gathered estimates are
then (0, 0, 0) and (0, 1, 1). Our direct rectangle sums predict distances
of approximately 0.008717 and 0.008860, respectively.

In the [replay](../tests/test_nsim.py) we reverse the argument order for
alignment alone and transpose the resulting path back. The first wrong
pair is (1, 2) at index 2. Each channel now uses the other channel's
distance. Both the mean and RMS survive this error. We check the original
path, moments and channel scores again after restoring the walk. We supply
frames at the analyzer boundary, so this test makes no claim that a
waveform produces those frames.

## Where does prefix precision matter?

We test where the eight-step window first drops an observation. We supply
seven values of 16 followed by two values of $16 + 3\cdot 2^{-19}$.
The spacing above 128 and 144 is $2^{-16}$ in binary32. Each increment
is only three eighths of this spacing. The [sequential additions](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L401-L436)
therefore round to 128 and 144. Subtracting the first value and dividing
by eight gives 16. Widening both additions preserves six eighths of a
spacing, which rounds up and increases the mean by $2^{-19}$. In a
neighboring lane with only eight valid steps, the ninth position stays
masked in both runs.

Exact similarity never exceeds 1, so the final clamp only removes rounding. We
return the clamped value and differentiate the unclamped one. Otherwise PyTorch
2.14 and later give a similarity that rounds to 1 an all-zero gradient.

We use a zero gradient convention for nonpositive square-root arguments,
including zero RMS. This keeps inactive entries and negative direct-call
arguments finite without claiming differentiability at a branch boundary.

Forward trailing sums keep Google's sequential float32 prefix-sum order.
Reverse-mode and forward-mode differentiation instead evaluate a direct local
window sum, so distant frames cannot cancel or poison earlier gradients.
The forward order inherits an upstream cancellation. Both Google's C++
`WindowMean` (`cpp/zimt/zimtohrli.h:395-481`) and `_TrailingSum` subtract
expired binary32 prefix sums, so a large leading spike can absorb smaller
post-spike terms in float32 even after the spike leaves the active window
([torchzimtohrli#289](https://github.com/turian/torchzimtohrli/issues/289),
[reference bug ledger](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md#shared-float32-prefix-sum-cancellation-in-windowmean)).

On a `16 x 1` stage witness with `step 0 = 1e4` followed by an alternating
`{0, 1}` tail and an eight-step window, both pinned Google C++ `WindowMean`
and `_TrailingSum` (CPU and CUDA) collapse the final `var_a` to `0.0`. The
exact `fractions.Fraction` active-window value is `0.25`. The two
implementations match each other to `0 ULP`. On the reported 17-second
(`816,000`-sample) unit-range witness (`A2_4` in `torchzimtohrli#289`), direct
active-window summation differed from pinned Google C++ by `4.77e-7` (`8` ULPs
of similarity), while `_TrailingSum` matched pinned Google C++ to `0 ULP`. This
is one measured witness. It is neither a general upper bound nor a measured
figure for widened accumulation. Replacing `_TrailingSum` with a direct
active-window sum would therefore break upstream reference parity. We preserve
sequential float32 prefix-sum subtraction in forward evaluation and keep
direct local window sums in `backward` and `jvp` so gradients remain
strictly local.

On the fused CUDA path, one [kernel](../src/torchzimtohrli/_nsim.py) per window
sum performs the same binary32 additions and subtractions in the same order as
the loop, in place of one launch for every step or band. CPU, `backend="torch"`
and mapped tensors keep the loop. Its [tests](../tests/test_cuda_trailing_sum.py)
compare the two bit for bit and plant a wider running sum and a skipped
subtraction.

SIMD fused operations, powers and reduction order can change rounding. We
still require native traces and frozen tolerances for
[numerical qualification](https://github.com/turian/torchzimtohrli/issues/21).
