# One resolved ten-frame derivative and two padding boundaries

**MEASURED.** We found one synthetic 48 kHz mono pair on which the public
gradient resolves through repeated alignment coordinates, pair scaling and
eviction of earlier rows from NSIM's eight-step window. We also found that
appending a single zero to both waveforms changed the score by more than
0.01 at each of two frame boundaries. These are development controls.
The [unresolved shorter probes and training limitations](backward.md) remain.

## A fixed route with repeated indices

We [screened 30 gain and shift combinations](https://modal.com/apps/turian/main/ap-CYMWZ2YJFsK5IdYkeIQyI3)
using fused forward calls. We selected a case with stable paths, repeated
indices and a resolvable slope. It is a discovery example. We generated
5,640 SplitMix64 signs from seed zero. For zero-based frame $k$, we scaled
its 564 signs by $(1 + ((7k + 3) \bmod 8))/16$. We delayed the result by
564 samples with circular wrap and divided by 16 to get the prediction.
Our direction is that prediction divided by its absolute peak, 1/32.

At the center and both signs of all four steps, Google and both Torch
runs took the same route in (target, prediction) order.

```text
(0,0) (1,1) (1,2) (2,2) (2,3) (3,3) (3,4) (4,5) (5,6) (6,7) (7,8) (8,9)
```

In the [public probe](https://modal.com/apps/turian/main/ap-wTTJwgDY3TfqzUNExnEck4)
we ran `zimtohrli(preds, target)` with gradients enabled and used explicit
`backend="torch"` for the finite differences and update. This keeps CUDA
on the same eager frontend even under `no_grad`. We captured the live
scaled inputs and route consumed by NSIM and checked diagnostic replays
against them. On CPU and CUDA the unscaled peak indices stayed 732 and
860, respectively for target and prediction. The target peak was larger.
Across the nine calls the minimum peak gap exceeded 0.908, the minimum
walk margin exceeded 0.165 and the structure floor margin exceeded 0.310.
No variance vanished or similarity clamp activated. We computed margins
in the replay.

### Independent differences

Both tables give exact distances in units of $2^{-24}$. In this table each
pair is the negative perturbation followed by the positive one. Google
returned 12,274 units at the center and both Torch devices returned 12,275.

| Step | Google SSE2 | CPU and L4 | Torch slope | Allowed projection error |
| --- | ---: | ---: | ---: | ---: |
| 2⁻⁸ | 12560 / 12023 | 12560 / 12023 | −0.004096985 | 0.000081520 |
| 2⁻⁹ | 12413 / 12144 | 12413 / 12145 | −0.004089355 | 0.000142517 |
| 2⁻¹⁰ | 12342 / 12208 | 12342 / 12208 | −0.004089355 | 0.000264587 |
| 2⁻¹¹ | 12308 / 12241 | 12308 / 12241 | −0.004089355 | 0.000508728 |

The [existing directional checks](backward.md#reproduce-a-development-probe)
require agreement at the two finest steps. Both independent SSE2 slopes
were −0.00408935546875. The CPU and CUDA projected derivatives were
−0.0040894430 and −0.0040894392. The extrapolated one-sided gap on each
device was −0.000244141 against a budget of 0.002564087. Both sweeps
passed. All 5,640 gradients were finite and nonzero. Each replay reproduced
its gradient exactly. The largest cross-device difference was
$1.29\times10^{-9}$ rounded up at sample 25. Both bounded updates reduced
the score by 0.000194967 on the same branch.

In the [controls](https://modal.com/apps/turian/main/ap-SO7b3nSRhtKGXHxi7dTeyZ)
we scored the pair alongside the reversed pair in both batch orders.
Both devices reproduced the isolated score, path and gradient exactly,
with zero gradient in the unseeded example. We observed the first
eviction at aligned position 8, band 0. The target mean was 2.3949363,
matching the nine-row prefix minus row zero, divided by 40. Retaining
row zero gave 2.6044691. **Detaching just the scaling factors** preserved
the score and all decisions but changed the projected derivative to
−0.001555272 on CPU and −0.001555268 on CUDA. Both failed the two native
chords.

## Appending a shared zero

For $B$ equal to 564 or 1,128, both waveforms start with an impulse of
0.25 and the target has one more impulse of 0.875 at index $B-48$.
We used zero elsewhere and changed only the length. All routes were diagonal.

| Length | Frames | Google SSE2 | CPU | L4 |
| ---: | ---: | ---: | ---: | ---: |
| 563 | 1 | 154633 | 154634 | 154634 |
| 564 | 1 | 16133 | 16132 | 16133 |
| 565 | 2 | 285560 | 285561 | 285561 |
| 1127 | 2 | 344291 | 344291 | 344291 |
| 1128 | 2 | 40504 | 40504 | 40504 |
| 1129 | 3 | 251016 | 251016 | 251016 |

The native increases at $B+1$ were 0.0160591 and 0.0125475.
The [companion carry measurements](https://github.com/turian/verifyzimtohrli/pull/438)
show how a shared zero can move pending energy into a new frame.
We therefore keep exact lengths when batching. The [tests](../tests/test_multiframe.py)
also compare each score alone and beside a self-pair in both orders.
Their one-step score tolerance is specific to these fixtures.

## Measurement identity

We ran the [probe and tests](https://github.com/turian/torchzimtohrli/tree/c9619457a40857e6815922be9570d261376254ae)
outside the checkout with the [installed 0.9.4 wheel](https://github.com/turian/torchzimtohrli/releases/tag/v0.9.4),
Python 3.13.18, PyTorch 2.16.0+cu132, x86-64 AVX512 with one intra-op thread
and NVIDIA L4 with CUDA 13.2 and driver 620.70.10. We [ran the six focused
tests](https://modal.com/apps/turian/main/ap-lgCwVspFz1el2hUc55ZybT).
We [replayed the exact binary32 inputs](https://modal.com/apps/turian/main/ap-f3Y6PCUolRfy5L1hSvyQ2P)
using [Google](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94)
and [Highway](https://github.com/google/highway/tree/7fff3c667fb62475cdfb2b6c441452c8223c1a67)
with GCC 14.2.0 and `-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC`.
We checked the route, score and prediction spectrogram against an uninstrumented
build. Google supplies forward scores for the differences. We measured
backward only in Torch. We have yet to qualify a 1.0 artifact.

SHA-256 digests use little-endian binary32 sample order for tensors.

```text
3b2d98b407a057cbdade2dfde1fb3719484bd83d6afc34a3d22853cfa9d70cd1  wheel
8237ee3b571cbf7c0d54b5508f495f1679407ca49d57e873c0ea5cb78bb447b0  target
f8cf72bdbaf42086f62ec43ac9369549c82ca4ae77142d491e48eb525d5572e7  prediction
2800981b0eed92d7c30f0f5ca37a9e30719c18879d05cc7af509153f0ca8b751  direction
fa40276f0ae223ab1270f781583fc89c346a33455543b55c0b48e306ddf0394c  CPU gradient
cd38b86d4f2eb57e92329c900323b91f9f0b2bcb5beb72b6ffe150795a055c1e  L4 gradient
```
