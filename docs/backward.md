# What does the gradient measure?

The gradient measures how the raw channel perceptual dissimilarity
(`1 - NSIM`, named `Distance` in Google’s API) changes with the estimate
samples while every discrete decision stays fixed. Autograd
produces branch-conditioned local derivatives—holding the selected DTW
alignment path, the winning peak `argmax` coordinates, and the NSIM clamp
branches fixed—and follows the selected ordered frame pairs, including repeats.
We retain the continuous path through the filter state, both channel maxima and
the two scaling factors. A changed alignment path, maximum winner, or clamp
branch can change the derivative. We make no inference about listener
preferences or training performance. A [separate test on real audio](../experiments/real-audio/README.md)
found that adding this gradient to a spectral loss made SNR and band error worse on
average over mostly synthetic damage. In [a larger study](../experiments/real-audio/fsd50k.md), it lowered
SNR by 0.11 dB on all damage, made no clear difference to SNR on real codecs, and made band error worse.

## Reproduce a development probe

On an approved build worker with the locked CPU environment we run

```sh
uv run --locked python -m pytest -q tests/test_backward.py
uv run --locked python tools/probe_gradients.py --device cpu
uv run --locked python tools/probe_gradients.py --device cpu --case signs-1137
uv run --locked python tools/probe_gradients.py --device cpu --case signs-96
uv run --locked python tools/probe_gradients.py --device cpu --case shifted-5640
uv run --locked python -m pytest -q tests/test_multiframe.py
```

We run the commands separately and keep every result. We use fixed signed
waveforms at 48 kHz. The [probe](../tools/probe_gradients.py) prints JSON
with SHA-256 digests of the reference, estimate, direction and gradient
in little-endian binary32 order.

| Case | Input and direction |
| --- | --- |
| `gain-1137` (default) | We divide the original 1,137-sample estimate by its peak to obtain the direction. The [reported CPU and CUDA sweeps](https://github.com/turian/torchzimtohrli/issues/8) remain unresolved. |
| `signs-1137` | We keep those waveforms and change only the direction to SplitMix64 signs. |
| `signs-96` | We use the unscaled 96-sample pair from the batch isolation test and the first 96 signs. We require a resolvable nonzero response in this separate development control. |
| `shifted-5640` | We shift ten frames of amplitude-modulated signs by one frame and divide by 16. The [resolved gain sweep and frame boundary controls](multiframe.md) cover repeated coordinates, pair scaling and NSIM window eviction. |

We start SplitMix64 at seed zero and take the high bit of each successive
word in sample order. A set bit gives +1 and a clear bit gives −1. We fix
this direction before evaluating the gradient. These synthetic development
cases supply no held-out evidence. A resolved short control cannot clear
an unresolved longer case.

CI runs `signs-96`, `signs-1137` and `gain-1137`, and its
[gate](../tools/probe_gate.jq) requires `signs-96` to pass. We let a long
case report `BLOCKED` only when its sweep is `UNRESOLVED` and the gradient
still agrees with the slopes. A `projection` disagreement or a gradient that
changes on replay fails the job, as do the other `BLOCKED` reasons.
The `gain-1137` slope is below its error budget, so that case alone accepts a
halved gradient. `signs-1137` rejects it on the same waveforms.

In the [reported CPU and L4 runs](https://github.com/turian/torchzimtohrli/issues/8#issuecomment-7730292674)
the short sign sweep agreed on both devices. Both long sweeps remained
unresolved. For example, on the L4 the fine gain slope was about 0.000427,
below its resolution floor of 0.001962. The long sign sweep had a larger
slope, but its one-sided residual was −0.003235 against a budget of
0.002838. Both updates lowered the distance.

Float32 scores are too coarse to settle these two cases. In
[binary64, on the same fixed path](../tests/test_long_backward.py), the
differences agree with the float32 gradient within 1e-5 relative error for the
signs and 2.2e-5 for the gain, on CPU and an L4, for steps of 1e-5 to 1e-7.
A reversed gradient misses by a factor of two. The float32 probe still reports
both cases as unresolved, and we keep its thresholds.

For all four cases we use the same provisional
thresholds of [directional-f32-v4](https://github.com/turian/verifyzimtohrli/blob/4994d313ff6d429084f18da81a1faacc13fe9c1f/docs/gradient.md).
For each step from 2⁻⁸ through 2⁻¹¹ we compare the distance slope with the
gradient projected onto the actual rounded sample difference. We require the
two smallest steps to agree within their combined budgets and each slope to
exceed four times its own budget b(h) = 2ε/h + 0.005 |slope|, where ε = 2⁻²³.
We require the projected and measured slopes to agree within b(h) at both steps.

A centered difference never uses the original score D(0). We also compute
the gap between the forward and backward slopes along the selected direction,
q(h) = (D(h) − 2D(0) + D(−h)) / h. For the finest step h we require
|2q(h) − q(2h)| ≤ 2(2b(h) + b(2h)). This cancels the contribution from
quadratic curvature. We report the four gaps in step order, the extrapolated
gap and its budget under `one_sided`. Excess disagreement is `UNRESOLVED`.

When a sample plus or minus h times the direction rounds in float32, the gap
also picks up a linear term, which can cancel a real kink. At the two smallest
steps we therefore require every perturbed sample to be exact. Otherwise a
sweep whose branches hold is `INEXACT_DISPLACEMENT`, which is no evidence for
or against the gradient.

For each completed sweep we list the failed checks in `directional_reasons`.
An empty list means the sweep agreed. We keep the overall verdict separate.

| Gate | What we report |
| --- | --- |
| `nonfinite` | The step and affected fields. We stop before comparing branches. |
| `branch` | The step and side, including the original at zero. For each affected perturbation we record whether the decision changed, whether the margins stayed strict and the distance change from the original. We withhold numerical slope comparisons. |
| `convergence` | The fine slope minus the next coarser slope, both step sizes and the sum of their budgets. |
| `one_sided` | The signed extrapolated gap at the finest step and its budget. |
| `resolution_floor` | Each affected step, its slope and the floor that the absolute slope must exceed. |
| `projection` | The projection minus the measured slope at each affected step and its budget. |
| `inexact_step` | Each of the two smallest steps at which a perturbed sample was rounded. |

If convergence, the one-sided check or resolution fails, we keep
`UNRESOLVED` even when the projection also exceeds its budget. We report
`MISMATCH` only when the finite differences resolve the derivative and both
small steps are exact.

For example, both ½ + t + 64t² and ½ + t + 64t² + |t|/8 give a centered
slope of one at every step. The latter has one-sided slopes of ⅞ and 9⁄8
at zero. We require the smooth control to pass and the kink to remain
unresolved. Changing only D(0) by 2⁻¹⁰ must also prevent agreement.

We retain the decisions for both perturbations, including the terminal pair,
maximum indices, scaling direction, variance zeros, structure floor and
similarity clamp. We check the unpadded dimensions and path from the origin
to the first edge before comparing decisions. A wrong maximum index can be
in range and repeat on every perturbation. We independently sort the
absolute unscaled bins, preserving frame order and then band order on ties,
to check each winning index, value and gap to the runner-up.
We report individual gaps in their original units. A tie
or changed decision makes the directional comparison unstable.

We also report gradient norms, zero and nonfinite fractions, and changes under
a small perturbation or reduced gain. We rerun the original forward and
backward on the same device, record the gradient residual under `repeat`,
and withhold a pass if the gradient or execution settings change. We compare
that unchanged replay with one projected step of size 1/512 along the negative
gradient normalized by its largest absolute sample. The decrease must exceed 8ε with the same
decisions. We interpret this only as a numerical change in this distance.

The `directional_verdict` covers the sweep alone. The `verdict` covers the
full probe. The command exits 0 when the development checks also have a
stable decrease and comparable gradients, 1 on failure, or 2 for unavailable
or unresolved evidence. When the slope agrees but the bounded update fails,
we retain that failure even if replay settings also changed.

## Which failures can we detect?

We run [short public waveform tests](../tests/test_backward.py) on
CPU and, when available, CUDA. We use the same steps and derivative budgets
on both devices.

- We run the complete `signs-96` probe, including conditioning, replay
  and descent. To test the report checker we reverse the sign of each
  recorded projection and keep the computed gradient and all forward
  observations intact. We require `MISMATCH` for this control.
- On both one frame and three frames we separately alter the reported
  winning index, maximum value and margin. On three frames we keep
  the winning band but assign it to the first frame.
- We divide the 96-sample estimate by eight and check its gain direction.
  Detaching the two pair scaling factors keeps the score and path unchanged
  and leaves a nonzero gradient. We require the slope check to reject that
  gradient, then restore the factors and reproduce the original gradient.
- We set the midpoint of that quiet estimate to zero and perturb only
  sample 48 with a unit impulse. We check both signs at all four steps.
  Disconnecting just that sample in `zimtohrli(preds, target)` leaves
  the score, decisions and every term of a gain projection unchanged.
  The impulse isolates the missing derivative. We require agreement for
  the connected waveform and `MISMATCH` after disconnection.
- We permute a stereo batch with a silent neighbor and differentiate one
  output channel. For `zimtohrli(preds, target)` we pass every other sample
  of a larger tensor. We require agreement with the isolated waveform and
  exactly zero derivatives for unused samples, other channels and other
  batch entries.
- We require a finite zero gradient on silence. The equal maxima put this
  case on a scaling boundary, so we record the sweep as `BRANCH_UNSTABLE`.

On CPU we also isolate the drive at sample 511 and detach the carried
state at 564. The second frame keeps its value but loses its derivative
with respect to the impulse.

We also send a 565-sample waveform through the FIRs, resonator and filterbank.
We set sample 511 to ½ and all others to zero. We read band 63 of the
second energy frame before scaling or alignment. The lone sample after
the cut at 564 enters the first accumulator too late to affect this frame.
The carried state therefore determines its energy. Since both filters and
the recurrences are linear in the input, the energy is quadratic in the
impulse amplitude and its derivative at ½ equals four times the energy.
Detaching the carry preserves the energy and removes the derivative.
Resetting the carry removes both. We restore the normal update and require
both original values again.

## CUDA requires a separate run

Our Linux development lock selects CPU Torch. On a separately authorized
GPU worker with the project and matching CUDA Torch already installed in
the project environment, we preserve that environment with `--no-sync`.

```sh
uv run --locked --no-sync python tools/probe_gradients.py --device cuda
uv run --locked --no-sync python tools/probe_gradients.py --device cuda --case signs-1137
uv run --locked --no-sync python tools/probe_gradients.py --device cuda --case signs-96
uv run --locked --no-sync python tools/probe_gradients.py --device cuda --case shifted-5640
uv run --locked --no-sync python -m pytest -q tests/test_multiframe.py -k cuda
uv run --locked --no-sync python -m pytest -q -rs tests/test_backward.py -k cuda
uv run --locked --no-sync python -m pytest -q -rs tests/test_cuda.py
```

The probe records device, capability, CUDA build version and driver
information when available. In `settings` we record the deterministic
algorithm and warning flags, autocast, float32 precision and thread counts.
For CUDA we also record matrix multiplication and cuDNN precision and the
cuDNN deterministic and benchmark flags. We record `settings` immediately
before each unchanged replay and `settings_after` when it returns. Both
snapshots of `repeat` must match the original settings. We compare the
two snapshots of the separate CPU replay with each other. We withhold
a pass on any difference. Changes that revert between reads can escape
this check.

We compare the original gradient with `repeat` on the same device and
require exact equality. We check repeatability and CUDA driver availability
before interpreting a blocked sweep. These prerequisites can block a pass
while the sweep retains its own reasons. A known numerical failure still
takes priority. In a CUDA run, `cpu` reports a separate gradient
on the same input bytes with its own settings. We report its residual
only on matching stable branches. A development pass gives no bound
on that cross-device error.

The CUDA probe returns `BLOCKED` without CUDA. The [GPU smoke test](../tests/test_cuda.py)
checks public calls, path equality, device placement and the number of
scalar reads. Its absolute tolerance of 10⁻⁴ for a small distance comparison
is a development check only. CPU-only CI reports the CUDA cases as skipped.

We still need calibrated error and noise budgets, independent replay of
the exact installed wheel on the full corpus, and measurements on a named
GPU for [CUDA agreement](https://github.com/turian/torchzimtohrli/issues/22)
and [waveform gradients](https://github.com/turian/torchzimtohrli/issues/8).
