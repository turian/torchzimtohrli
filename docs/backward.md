# What does the gradient measure?

We differentiate the raw channel distance with respect to the estimate
samples. Autograd follows the selected ordered frame pairs, including
repeats. We retain the continuous path through the filter state, both
channel maxima and the two scaling factors. A changed alignment or maximum
winner can change the derivative. We make no inference about listener
preferences or training performance.

## Reproduce a development probe

On an approved build worker with the locked CPU environment we run

```sh
uv run --locked python -m pytest -q tests/test_backward.py
uv run --locked python tools/probe_gradients.py --device cpu
```

We use a deterministic signed pair of 1,137 samples at 48 kHz. The
[probe](../tools/probe_gradients.py) hashes each mono array in little-endian
binary32 order and prints JSON. We use the gain direction and provisional
thresholds of the [independent derivative protocol](https://github.com/turian/verifyzimtohrli/issues/8).
For each step from 2⁻⁸ through 2⁻¹¹ we compare the distance slope with the
gradient projected onto the actual rounded sample difference. We require the
two smallest steps to agree within their combined budgets and each slope to
exceed four times its own budget of 2ε/h + 0.005 |slope|, where ε = 2⁻²³.
We retain the decisions for both perturbations, including the terminal pair,
maximum indices, scaling direction, variance zeros, structure floor and
similarity clamp. We report individual gaps in their original units. A tie
or changed decision makes the directional comparison unstable.

We also report gradient norms, zero and nonfinite fractions, and changes under
a small perturbation or reduced gain. We compare one unchanged replay with
one projected step of size 1/512 along the negative gradient normalized by
its largest absolute sample. The decrease must exceed 8ε with the same
decisions. We only interpret this as a numerical change in this distance.

The `directional_verdict` covers the sweep alone. The `verdict` covers the
full probe. The command exits 0 when the development checks also have a
stable decrease and comparable gradients, 1 on failure, or 2 for unavailable
or unresolved evidence.

## Which failures can we detect?

We run three [short public waveform tests](../tests/test_backward.py) on
CPU and, when available, CUDA. We use the same steps and derivative budgets
on both devices.

- We divide the 96-sample estimate by eight and check its gain direction.
  Detaching the two pair scaling factors keeps the score and path unchanged
  and leaves a nonzero gradient. We require the slope check to reject that
  gradient, then restore the factors and reproduce the original gradient.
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
uv run --locked --no-sync python -m pytest -q -rs tests/test_backward.py -k cuda
uv run --locked --no-sync python -m pytest -q -rs tests/test_cuda.py
```

The probe records device, capability, runtime, driver information when
available, precision settings and same-input CPU gradient residuals.
It returns `BLOCKED` without CUDA. The [GPU smoke test](../tests/test_cuda.py)
checks public calls, path equality, device placement and the number of
scalar reads. Its absolute tolerance of 10⁻⁴ for a small distance comparison
is a development check only. CPU-only CI reports the CUDA cases as skipped.

We still need calibrated error and noise budgets, independent replay of
the exact installed wheel on the full corpus, and measurements on a named
GPU for [CUDA agreement](https://github.com/turian/torchzimtohrli/issues/22)
and [waveform gradients](https://github.com/turian/torchzimtohrli/issues/8).
