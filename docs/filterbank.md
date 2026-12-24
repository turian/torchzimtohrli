# From the combined drive to energy frames

We use the [pinned frequency table](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L83-L108),
[coefficient construction](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L413-L446)
and [sample recurrence](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L147-L208).
We start with one combined resonator and linear FIR value per physical sample.
The 31 lookahead zeros have already served their purpose in the FIR stage.

For a band with decay $w$, phase $p$, drive $s$ and three complex
accumulators $a,b,c$, we compute

$$
u=wa,\qquad b'=wb+u,\qquad c'=wc+b',\qquad a'=u+ps.
$$

We rotate the phase once and divide the energy $|c'|^2$ between the
current and pending frames using the [overlap window](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L274-L279).
A drive impulse at sample zero first affects energy at sample one. With
gain $g$, an initial impulse $s$ followed by one zero gives total energy
$(wgs)^2$ in the partial frame. Injecting before updating $b$ gives a
nonzero first energy instead.

After each 564 samples we emit the current frame, carry the pending
energy and restore each phase's magnitude to its initial gain. At the
end we fold pending energy into a partial frame if one exists. An exact
multiple of 564 emits no additional frame. We leave the caller's
spectrogram allocation and loudness transform to the next stage.

## Development checks

We can replay a single sample or arbitrary chunks with the private
[`_process`](../src/torchzimtohrli/_filterbank.py) function. Each call
returns completed frames and the next state. We can inspect the complex
components, the phase, the current and pending energies and the position
within the block at the first differing sample. We call `_flush` once
on the last state.

Run `uv run --locked pytest tests/test_filterbank.py` in the development
environment. We check three scalar coefficient predictions, a short
complex-number replay, the impulse result, chunk invariance, lane
permutations, a gradient across a split and mutations of the recurrence.
The frequency-table digest uses 130 little-endian binary32 words in
header order, including both outside neighbors. The local tolerances
compare short analytical examples to floating-point evaluation. They
do not set release budgets.

We distinguish a phase reset from magnitude correction with drives $+1$
and $-1$ at zero-based samples 563 and 564. Let $p$ and $q$ be the complex
phasors used at those samples. The first frame remains silent. The next
two values of the third accumulator are $wp$ and $3w^2p-wq$. We predict
about 534 units of partial-frame energy in band 63. Resetting only $q$
to the initial real gain preserves its magnitude but raises the prediction
to about 902. We replay both cases from the same boundary state and then
restore the original phase. These are analytical predictions pending
comparison with native traces.

We also check when [the second full block triggers normalization](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L492-L514).
We double the phasor magnitude after 1,126 silent samples to exaggerate
drift, then end a chunk one sample before the boundary. In separate lanes
we inject unit impulses at zero-based samples 1,127 and 1,128. The
[magnitude correction](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L185-L197)
must preserve the first injection at twice the gain and restore the gain
for the second. Through sample 1,129 we predict respective tail energies
$(2gw)^2(1+9w^2)$ and $(gw)^2$. An early correction quarters the first
energy. A late correction quadruples the second. This deliberate perturbation
tests the timing of the correction and says nothing about natural drift.

This module implements the eager lane-and-band PyTorch path. Eligible forward
calls of at least 4,096 samples on supported CUDA can use an optional
[fused kernel](api.md#automatic-execution). Automatic selection falls back to
the eager path when tracking gradients, chunking or running on unsupported setups.
The sample order remains serial. With $L$
lanes we carry eight arrays of $128L$ floats for the accumulators and
overlap, plus one shared phase pair per band. This excludes temporaries,
input, output and autograd history. The memory for backward grows with the
number of samples even when we split the input.

These stage tests do not measure native state residuals, fusion or device
differences, long-run drift, throughput or peak memory. We still need a
[native state control](https://github.com/turian/verifyzimtohrli/issues/5). We report
[measured CPU drift](recurrence.md#measured-cpu-drift) and
[forward timings](streaming.md#automatic-cuda-forward-scoring).

## CPU backward

Recording every small tensor operation dominated the cost of a CPU gradient.
For ordinary reverse mode on CPU we now record each filter as one graph node.
The forward operations are unchanged. We keep only the injected phase and the
third accumulator at each sample, then run the transposed recurrence backward
in time. The resonator is linear, so its adjoint reads no saved state. We save
its inputs only to rebuild the graph for `create_graph=True`. We accumulate in
autograd's order, and on our signals the first derivatives agree
[bit for bit](../tests/test_fast_backward.py) with the recorded graph. The
tests plant a dropped carry, a lost overlap, a missing decay and reversed
operands in the adjoint, and reject each one.

With `create_graph=True`, forward-mode tangents, `torch.func` transforms or
CUDA inputs we differentiate the original operations. We also use the recorded graph for every call if PyTorch drops either private
function that we use to detect transforms, so gradients stay right but slower.
The outer pass of a Hessian product also crosses the adjoint. It sums in a
different order and agreed with the recorded graph to 1.2e-6 relative error.

We timed forward plus backward on an eight-vCPU Intel Xeon Linux box with
PyTorch 2.14.1 and one thread, differentiating the estimate. Each entry is the
median of 15 calls from three processes, except that the last row uses 1,000
calls from ten processes on another box because short calls were noisy.

| Batch, channels, samples | Recorded graph ms | Adjoint ms | Ratio |
| --- | ---: | ---: | ---: |
| 1, 1, 16,384 | 2,597 | 1,145 | 2.27 |
| 1, 2, 8,192 | 1,419 | 635 | 2.24 |
| 2, 2, 4,096 | 709 | 363 | 1.95 |
| 4, 2, 2,048 | 379 | 214 | 1.77 |
| 7, 2, 1,137 | 268 | 183 | 1.47 |
| 8, 2, 1,024 | 218 | 151 | 1.44 |
| 16, 2, 512 | 156 | 124 | 1.25 |
| 32, 2, 256 | 113 | 116 | 0.98 |
| 1, 1, 512 | 100 | 54 | 1.86 |

The gain is largest for a few long lanes and vanishes for the widest batch,
where arithmetic outweighs the cost of recording. Times and ratios vary between
machines. Across five boxes, the long mono pair gave 2.0 to 2.9.

For the long mono pair only, resident memory grew by a median of 272 MiB before
backward with the recorded graph and 73 MiB with the adjoint. The serial
forward loop is now the largest cost for long lanes.

### Checkpoints

A non-reentrant checkpoint matches saved tensors by position. If its forward and
its recomputation take different paths, it can return a wrong gradient silently,
even for work after the score. Inside a CPU checkpoint, with PyTorch 2.12 or
later, we therefore keep both filters' saved tensors away from it. We save only
the filter inputs and run the filterbank again during backward, so a checkpoint
still frees the per-sample state.

The forward pass decides whether to do this and stores its choice on the
checkpoint. The recomputation reads that choice. A selective checkpoint also
matches operations by position, so there, and in an ordinary checkpoint inside it,
we keep the recorded graph and let the checkpoint see it. We do the same directly
under any other saved-tensor hook.

In the first case we also use the adjoint when an active `torch.func.vmap` maps
none of our inputs. Otherwise a gradient penalty inside the region would save
different tensors when its recomputation runs inside `vmap`.
[Tests](../tests/test_fast_backward.py) remove each rule and show the failure.

Before 2.12, forward mode recomputes nested checkpoints with the wrong saved
tensors, in PyTorch alone too. Most of our calls there raise by chance, and hiding
our tensors turned one of those errors into a wrong gradient. We therefore keep
the recorded graph in every checkpoint on those versions.

A `torch.func` transform can still wrap the score in one pass only, for example
when forward mode recomputes nested checkpoints. First derivatives stay right
because the checkpoint sees none of our tensors. A gradient penalty
(`create_graph=True`) in that region would record a different backward in each
pass, so it raises `RuntimeError`. This refuses some calls that would work with
the recorded graph in both passes.

The forward pass keeps its filter inputs while the checkpoint recomputes the rest,
so a changed waveform would give a gradient that matches neither pass. We store
the drive on the checkpoint and compare it with the recomputed one, only for lanes
that need a gradient. A relative difference above 0.0001 raises `RuntimeError`.
The recorded graph instead gives the gradient of the recomputed waveform, which
does not match the returned score either.

We timed forward plus backward inside one non-reentrant checkpoint, on one thread
with PyTorch 2.14.1 and an Intel Xeon. We report medians of 12 calls from three
processes, and the growth in peak resident memory on the first call:

| Batch, channels, samples | Recorded ms | Adjoint ms | Ratio | Recorded MiB | Adjoint MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1, 1, 16,384 | 4,598 | 1,591 | 2.89 | 586 | 69 |
| 1, 2, 8,192 | 2,316 | 870 | 2.66 | 317 | 55 |
| 2, 2, 4,096 | 1,156 | 458 | 2.53 | 255 | 55 |
| 4, 2, 2,048 | 643 | 274 | 2.35 | 242 | 55 |
| 8, 2, 1,024 | 298 | 166 | 1.79 | 187 | 57 |
| 16, 1, 1,024 | 295 | 173 | 1.70 | 185 | 57 |
| 32, 1, 512 | 168 | 125 | 1.34 | 126 | 62 |

Reentrant checkpoints already used the adjoint, and their times did not change.

## Subnormal decay on Intel CPUs

On an Intel Xeon 6975P-C, scoring an impulse followed by silence took
4.07 times as long as scoring white noise with flush-to-zero disabled.
The ear-drum [resonator](resonator.md) decays into binary32 subnormals, at
zero-based sample 5,086 for a 48 kHz leading unit impulse. It enters a
44-sample subnormal limit cycle beginning at zero-based sample 6,319 (`acc0`
extrema `−16 · 2^-149` to `+16 · 2^-149`, `acc1` extrema `−108 · 2^-149` to
`+112 · 2^-149`). Across a one-second clip this leaves 88.733%
(`42,592 / 48,000`) of `drive` samples subnormal and feeds subnormal tails into
all 128 rotator accumulators in `frame_energy`
([torchzimtohrli#208](https://github.com/turian/torchzimtohrli/issues/208)).

We measured eight mono 48,000-sample lanes under `torch.no_grad()`, with one
intra-op thread on CPU. On that Xeon, the same comparison gave a ratio of
3.33 for `frame_energy` alone. With flush-to-zero enabled, both ratios fell
to 1.00. We observed no slowdown on the measured
AMD EPYC (1.00x–1.01x), Apple arm64 (0.86x–0.96x) or NVIDIA L4 CUDA (0.997x
fused on eight lanes, 1.008x eager on one lane) configurations.

Callers scoring silent-tail audio on Intel CPUs may opt in per thread with
`torch.set_flush_denormal(True)`, restoring `False` afterward if needed. The
perceptual [noise floor](../src/torchzimtohrli/_perceptual.py) has a minimum
value of `744,465.62` (binary32 ULP `0.0625`), so subnormal rotator energies
below `2^-126` sit more than `10^36` times below one ULP of the floor. Enabling
flush-denormal returned the Intel Xeon impulse-to-noise ratio to `1.00x–1.01x`
and left the measured unit-impulse, white-noise and ambient-state batch scores
bitwise unchanged. In a [separate near-zero control](cpu-witness.md#can-a-score-hide-a-difference)
we perturb a single energy bin and observe the change disappear at the noise
floor. We check [quiet-band additions](../README.md#quiet-references-and-high-frequencies)
with the original waveform gain.

We do not call `torch.set_flush_denormal(True)` inside the package. PyTorch
exposes no getter to restore the caller's thread-local MXCSR flag, and
[our ambient-state tests](../tests/test_ambient_state.py) forbid mutating
ambient process state. We also do not add per-sample masking inside
`_process`, which would break subnormal parity controls and slow down normal
audio on every backend.
