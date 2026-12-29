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

## The overlap window and its reference

Google evaluates the window as `1 / (1 + std::exp(float))` in binary32. We
evaluate only the exponential in binary64 and round it once. At all 564
window offsets this gives the bits of glibc 2.36 `expf`. It does not do so
for every input: an exhaustive comparison found 135,248 binary32 values with
$|x| \le 8.03125$ where the two differ.

Google's window also depends on floating-point contraction. A build with
`-march=x86-64-v3` and contraction allowed changes 203 `weight` and 80
`complement` words. Our authority is therefore the pinned
`-O3 -march=x86-64 -ffp-contract=off` build (`gcc:14.2.0-bookworm`, glibc
2.36) of
[google/zimtohrli at `bca3c9cd`](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94).
We [measured both effects](https://github.com/turian/torchzimtohrli/pull/297#issuecomment-7816768310)
during review. The [filterbank test](../tests/test_filterbank.py) requires
the pinned build's window digests, and the
[companion verifier](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md#filterbank-overlap-window-exp-sensitivity-and-glibc-rounding-behavior)
records the probe. We have not checked in a script that repeats the
comparison of the C++ build variants.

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
the eager path when chunking or running on unsupported setups. Ordinary
gradients use [their own kernels](#cuda-backward).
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
in time. The resonator is linear, so its adjoint reads and saves nothing. We accumulate in
autograd's order, and on our signals the first derivatives agree
[bit for bit](../tests/test_fast_backward.py) with the recorded graph. The
tests plant a dropped carry, a lost overlap, a missing decay and reversed
operands in the adjoint, and reject each one.

With `create_graph=True` PyTorch differentiates the adjoint's own operations, so
second derivatives, and `torch.func.jvp` or `torch.func.grad` over such a backward
pass, work as well. For forward-mode tangents, `torch.func` transforms or eager
CUDA calls we differentiate the original operations. Some
[checkpoints](#checkpoints) and all other saved-tensor hooks do the same.
We also use the recorded graph for every call if PyTorch drops either private
function that we use to detect transforms, so gradients stay right but slower, and
[the lower limit](api.md#errors-and-development-limits) applies.
The outer pass of a Hessian product also crosses the adjoint. It sums in a
different order and agreed with the recorded graph to 1.2e-6 relative error.

Forward mode over the backward pass alone, for example a dual cotangent,
differentiates the adjoint one operation at a time. It is right but slow: for
48,000 mono samples, one backward pass on one thread took 58 s with a dual
cotangent and 2.4 s without. We see the cotangent only in backward and do not refuse it.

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
its recomputation save different tensors, it can return a wrong gradient silently,
even for work after the score. Inside a CPU checkpoint, with PyTorch 2.12 or
later, the filterbank adjoint saves only its drive, where the checkpoint sees it, and
the resonator saves nothing. We run the
filterbank again during backward, so the checkpoint records no per-sample tape while the
region runs. Backward then rebuilds the tape for the whole clip, one score at a time. **For
one score at the 960,000-sample limit a checkpoint therefore saves almost no peak memory.** In
one run on a stereo clip of 480,000 samples per channel, peak resident memory grew by 3,207 MiB
with a checkpoint and by 3,316 MiB without one, and the call took 100 s instead of 70 s.

PyTorch does the matching. A score without gradients saves nothing, and each
backward pass reads its own recomputation. If a waveform changes between the two
passes, through a rounding difference, a random draw or a changed parameter, the
adjoints read the recomputed tensors, as the recorded graph does. With
`create_graph=True` they do not call `torch.autograd.grad` themselves. That would start a
second backward pass, for which the checkpoint recomputes its region again, and a region
that draws random numbers would then mix two draws in one gradient.

Both passes must choose between the adjoint and the recorded graph alike:

- The forward pass decides whether the checkpoint uses the adjoints and stores
  its choice there. It does so only if nothing surrounds the checkpoint: no other
  checkpoint, saved-tensor hook, `torch.func` transform, forward mode or dispatch
  mode. PyTorch must also compare the shapes that both passes save, so
  `determinism_check="none"` keeps the recorded graph. So do selective checkpoints and all
  other saved-tensor hooks.
- Within such a checkpoint, only the operands decide. A score under `jvp` or
  `dual_level` inside the region has a tangent in both passes and is recorded in
  both. `torch.func.jvp` or `jacfwd` over the backward pass wraps the recomputed
  operands without giving them a tangent. If the wrapper needs no gradient, we remove it. If the
  region made a leaf of its own, for example to weight a loss by a gradient norm, the
  wrapper holds that leaf's gradient, and we apply the adjoint to the wrapper itself. `vmap` over
  the backward pass maps none of the waveforms.

**We also compare the passes.** The forward pass lists how it differentiated each score that
needs a gradient, and the recomputation reads the list. If an entry differs, or if the
recomputation starts more scores than the forward pass did, and backward
still needs a tensor saved from there on, we raise a `CheckpointError`. We know of three kinds of
programs that reach this error. PyTorch usually refuses the recorded graph there too. Where shapes
happen to match, it can return the right gradient for one input and silently a wrong one for
another:

- The region reads a tensor that gained a tangent only after the forward pass.
- Forward mode runs over the backward pass, and one score mixes a leaf that the region made with
  a tensor that already needs a gradient. PyTorch then saves many tensors twice.
- The region runs an extra score only when it is recomputed. That breaks PyTorch's rules for
  checkpoints, and the extra score's tensors take the place of later ones.

We look for an extra score before it saves anything, because PyTorch stops recomputing as soon as
it has replaced every tensor. We do so in recorded checkpoints too, except with
`determinism_check="none"` or before PyTorch 2.12. **We cannot see every such region.** A gradient can still be silently
wrong if the extra operations before the score, such as the product in `score(e * w)`, already
replace all tensors that are left. It can also be wrong if the extra score runs before one of the
region's own scores, because we compare only their number. We do not see an extra score inside a
checkpoint of its own either: with early stop on, as by default, it stayed silently wrong on
PyTorch 2.12.0 to 2.16.0.

A region that catches a failed score and calls it again does not run the same operations in both
passes if the score fails only once. The second call then counts as an extra score. We made each of the
first 60 operations of a score fail in the recomputation, on PyTorch 2.12.0 to 2.16.0. For 10 of them
we raise although PyTorch alone would give the right gradient.

[Tests](../tests/test_fast_backward.py) compare checkpointed calls with the same
checkpoint around the recorded graph, over several regions and ways of pulling
back, with estimates that change between the passes.

Before 2.12, forward mode recomputes some nested checkpoints with the wrong saved
tensors, in PyTorch alone too, and saving other tensors than the recorded graph
turned one such error into a wrong gradient. We therefore keep the recorded graph
in every checkpoint on those versions. PyTorch 2.12 did not fix all such errors;
see [the limits we document](api.md) for nested checkpoints and gradient
penalties under forward mode.

We compared 15,139 random programs with 0.9.7 on five PyTorch versions from 2.12.0 to
2.16.0, and 7,166 of them used the adjoints. They mixed scores, penalties, leaves made
in the region, nesting, hooks, transforms and random draws. We found none that 0.9.7 gets right
and this code does not. The same search finds such programs in a version that chose its path
differently for a wrapped leaf. This is a search, not a proof.

We timed forward plus backward inside one non-reentrant checkpoint on one core of a shared
Modal machine, with one thread and PyTorch 2.14.1. We report the median of ten fresh
processes, alternating between 0.9.7 (recorded) and this code (adjoint), and the growth in
peak resident memory after a warm-up on eight samples. All gradients had the same bits:

| Batch, channels, samples | Recorded ms | Adjoint ms | Ratio | Recorded MiB | Adjoint MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1, 1, 16,384 | 7,580 | 2,168 | 3.50 | 620 | 71 |
| 1, 2, 8,192 | 4,071 | 1,367 | 2.98 | 344 | 57 |
| 2, 2, 4,096 | 2,165 | 747 | 2.90 | 256 | 56 |
| 4, 2, 2,048 | 1,314 | 402 | 3.26 | 269 | 56 |
| 8, 2, 1,024 | 869 | 274 | 3.17 | 204 | 57 |
| 16, 1, 1,024 | 900 | 282 | 3.19 | 238 | 57 |
| 32, 1, 512 | 647 | 218 | 2.97 | 260 | 60 |

Second derivatives gained as well, because the adjoint's own operations record a smaller
graph than a replay of the filters. The gradient of a gradient's squared norm at 16,384
samples fell from 28.7 s to 10.3 s inside a checkpoint and from 20.8 s to 9.3 s outside
one (medians of six), with about half the memory growth.

Reentrant checkpoints already used the adjoint, and their times did not change.

## CUDA backward

On CUDA, recording every small tensor operation cost more than the arithmetic.
One 1,137-sample gradient launched 58,158 kernels, which kept the GPU busy for
82 ms of a 1,854 ms profiled call. For ordinary reverse mode from 256 samples
we run the [fused forward kernels](api.md#automatic-execution), then two
compiled kernels that apply the same transposed recurrences as the
[CPU adjoint](#cpu-backward). The first one replays each 564-sample frame from
its saved starting state, so it stores the detailed state of one frame only.

On our signals scores equal the recorded graph's to the bit. We allow a
relative gradient error of 1e-5 against the recorded graph on the same GPU and
measured 2e-7 to 5e-7. The
[tests](../tests/test_cuda_gradient.py) plant eight mistakes in the adjoint and
require each to break that bound. The narrowest one, an unnormalized phase at
the start of a frame, gives 3.3e-5. We first asked planted mistakes to reach
1e-4 and lowered that to 1e-5 after seeing this result.

**Identical calls give the same CUDA gradient bits.** Up to 0.9.6 they could
differ. The alignment path can visit one frame several times, and the backward
of PyTorch's `gather` adds those visits with atomic operations, in any order.
From three visits the order can change the rounding. We replayed each backward
operation 32 times on fixed inputs, and only `gather` varied. In 16 calls on a
decaying-noise pair of 16,384 samples, 10% to 20% of values changed, by at most
5e-7 of the largest gradient. One more kernel now adds the visits in path order.
With it, 16 calls gave the same bits on T4, A10, A100, L40S and L4, for 0.3 to
0.7 ms more per call and no more peak memory. A [test](../tests/test_cuda_gradient.py)
fails with PyTorch's operation. The cases that keep the recorded operations,
listed next, `backend="torch"` and calls without our kernels, including the
fallback after a kernel fails to load, still use `gather`. For those, set
`torch.use_deterministic_algorithms(True)`.

Non-reentrant checkpoints, `save_on_cpu`, `torch.func` transforms, forward mode, batched
cotangents and `create_graph=True` still differentiate the recorded operations.
As on CPU, the outer pass of a Hessian product crosses the adjoint once.

We timed forward plus backward on one NVIDIA L4 with PyTorch 2.16.0+cu132,
differentiating the estimate of mono clips. Entries are medians of three calls
with the recorded graph and 15 with the kernels. Memory is the peak above the
inputs. A gradient that is the first call in a process also spends about
0.7 s compiling, of which 0.2 s is the gradient kernels.

| Batch, channels, samples | Recorded graph ms | Kernels ms | Ratio | Recorded MiB | Kernels MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1, 1, 16,384 | 12,219 | 46.0 | 265 | 49 | 7 |
| 8, 1, 2,048 | 1,493 | 26.1 | 57 | 35 | 19 |
| 16, 1, 1,024 | 816 | 23.7 | 34 | 34 | 37 |
| 32, 1, 512 | 387 | 23.5 | 16 | 33 | 71 |
| 64, 1, 256 | 205 | 21.1 | 9.7 | 34 | 143 |

**Wide batches need more memory.** The kernels hold one frame of state per
lane, about 1.1 MiB. A mono clip uses two lanes, one for each input, so 64 clips
take 143 MiB where the recorded graph took 34.
The limit of 64 channel pairs per call keeps this bounded.

The kernels follow the inputs' device. On two L4s we
[compared gradients](../tests/test_cuda_multigpu.py) with the recorded graph for
inputs on either device while the other was current, and from two threads at
once. Nothing was allocated on the other device.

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
