# Can we update several drive samples at once?

A 16-sample blocked update matches the sample loop in real arithmetic but
changes binary32 rounding, as the [measured CPU drift](#measured-cpu-drift)
shows. We therefore keep the sample loop in [the layout we ship](#which-layout-do-we-ship).

We compare the [sample loop](../src/torchzimtohrli/_filterbank.py) and a
[16-sample prototype](../benchmarks/recurrence.py) with the same six
coefficient tensors. We also time the [earlier loop layout](https://github.com/turian/torchzimtohrli/blob/28d4adfa007c2724af8b46ee39d71267cd45f1c0/src/torchzimtohrli/_filterbank.py#L83-L115).
We limit each method to one warmup and three measured calls.

We negate the sine vector and add the drive's singleton dimension
once per chunk. For 384,000 samples split at 564, each operation runs
681 times. We use the same phase arithmetic in both loop layouts. We compare
the two layouts word for word, including the phase, all
three complex accumulators, both overlaps and the emitted frames.
We compare whole and chunked resonator drives before replaying a strided
input. Reversing rotation preserves energy but fails the phase check.
After restoring the rotation we compare drive gradients across a split.
The operation counts alone give no wall-time estimate.

For sample $j$ within a block, starting at one, we divide the three
complex accumulators by $w^j$ where $w$ is the band decay. If $p_j$ is
the incoming phasor and $s_j$ the supplied drive, the resulting states obey

$$
A_j=A_{j-1}+p_js_j/w^j,\qquad B_j=B_{j-1}+A_{j-1},\qquad C_j=C_{j-1}+B_j.
$$

We compute three prefix sums and restore the powers before measuring
energy or carrying state. We restart the powers after at most 16 steps
to bound the inverse factors. We stop each block at the next 564-sample
boundary to apply the [original overlap and phasor correction](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L492-L514).
These real-arithmetic identities change binary32 rounding. A different
chunk partition can change the rounding again.

## Which layout do we ship?

The package computes [`frame_energy`](../src/torchzimtohrli/_filterbank.py)
serially in sample order, vectorized across lanes and the 128 bands. We carry
each of the three complex accumulators as `[real/imaginary, lane, band]`, each
of the two overlaps as `[lane, band]`, one `[real/imaginary, 1, band]` phase
shared by all lanes and the offset within the 564-sample frame. Every sample
decays the old first accumulator and adds it to the decayed old second one.
The third then adds that new second accumulator to its own decayed old value.
Only then do we inject the drive into the decayed first accumulator. We rotate
the phase and add the energy of the new third accumulator to both overlaps.
The same state crosses any chunk split.

This is the eager path on CPU and CUDA. For ordinary reverse mode on CPU we
record it as one graph node with a
[hand-derived adjoint](filterbank.md#cpu-backward). Where CUDA supports it, the
[fused kernel](api.md#automatic-execution) replaces it for eligible calls and
[compiled kernels](filterbank.md#cuda-backward) compute eligible gradients.
We do not ship the blocked prototype.

For the full filterbank, [reference replay](https://github.com/turian/verifyzimtohrli/issues/5)
of native states, long-run drift and peak memory remain open.

## Can we detect a one-sample window shift?

We supply unit decay, gain and rotation with drive $1,-2,1,0,\ldots$.
The third accumulator is zero at the first sample and one thereafter.
For zero-based window offset $i$ we use $(i+1)/1024$ and its complement.
We can therefore predict both overlap sums by counting integer units of
$1/1024$. The final flush adds the two sums and can hide a wrong offset.
We [check each cut](../tests/test_recurrence.py) before flushing, including
both sides of the 564-sample boundary. Advancing the indices one step
adds the difference between the endpoint weights to the current sum and
subtracts it from the pending sum. At rollover we check the emitted frame,
the pending sum promoted to current and the reset pending buffer. We then
restore the indices and check every carry tensor against the sample loop.

## Recording the drift

We run all recurrence tests in the regular suite. On a prepared worker
with a clean checkout, we repeat only the reporting test.

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCHZIMTOHRLI_RECURRENCE=1 \
  uv run --locked --offline --no-sync python -m pytest -q -s \
  tests/test_recurrence.py::test_supplied_drive_records_drift_without_a_release_tolerance
```

The `RECURRENCE_CONTROLS` JSON line includes the checked-out commit from
`git rev-parse HEAD`. CI copies the same record to its job summary.
We preserve the aggregate with its revision and run link in the
[measurement issue](https://github.com/turian/torchzimtohrli/issues/73)
so we can consult it after the logs expire.
It compares the direct and blocked loops, then the blocked loop with its
split replay. We record the first changed words, counts and maximum
absolute differences for frames and each final carry, together with CPU
dispatch, threads, Torch version, cuts and SHA-256 hashes of the drive
and concatenated coefficients. The five lanes use an immediate impulse,
a delayed impulse, seeded noise, a tone and a transient. We also force
premature injection to change the first energy. We exclude controls from timing.

### Where does the carry first differ?

In the five-lane control and the staged excerpt we record `checkpoints`
after 16, 560, 564, 580, 1,124, 1,128 and 1,129 consumed samples, before
the final flush. Each 564-sample window contains 35 groups of 16 and a
last group of four. We observe the state at those existing group boundaries.
Splitting at 563 would change the prefix sums we want to measure.

At each checkpoint we require both sample loops to agree
word for word. We report the current loop's differences from the blocked
prototype for phase, three accumulators and both overlaps. We check that
observation preserves the emitted frames and final state of each loop.
Our [reset control](../tests/test_recurrence.py) changes the pending buffer
to negative zero at 564. The next update erases that change. We require
the checkpoint comparison to detect it and pass again after restoration.
These checks compare Torch implementations with shared coefficients.
We still need the [native state replay](https://github.com/turian/verifyzimtohrli/issues/5).

## Measured CPU drift

We check the table against a [saved aggregate](../tests/test_recurrence_history.py).
It describes the two runs below. We measure current drift independently
and impose no historical target on the blocked prototype.

We observed the same aggregate differences in the [AVX2 run](https://github.com/turian/torchzimtohrli/actions/runs/49501372225)
at [ab37559](https://github.com/turian/torchzimtohrli/commit/ab3755906e4971e6c6fec28470697a00dbed2986)
and the [AVX512 run](https://github.com/turian/torchzimtohrli/actions/runs/49502704428)
at [0d1596c](https://github.com/turian/torchzimtohrli/commit/0d1596ce92027f5f965d31a19c570d7572e5ba66).
Both used Python 3.13.18, Torch 2.14.1+cpu and two threads. We split at
samples 1, 31, 563, 565 and 1,127. We give changed binary32 word counts
and maximum absolute differences for the two comparisons.

| Field | Words | Direct vs blocked | Max absolute | Blocked vs split | Max absolute |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frames | 1,920 | 1,728 | 73,400,320 | 1,594 | 8,388,608 |
| Phase | 256 | 223 | 0.00555419921875 | 193 | 0.000732421875 |
| First | 1,280 | 1,099 | 0.0045166015625 | 1,014 | 0.001220703125 |
| Second | 1,280 | 1,110 | 0.025390625 | 1,038 | 0.0048828125 |
| Third | 1,280 | 1,131 | 0.375 | 1,055 | 0.078125 |
| Current | 640 | 605 | 73,400,320 | 571 | 5,242,880 |
| Pending | 640 | 554 | 84 | 526 | 11 |

The first changed frame words were `4793a600` and `4793a5fb` at
(frame 0, lane 0, band 0). Splitting the blocked loop first changed
band 1 of that lane from `486047c8` to `486047c7`. In both runs the
drive SHA-256 was `73a381c85384143a01911f8cc58bf5120e4883a5b057dde49f94c1b8d4378899`
and the coefficient SHA-256 was `7d46e98f126d99063aed0ba9b491cf5371ca71669b646abcf24f2ce1a3366d71`.
These two observations leave other inputs and dispatch modes untested.

## Grouping the resonator's two products

The resonator multiplies its two state vectors separately. We test whether one
[grouped call](../benchmarks/resonator_products.py) is faster, on synthetic
operands, without changing the scorer:

```sh
uv run --locked --offline --no-sync python -m benchmarks.resonator_products --device cpu
```

The run requires bit-identical state traces (exit 1 otherwise) and exits 2 when
CUDA is requested but unavailable. It reports raw timings for both methods and
keeps the speedup verdict blocked. It says nothing about FIR, filterbank or
scoring throughput.

## Timing an excerpt

```sh
OMP_NUM_THREADS=2 uv run --locked --offline --no-sync python -m benchmarks.recurrence \
  "$STAGE" "$MANIFEST_SHA256" --device cpu
```

For timing we use only the first manifest row of the [staged ODAQ pairs](benchmark.md).
We verify its two stereo payloads and start one second into each. We
keep 1,129 drive samples after 31 samples of real lookahead. We time
resident inference from initialized inputs through the final flush.
We exclude drive and coefficient preparation and drift checks. We
synchronize around each CUDA call when using `--device cuda`.

We keep the ODAQ timing and drift record private. Invalid staged PCM,
including nonfinite samples or values outside $[-1,1]$, blocks the run
(`BLOCKED`, exit 2). If a method changes on repeat or produces a nonfinite
observation, we withhold timings (`FAIL`, exit 1). We assign no cross-method
tolerance, native agreement, speedup or full-recording score to this diagnostic.
