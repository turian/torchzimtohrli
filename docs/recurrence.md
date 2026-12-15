# Can we update several drive samples at once?

We compare the [sample loop](../src/torchzimtohrli/_filterbank.py) and a
[16-sample prototype](../benchmarks/recurrence.py) with the same six
coefficient tensors. We limit the trial to this one alternative, one
warmup and three measured calls per method. We keep the sample loop
in the development package while [reference replay](https://github.com/turian/verifyzimtohrli/issues/5)
and [accuracy and performance evidence](https://github.com/turian/torchzimtohrli/issues/16)
remain open.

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

## Can we detect a one-sample window shift?

We supply unit decay, gain and rotation with drive $1,-2,1,0,\ldots$.
The third accumulator is zero at the first sample and one thereafter.
For zero-based window offset $i$ we use $(i+1)/1024$ and its complement.
We can therefore predict both overlap sums by counting integer units of
$1/1024$. The final flush adds the two sums and can hide a wrong offset.
We [check each cut](../tests/test_recurrence.py) before flushing, including
both sides of the 564-sample boundary. We advance both weight indices by
one modulo 564, require a changed carry, then restore the indices and
check every carry tensor against the sample loop.

On a prepared worker we run the [drift diagnostic](https://github.com/turian/torchzimtohrli/issues/61)
with the following command.

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCHZIMTOHRLI_RECURRENCE=1 \
  uv run --locked --offline --no-sync python -m pytest -q -s tests/test_recurrence.py
```

We retain the `RECURRENCE_CONTROLS` JSON line with the tested revision.
It compares the direct and blocked loops, then the blocked loop with its
split replay. We record the first changed words, counts and maximum
absolute differences for frames and each final carry, together with CPU
dispatch, threads, Torch version, cuts and SHA-256 hashes of the drive
and concatenated coefficients. The five lanes use an immediate impulse,
a delayed impulse, seeded noise, a tone and a transient. We also force
premature injection to change the first energy. We exclude controls from timing.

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
