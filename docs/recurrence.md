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

On a prepared worker we run

```sh
uv run --locked --offline --no-sync python -m pytest -q -s tests/test_recurrence.py
OMP_NUM_THREADS=2 uv run --locked --offline --no-sync python -m benchmarks.recurrence \
  "$STAGE" "$MANIFEST_SHA256" --device cpu
```

The tests use supplied impulses, noise, a tone and a transient. We check
an exactly representable case and force premature injection to change
the first energy. We exclude these controls from timing.

For timing we use only the first manifest row of the [staged ODAQ pairs](benchmark.md).
We verify its two stereo payloads and start one second into each. We
keep 1,129 drive samples after 31 samples of real lookahead. We time
resident inference from initialized inputs through the final flush.
We exclude drive and coefficient preparation and drift checks. We
synchronize around each CUDA call when using `--device cuda`.

We keep the JSON record private. It gives the first different words
and maximum absolute difference for emitted energies in frame, lane,
band order and for each final carry tensor. We also compare the blocked
run with an irregularly split replay. We require exact repeats within
each method. We assign no cross-method tolerance, native agreement,
speedup or full-recording score to this diagnostic.
