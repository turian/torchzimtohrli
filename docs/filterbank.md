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

We restrict this prototype to a direct scalar check and an eager lane
and band vectorization. The sample order remains serial. With $L$
lanes we carry eight arrays of $128L$ floats for the accumulators and
overlap, plus one shared phase pair per band. This excludes temporaries,
input, output and autograd history. The backward graph grows with the
number of samples even when we split the input.

Native state residuals, fusion and device differences, long-run drift,
throughput and peak memory remain unmeasured. We need
[controlled native inputs](https://github.com/turian/verifyzimtohrli/issues/5)
and a [matched baseline](https://github.com/turian/torchzimtohrli/issues/15)
before choosing a production strategy or claiming a speedup.
