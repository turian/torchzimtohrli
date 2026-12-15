# Which sample drives the rotators?

We follow the [pinned analyzer](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L448-L513).
For each lane and zero-based position `t`, we take samples `t` through `t+31`
in increasing order. We apply the two [32-tap filters](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L325-L368)
to this same window. A chunk ending at sample 30 has no output yet. At the
end of the waveform we append 31 zeros once and produce exactly one drive
value per physical input sample.

With the resonator FIR output `u` and the parallel linear FIR output `v`,
we apply the [two-state update](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L67-L81)
from initial state `(0, 0)` in each lane.

```text
x' = 0.97018703367139569 x - 0.02209312182872265 y + u
y' = y + x'
drive = x' + v
```

The second accumulator uses the new first accumulator. We add the linear
branch only to the drive. The real-arithmetic update is linear in its
operands. We make no stability claim from that observation.

## Replaying a disagreement

We use `_resonator.trace_drive` on short float32 tensors of shape
`[lane, sample]` to inspect each FIR, the post-update accumulators and
the drive. To isolate state evolution we can feed the same FIR values to
`_resonator._resonate` with the same initial state. The trace reports the
first nonfinite sample, operation and lane. Ordinary scoring omits this
trace and carries both state tensors across chunks without detaching them.

We check [the input windows and state updates](../tests/test_resonator.py)
with `uv run --locked pytest tests/test_resonator.py`. An impulse at sample
31 reveals both coefficient arrays in reverse order. A leading impulse
isolates the decay because subsequent windows see only zeros. We also
check a reset after sample 39, a stale accumulator and an asymmetric batch.

We distinguish two boundary faults with a negative impulse at sample 32
and chunks of 3, 28, 1 and 1 samples. Flushing before the final sample
loses tap 31 at output 1. If we instead reset the accumulators when the
final padding arrives, both filters still see the correct samples. The
first accumulator then differs at output 2, the first padded window.

Our float32 FIR reduction uses eight partial sums and a fixed binary tree.
[Highway's Dot32](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L89-L101)
can vary SIMD width and fuse multiply-adds. Agreement with
[pristine-controlled traces](https://github.com/turian/verifyzimtohrli/issues/16)
and the hardware-specific numerical budgets remains unmeasured.
