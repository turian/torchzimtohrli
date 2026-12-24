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

## Deriving the tap digests

We start from the [pinned header](https://raw.githubusercontent.com/google/zimtohrli/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h)
saved as `zimtohrli.h`. We read the two arrays in declaration order and
pack each as 32 little-endian binary32 words. The following command
reproduces the [two expected SHA-256 digests](../tests/test_resonator.py)
without importing the scorer or running the native implementation.

```sh
uv run --locked --offline --no-sync python - <<'PY'
import hashlib
import struct
from pathlib import Path

header = Path("zimtohrli.h").read_bytes()
assert hashlib.sha256(header).hexdigest() == "a8f52791a5ec89e505605f3eecd8e89d91ebe50260f42609e23732d477955814"
for name in ("reso_kernel", "linear_kernel"):
    body = header.decode().split(name + "[kKernelSize] = {")[1].split("};")[0]
    taps = [float(word.strip().removesuffix("f")) for word in body.split(",") if word.strip()]
    print(name, hashlib.sha256(struct.pack("<32f", *taps)).hexdigest())
PY
```

For the CPU gain sweep we place one impulse at sample 1. Only taps 1
and 0 contribute, in that order. We [predict both filter outputs, both
states and the drive](../tests/test_resonator.py) by rounding each
coefficient, input, product and sum separately to binary32. With a
32-sample chunk, the first call emits one sample. We inject a reset at
each recurrence call and check that both filters still agree while the
first active lane loses state at sample 1. We then remove the reset and
repeat the original comparison. These are predictions for separate
float32 operations on CPU. They do not establish the rounding behavior
of a fused implementation.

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

In the irregular chunk test we replace every value of the allocation
template with NaN. Only the chunks supply samples, so the drive must stay
unchanged. After 48 samples, we have emitted 17 windows and kept 31
samples for lookahead. Resetting the accumulators at that point must
change output 17 first. We then restore the carry and replay the same
chunks.

We distinguish two boundary faults with a negative impulse at sample 32
and chunks of 3, 28, 1 and 1 samples. Flushing before the final sample
loses tap 31 at output 1. If we instead reset the accumulators when the
final padding arrives, both filters still see the correct samples. The
first accumulator then differs at output 2, the first padded window.

Our float32 FIR reduction uses eight partial sums and a fixed binary tree.
[Highway's Dot32](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L89-L101)
can vary SIMD width and fuse multiply-adds. We track broader
[pristine-controlled comparisons](https://github.com/turian/verifyzimtohrli/issues/16)
and hardware-specific numerical budgets separately.

## Comparing a staged native run

We use the [filter-drive/1 record](https://github.com/turian/verifyzimtohrli/blob/536931c0b4b998636931e4d48a48d07a58a601e1/docs/filter.md)
from a trusted, private SSE2 build. We keep its `smoke.json` and
`v07-v08.json` together in `$STAGE`. From the locked Torch environment
we run the [offline probe](../tools/probe_resonator.py).

```sh
uv run --locked --offline --no-sync python -I tools/probe_resonator.py "$STAGE"
```

We check the trace digest against the smoke receipt, pin the analyzer,
instrumentation and C++ probe, then reconstruct all five input hashes.
We compare the two FIRs, pre-update and post-update states and drive
at each of 565 samples. We reconstruct the prior Torch state from the
previous output, starting at zero. We run once with whole inputs and
once with the [native cuts](https://github.com/turian/verifyzimtohrli/blob/536931c0b4b998636931e4d48a48d07a58a601e1/fixtures/filter/native.cc).
Each window has at most one nonzero term. We require exact finite
binary32 values and accept either sign of zero.

The `PASS` line covers the exact drive comparison. We check the exit
status separately because the energy controls run afterward. Exit 0
means the controls passed. Exit 1 identifies a non-tensor result,
a shape or dtype mismatch, or the first changed schedule, case, sample and
operand. We check each operand before combining tensors so that implicit
promotion cannot hide a precision change.
If the stage is valid but scoring it raises an exception, we print `FAIL` with
the exception's type and exit 1. Exit 2 distinguishes invalid native operands,
unavailable evidence or dependencies, and failure to publish a requested energy
export. Sample coordinates in the native controls must be JSON integers.

We can add `--difference FILE` to retain the compared shapes, types or
binary32 words. We close a complete JSON record with mode `0600` before
linking it to the requested name. We never overwrite an existing file.
If this optional diagnostic cannot be saved, we warn and preserve the
original verdict.
The console omits the private values and path.

### Replaying the native drive

We supply the recorded drive directly to the CPU [filterbank](filterbank.md).
We compare the two emitted energy frames before loudness conversion and
the overlap carried into the second frame with the instrumented native
observations. We require the independent reconstruction to agree with
the observed native energies. Older stages without these observations
block the replay.

We check that the split replay recovers the whole-input energy words.
The native reset control replaces the delayed impulse's last resonator
transition with the silent transition. We replay its changed drive at
sample 564 and require both frames to stay fixed. That drive enters the
first accumulator too late to change the third accumulator's energy.
We then restore the original sample.

`CPU_FRAME_ENERGY` reports the number of unequal binary32 words and the
maximum absolute difference over 1,280 frame values and 640 carry values.
We count both signs of zero separately here. With `--difference` we keep
the first differing case, coordinates and words for each comparison in
the private file. We label these differences `MEASURED`. We have no
frozen energy tolerance or release verdict. Invalid candidate values,
layouts and inconsistent split or reset replays fail the controls.

### Private words for an independent recount

We can export the exact Torch operands compared above to a new private
file. We use a separate destination for `--difference`, and treat names that
differ only in case as one. We check both destinations before scoring. A taken
energy destination blocks the run. A taken difference destination is a warning.

```sh
uv run --locked --offline --no-sync python -I tools/probe_resonator.py "$STAGE" \
  --energy-words "$PRIVATE/energy.json"
```

The `torch-supplied-energy-v1` JSON record binds `filter_sha256` to the
bytes of `v07-v08.json` read during this run. In native case order we
store `id`, `frames` (two rows of 128 bands) and `carry` (128 bands).
Each value is an eight-digit lowercase hexadecimal binary32 word,
including the sign of zero. We publish the completed file with mode
`0600` and refuse to replace an existing destination. Only this option
adds a `CPU_ENERGY_SHA256` line after the aggregate, with the digest of
the exact file bytes. We keep the raw words and paths out of the log.

The [independent recount](https://github.com/turian/verifyzimtohrli/issues/116)
can compare these words directly with the native observations. These
five sparse CPU inputs leave dense FIR reductions, CUDA and release
agreement unmeasured.

### Checking dense FIR words

We use `--dense-fir-trace "$STAGE/dense-fir.json"` for a trusted
`dense-fir/1` recording. We require a `native-smoke-v1` receipt named
`smoke.json` beside it. The receipt records `build.google_dispatch` and
`dense_fir_sha256` over the exact trace bytes. We pin the revision,
source, header, recorder and instrumented source in the
[reader](../tools/probe_resonator.py). For each of five input hashes
we also check the [independently recorded native digest](https://github.com/turian/verifyzimtohrli/blob/31e6cb08d7bdc5e2177495c3928521d87fea0743/verification/waveform-boundaries.json)
of row-major little-endian binary32 values in the order
`reso_fir, linear_fir, x_after, y_after, drive`. These checks bind
the data to the recorded experiment. They cannot prove a new run occurred.

We require two ordered `controls` for `two_term_cross_group`. Omitting
the linear branch at sample 0 changes `drive` to `x_after`. Resetting
both accumulators before sample 1 changes `x_after` to `reso_fir`. Each
record names the case, fault (`omit_linear` or `reset_resonator`), sample,
field and the original and altered hexadecimal words. Missing or
inconsistent evidence blocks comparison (exit 2).

In [the independent replay](https://github.com/turian/verifyzimtohrli/blob/31e6cb08d7bdc5e2177495c3928521d87fea0743/verification/waveform_boundaries.rs),
static SSE2 combines lanes 0 and 3, then 1 and 2. The eager Torch
reduction uses eight lanes. With the default zero-ULP threshold the
first disagreement is in `linear_fir` at sample 9 of the first case
(`3f9c16f8` native, `3f9c16f9` Torch, exit 1). A local
`--dense-fir-check` reconstructs both trees and leaves native execution
unmeasured.
