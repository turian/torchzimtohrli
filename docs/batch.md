# Eight-second batch regression

This forward regression scores the eight-second
[14-pair workload](https://github.com/turian/torchzimtohrli/issues/7)
through three public calls and checks that each output stays with its own
input pair and channel. We keep it separate from
[throughput measurement](benchmark.md) and independent CPU and CUDA qualification.

## Run on an approved worker

We run the short mono and stereo controls in ordinary CPU CI. They use
1,044 samples, one complete analysis block and the same 480-sample tail
as the full input. We select the two full cases explicitly on a worker
with the dependencies already staged.

```sh
TORCHZIMTOHRLI_FULL_BATCH=cpu uv run --locked --offline python -m pytest -q -s tests/test_batch.py::test_checkpoint_batch
```

For a separately authorized CUDA worker, we preserve its installed project,
pytest and CUDA-enabled Torch with `--no-sync`. The Linux lock selects CPU
Torch during a normal sync.

```sh
TORCHZIMTOHRLI_FULL_BATCH=cuda uv run --locked --offline --no-sync python -m pytest -q -s tests/test_batch.py::test_checkpoint_batch
```

An unset selector skips both full cases. An invalid selector fails. A
requested CUDA run without an available GPU reports `BLOCKED` and exits
unsuccessfully. We require two passing cases for each requested device.

## How do we detect a dropped tail or lost state?

We replay the short controls after removing the last 480 samples from
both inputs. Pair 13, channel 0 now has the same silent spectrogram on
both sides. Its path has one position and its score matches silent
pair 0. We require the full batch's tail assertion to reject those scores.
We then restore the samples and replay the scorer in 31-sample chunks.
We require the same first frame, a distinguishing second frame, two path
positions and exact recovery of every original channel score.

For [chunk continuity](https://github.com/turian/torchzimtohrli/issues/13)
we use 1,129 samples so the last block contains a single sample. We pair
a transient lane with a silent neighbor. On the silent lane all three
successors at (1, 1) tie, so we require the diagonal to (2, 2). We compare
chunks of 1, 2, 7, 16, 31, 64 and 564 samples against a single 1,130-sample
capacity. On each device we require exact agreement in the drive, frame
energies, perceptual bins, maxima, scaling decisions, ordered paths,
validity masks, similarity windows and channel distances.

We [test a lost overlap](https://github.com/turian/torchzimtohrli/issues/52)
by clearing the energy carried into the second frame at the first
564-sample boundary. We preserve the phase and three filter accumulators.
We require the drive to stay fixed and the energy to change only in
frame 1 of the active reference and estimate, counting from zero. This
isolates the overlap from the silent lanes and the final partial frame.
We restore the carry and repeat the identical 564-sample split on the
same device, requiring every recorded stage to agree exactly.

We also put a single impulse at the end of a 32-sample stereo batch
and split just before that sample. Only the second pair's first estimate channel
can see that impulse in its first FIR window. We check that the drive,
energy and public score distinguish the same lane. After scoring, we
deliberately switch Torch's deterministic mode before taking the final
settings snapshot. We require a blocked comparison even though the
scores match. We restore the original mode and warning policy and require
the entire trace to match again.

We run these short checks on CPU and also on CUDA when available. To
replay them on a staged worker and see diagnostics and durations, we run

```sh
uv run --locked --offline --no-sync python -m pytest -q -s -rs --durations=5 tests/test_batch.py -k 'short_checkpoint or chunk_sizes or chunk_repeat'
```

We check the skip report for unavailable CUDA. Each split-size sweep
prints a `CHUNK_REPLAY` JSON record with the Torch build, device, thread
count, deterministic algorithm and warning settings, and the first
changed lane, frame, band and energy values under the reset. We include
the repeated size of 564 in `split_sizes` and identify it in
`repeat_chunk_size`. We compare `repeat.settings` and
`repeat.settings_after` to the original `settings` using the
[gradient probe](backward.md) settings on each device.
[A change at either observation](https://github.com/turian/torchzimtohrli/issues/59)
blocks the same-device repeat and fails the test.
We leave `cross_device_error` as `UNMEASURED` even if both devices pass.
We measure [CPU and CUDA differences](../tests/test_cuda.py) separately.

When comparing [earlier chunk reports](https://github.com/turian/torchzimtohrli/issues/71),
we read the former `threads` field as `settings.intraop_threads`.
We also look under `settings` for the formerly top-level
`deterministic_algorithms`, `deterministic_warn_only` and, on CUDA,
`cudnn_deterministic` and `cudnn_benchmark`. A missing replay snapshot
leaves the settings comparison unmeasured.

## Can a correct score hide a lost gradient?

We use 565 samples so that one sample follows the cut at 564. We
differentiate the right channel distance minus the left for one stereo
pair through `zimtohrli`. We then make three independent copies, swapping
the channels in the first and last. Through `distance_batch` we subtract
the last copy’s right output from the first copy’s left output. After
undoing the swap we compare both waveform gradients with the single pair.
The four unused channels must have exactly zero gradient.

The public filterbank already splits at 564. We replay the batch with
both recurrences taking all 565 samples together, then split both at 564.
Both frames must appear on the diagonal in every lane. We detach only
the overlap energy carried into frame two for the last estimate channel.
This preserves every distance while changing the gradient only in
that channel. We restore
the connection and require the first sample’s derivative to be closer
to the unsplit result than with the fault. Both selected channels must
retain the original nonzero derivative signs at sample zero.

## Can a shared reference hide a gradient in the wrong row?

We expand one stereo reference across two predictions with different
gains. We differentiate one right-channel score with respect to both
inputs and the shared reference. We compare those derivatives with the
same 597-sample pair scored alone. We then reverse the predictions so
that the selected right channel moves from row 0 to row 1.

We [exchange the identical reference rows](../tests/test_batch.py)
before calling `zimtohrli(preds, target)`. The scores, prediction gradient
and summed reference gradient survive the swap. We inspect the gradient
of the expanded reference **before the sum**. Its only active channel
is now in row 0 while the prediction gradient remains in row 1.
Restoring the pairing must put both gradients in row 1, with exact
zeros in every other channel.

We also split at sample 563, one sample before the first frame ends,
and exchange the reference spectrograms just before pair scaling.
We require the same wrong row and recovery. In this diagnostic we
also check the two diagonal alignment positions in every lane.

We run `uv run --locked python -m pytest -q -rs tests/test_batch.py -k stereo_batch_gradient`
on CPU and add `--offline --no-sync` before `python` on a staged CUDA
worker. We use Torch’s default float32
`assert_close` for the full gradient comparisons on each device.
This checks [gradient routing](backward.md) on the selected path.
Independent directional agreement and cross-device error remain separate.

## What can fail?

We construct signed, strided float32 views of shape `[14, C, 384000]`
at 48 kHz, with one or two channels. We repeat a waveform with different
estimate gains and offset the second channel. We compare the following
[public calls](api.md) on the same device.

1. We collect every channel from `distance_batch` with no reduction. We
   check a silent identity, an asymmetric stereo pair and the tail control.
   In pair 13, channel 0, only the final 448 estimate samples are active.
   The 32 quiet samples at the start of the last partial block keep the
   burst beyond the preceding block's 31-sample FIR lookahead. Dropping
   that block would make the pair indistinguishable from silent pair 0.
2. We rotate all pairs by one position, pass the predictions first to
   `zimtohrli`, undo the rotation and compare every channel to its original
   position. A mismatch index identifies the original pair and channel.
3. We replay pair 13 alone through `distance`. We check that every input
   word survived the three calls.

We require finite scores on the requested device. Within one device we
use the [short batch tests'](../tests/test_batch.py) absolute tolerance of
3 × 10⁻⁷ and zero relative tolerance. This checks the association of
outputs with inputs. A matching score can conceal a changed path. The
[CUDA checks](../tests/test_cuda.py) and [independent corpus comparison](https://github.com/turian/torchzimtohrli/issues/22)
have separate responsibilities.

## Read the result

Each full case prints a line beginning with `CHECKPOINT_BATCH ` followed
by JSON. We record the device, shape, Torch build, check stage, verdict,
channel distances and maximum absolute differences as they become available.
The process peak resident set includes the test harness, input copies and
earlier cases in the same process. For independent host peaks we run
`'tests/test_batch.py::test_checkpoint_batch[mono]'` and
`'tests/test_batch.py::test_checkpoint_batch[stereo]'` in separate commands.
We synchronize CUDA and reset allocator peak counters before constructing
each input. The allocated and reserved byte counts include test tensors.
Reserved memory may include cached blocks. These measurements describe
the regression process and do not establish a production memory limit.
