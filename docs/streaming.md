# Streams of complete stereo batches

We submit equal-length pairs through `zimtohrli(preds, target)`. The result
has shape `[B, 2]` for stereo input `[B, 2, T]`. Each call starts with
fresh auditory state. Within one call we carry filter and overlap state
across internal chunk boundaries for each channel, and independent pairs
share no such state. When a recording arrives in pieces, we cannot score
each piece and average the distances, because the drive uses lookahead and
scaling and alignment depend on the complete pair. We expose no incremental
scorer for one unfinished recording.

## Automatic CUDA forward scoring

We timed [the installed implementation](https://github.com/turian/torchzimtohrli/tree/ff20ddf4217790b2bff649a473abbd72d2ca9324)
with default selection on a single worker. We used an NVIDIA L4, driver
620.70.06, PyTorch 2.14.1+cu130 and four Intel family 6 model 85 vCPUs.
The VM reported no CPU SKU or clock speed. We compiled the
[pinned Google binding](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94)
with GCC 14.2, `-O3 -march=native -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC`
(target `cascadelake`). We ran each width in a fresh interpreter. Each
pair has two channels, 384,000 samples per channel at 48 kHz. We count
a stereo pair once.

| Pairs | First CUDA call | CUDA repeat | Three disjoint CUDA batches (s) | Mean Google, 1 worker | Mean Google, 4 workers | Peak CUDA allocation |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 16 | 1.662 s | 1.139 s | 1.160, 1.159, 1.146 | 4.118 s | 1.074 s | 659 MiB |
| 32 | 1.783 s | 1.306 s | 1.288, 1.275, 1.274 | 7.663 s | 2.391 s | 1,317 MiB |

We include input transfers, public validation, the forward pass, the
return to CPU and synchronization. We include CPU pool dispatch. We
exclude audio loading, input generation and the first call and its replay
from the means. Across all ten calls the input and score digests matched
[the earlier eager CUDA records](https://github.com/turian/torchzimtohrli/issues/96#issuecomment-7732066590).
We use hashes for diagnosis. Numerical qualification against the reference
requires a separate comparison of scores and decisions.

The FIR kernel reads ahead within each lane. The resonator keeps its
two states in one thread per waveform. A third kernel updates one
filter per thread, passing the complementary energy to the next block
and flushing the final partial frame. This removes per-sample launches
while retaining the sequential dependencies. In this timed revision we used
PyTorch for perceptual mapping, scaling, alignment and NSIM. These timings
predate the [CUDA alignment walk](alignment.md#cuda-inference).

In [a separate latency probe](https://github.com/turian/torchzimtohrli/tree/dddc9e81439d77e44dab5bdbca8a9aa81baed5dd)
the first fused call on a 256-sample stereo pair took 0.481 s including
compilation. The repeat took 0.013 s. At 4,096 samples a warm fused call
took 0.023 s and an eager CUDA call took 0.930 s. We chose 4,096 to
avoid first-call overhead for short clips. The best threshold can vary
with hardware and reuse. A single eight-second stereo pair took 1.033 s
fused and 86.677 s eager in one trial. The scores agreed on both channels.

We compare both front ends at frame boundaries, then check scaling
winners, active branches, valid alignment coordinates and channel scores.
We require a missing overlap contribution to change the tail, and the
restored coefficients to recover it. We use `atol=1e-6` and `rtol=1e-5`
for these development comparisons. To include the first timed batch
at both full widths, run in a staged CUDA environment from the checkout.

```sh
TORCHZIMTOHRLI_FULL_CUDA=1 uv run --locked --offline --no-sync \
  python -m pytest -q tests/test_cuda_fused.py
```

For timing, the [stream runner](../benchmarks/stream.py) defaults to
automatic selection. Add `--backend torch` for the earlier eager path or
`--backend cuda_fused` to require acceleration. We record both the
requested `backend` and the `resolved_backend` we observed during the
public calls. We label this record `observation_origin: executed_public_call`.
We check the selector for automatic dispatch and the invoked frontend
for explicit dispatch. Missing, extra or changing dispatches fail the
measurement. We leave missing origins in older records unknown.

Each record keeps the `first` call, its `warm` repeat on the same inputs and
three `trials` on new batches, with SHA-256 digests of the inputs and scores.
The repeat must agree within `atol=1e-6` and `rtol=1e-5`, so
`score_replay_exact` says whether the score bytes matched and
`score_replay_max_abs` gives the largest difference. A training record also
carries `gradient_sha256`, which must be identical on the repeat.
The following historical results use eager PyTorch.

## Eight-second forward throughput

We scored [the same input bytes](https://github.com/turian/torchzimtohrli/issues/96#issuecomment-7732066590)
on an NVIDIA L4 and a separate four-vCPU Linux worker. The Google columns
use the Python binding compiled with GCC 14.2 for the worker CPU
(Intel family 6 model 85, target `cascadelake`). The two L4 columns use
the [earlier implementation](https://github.com/turian/torchzimtohrli/tree/28d4adfa007c2724af8b46ee39d71267cd45f1c0)
and the [revised filter loop](https://github.com/turian/torchzimtohrli/tree/330cd7ac7021417561790fc7967b938ccdd2cff8).
All timings are mean wall seconds per batch.

| Stereo pairs | Google, 1 worker | Google, 4 workers | Earlier L4 | Revised L4 | Revised L4 pairs/s | Peak allocation on each L4 run |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 3.694 | 1.180 | 92.855 | 83.398 | 0.192 | 666 MiB |
| 32 | 7.441 | 2.265 | 101.244 | 88.684 | 0.361 | 1,318 MiB |

We timed three successive disjoint batches after a first call and a
repeat of that call. We include GPU transfers, synchronization and CPU
pool dispatch when used. We exclude setup, generating the timing inputs
and loading audio. We count a stereo pair once and divide all paired
seconds by the sum of the three wall times. At 32 pairs we processed
2.89 audio seconds per second on the revised L4 run. Keeping up with
32 simultaneous live sources would require at least 32.

We used disabled gradients for these forward calls. The
[14-pair timing](benchmark.md) uses inference mode and repeats one batch.
We observed identical score hashes across the two Torch revisions at
both widths. Different worker allocations prevent attributing the time
difference to the code change alone. We cannot isolate the effect of the device from a comparison
between Google’s binding and the PyTorch implementation.

## Matched PyTorch runs

We repeated each comparison on a worker with two PyTorch CPU threads
and an NVIDIA L4. Each batch size had its own four-vCPU guest exposing
Intel family 6 model 85 and AVX512. We used the [same scorer](https://github.com/turian/torchzimtohrli/tree/7753aae5371bcc4b7bdc30fd0fdc1533cfe22ecb)
with PyTorch 2.14.1+cu130 on both devices. We ran CPU first, included
transfers of scores and any gradients, and averaged three successive
batches after warmup. We checked the input hashes against the
[recorded trials](https://github.com/turian/torchzimtohrli/issues/96#issuecomment-7732066590).
The eight-second inputs match the preceding study. The short windows
exercise backward with the grouping described below.

| Pairs | Samples per channel | Work | CPU seconds | L4 seconds |
| ---: | ---: | --- | ---: | ---: |
| 16 | 384,000 | Forward | 45.285 | 89.283 |
| 32 | 384,000 | Forward | 76.081 | 85.863 |
| 16 | 256 | Forward and backward | 0.142 | 0.200 |
| 32 | 256 | Forward and backward | 0.194 | 0.202 |
| 16 | 1,137 | Forward and backward | 1.259 | 2.416 |
| 32 | 1,137 | Forward and backward | 2.185 | 4.601 |

The L4 processed 2.98 audio seconds per wall second at 32 pairs. Sustaining
32 concurrent streams would require at least 32. The gap narrowed for forward scoring
and 256-sample training as we increased batch size. It widened at 1,137
samples. We measured no crossover in these eager runs. Each
device reproduced its own first call. CPU and CUDA score digests differed
on every batch, as did the gradient digests on the short windows. Hashes
alone give no numerical error bound. These runs tell us little about a
training loop that keeps all tensors on the GPU.

## Where does time go?

An [earlier stage profile](https://github.com/turian/torchzimtohrli/issues/23#issuecomment-7728642972)
of 14 stereo pairs measured 60.802 s for the filterbank and 19.011 s for
the resonator drive on an L4. Alignment took 0.761 s and NSIM took
0.085 s. Those last two stages were faster on the L4 than on the
two-thread Torch CPU run. We report separate medians from that study.
We removed the incidental `workers` field from stage records. The stage
probe runs in one process. In the Google stream results `workers` counts
scoring processes.

We update the filter state in order across 384,000 samples. The eager
loop dispatches several small tensor operations per step. Batching gives
the device more lanes per step. It leaves the dependency between successive
samples intact. [Moving fixed work outside the loop](https://github.com/turian/torchzimtohrli/issues/23#issuecomment-7732036198)
preserved the observed state and gradient words on our controls. A change
to the arithmetic order needs its own [drift checks](recurrence.md).

## Long recordings as overlapping segments

Can we train on a recording longer than the gradient limit? The
[segment average example](../examples/long_clips.py) scores overlapping
segments and accumulates their gradients one at a time. It is experimental,
lives outside the installed package and is not the whole-clip score.

We cut both signals at the same samples and leave the audio unmodified.
Segments start every `hop` samples, half a segment by default. We move the
last one back to end at the last sample, so only a recording shorter than
one segment gives a short segment. Periodic Hann windows at half overlap
sum to one wherever two regularly spaced segments cover a sample, but not
under the last segment once we have moved it. Each sample splits one
unit of weight between its covering segments in proportion to their windows,
which also settles both ends. A segment's weight is the sum of its shares.

Every segment restarts the auditory filters, finds its own two maxima for
scaling and starts a new alignment at `(0, 0)`. A delay that the whole-clip
alignment could follow may therefore count differently. The
[tests](../tests/test_long_clips.py) check the weights and compare the
accumulated gradient with one graph over all segments. We have not measured
rank agreement or bias against whole-clip scores on speech or music, so we
[keep that question open](https://github.com/turian/torchzimtohrli/issues/425).

## Backward on short windows

We limit derivatives that PyTorch records operation by operation to
`B * C * T <= 16,384` primal channel samples (`_MAX_RECORDED_LANE_SAMPLES` in
`src/torchzimtohrli/_inputs.py`). Ordinary gradients accept
[longer clips](#backward-on-long-clips). The example below and this table keep
the short groups. At 256 samples
per channel a stereo batch of 32 fits exactly. At 1,137 samples per channel we
can differentiate seven stereo pairs per call (`7 * 2 * 1,137 = 15,918`). The
final group can be smaller. We divide each group sum by the original `2 * B`,
so every pair and channel has the same weight. Splitting a batch across
examples cannot help a pair that alone exceeds the limit.

Because the filterbank emits `F = ceil(T / 564) = (T + 563) // 564` frames per
channel (`564` samples / `11.75 ms` per frame at 48 kHz), **autograd execution
does not imply multi-frame temporal DTW alignment**. When `F = 1` (`T <= 564`),
the greedy walk returns `[(0, 0)]` with zero alignment decisions. When `F = 2`
(`565 <= T <= 1,128`), border costs (`DBL_MAX` at `(1, 0)` and `(0, 1)`) force
the single step `(0, 0) -> (1, 1)` with no axial warping choice. Nontrivial
multi-frame DTW warping requires `F >= 3` (`T >= 1,129`, for example the
`1,137`-sample rows below).

| Layout | Batch `B` | Samples per channel `T` (maximum unless marked) | Duration at 48 kHz | Emitted frames `F = ceil(T / 564)` | Temporal DTW alignment behavior |
| --- | ---: | ---: | ---: | ---: | --- |
| Stereo (`C=2`) | 32 | 256 | 5.33 ms | 1 | Autograd executes; 0 DTW decisions (single frame) |
| Stereo (`C=2`) | 16 | 512 | 10.67 ms | 1 | Autograd executes; 0 DTW decisions (single frame; same `T=512` as `examples/train.py`) |
| Stereo (`C=2`) | 8 | 1,024 | 21.33 ms | 2 | 2 frames; border costs force `(0, 0) -> (1, 1)` (no axial warping) |
| Stereo (`C=2`) | 7 | 1,137 (benchmark) | 23.69 ms | 3 | Multi-frame DTW active. The maximum is 1,170 samples per channel. |
| Stereo (`C=2`) | 4 | 2,048 | 42.67 ms | 4 | Multi-frame DTW active |
| Stereo (`C=2`) | 2 | 4,096 | 85.33 ms | 8 | Multi-frame DTW active (matches `tests/test_gradient_direction.py`) |
| Stereo (`C=2`) | 1 | 8,192 | 170.67 ms | 15 | Maximum stereo window for recorded derivatives (multi-frame DTW active) |
| Mono (`C=1`) | 1 | 16,384 | 341.33 ms | 30 | Maximum mono window for recorded derivatives (multi-frame DTW active) |

| Pairs | Samples per channel | Mean forward s | Mean backward s | Mean total s | Earlier L4 peak allocation |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 256 | 0.087 | 0.127 | 0.216 | 17.0 MiB |
| 32 | 256 | 0.092 | 0.136 | 0.230 | 33.8 MiB |
| 16 | 1,137 | 1.093 | 1.636 | 2.751 | 33.7 MiB |
| 32 | 1,137 | 1.771 | 2.600 | 4.406 | 33.7 MiB |

We used the [earlier revision](https://github.com/turian/torchzimtohrli/tree/28d4adfa007c2724af8b46ee39d71267cd45f1c0) for these short windows on the L4.
These synchronized timings include the estimate-gradient copy back to the
host. Totals include group dispatch and concatenation. We check finite,
nonzero derivatives and replay. We evaluate [derivative accuracy](backward.md)
separately.

### Backward on long clips

How long a clip can we differentiate? For ordinary reverse mode we accept
`B * C * T <= 960,000` (`_MAX_GRAD_LANE_SAMPLES`), ten seconds of one stereo
pair. We compared the float32 gradient with binary64 central differences on the
same alignment path, for mono, stereo and eight channels at 16,384 samples and
at 1, 5 and 10 seconds. Along the gradient the largest relative error was 7.8e-6
on CPU and on an L4. We used noise, and noise under a varying delay of up to
40 ms so that the path warps. Dropping half of the gradient changed the result
by at least 25%. We have not repeated this on speech or music.

Tones and sweeps can be less exact. We chose 16 mostly tonal clips, six of them
sweeps, because their slopes looked wrong. On these the float32 gradient differed
from a float64 evaluation by 0.5% to 8% of its norm, though by at most 0.3% along
the gradient. The cause is rounding in the filterbank's forward states, not the
backward pass. Moving the input by one float32 rounding changed the float64
gradient by up to 7.5%.

We measured time and peak memory with PyTorch 2.14.1, on two cloud CPU cores
and on one L4. Memory is the rise above the process or the allocations before
the call. Each entry is one call.

| Channels | Seconds | CPU forward s | CPU backward s | CPU MiB | L4 forward ms | L4 backward ms | L4 MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 4.3 | 2.2 | 211 | 13 | 34 | 20 |
| 2 | 1 | 4.5 | 2.3 | 344 | 15 | 38 | 41 |
| 8 | 1 | 7.1 | 3.8 | 1,294 | 22 | 43 | 166 |
| 1 | 5 | 20.8 | 11.7 | 1,079 | 40 | 151 | 102 |
| 2 | 5 | 25.0 | 13.1 | 1,706 | 65 | 176 | 206 |
| 1 | 10 | 33.2 | 20.8 | 2,158 | 69 | 300 | 206 |
| 2 | 10 | 47.3 | 23.6 | 3,384 | 78 | 349 | 408 |

CPU memory sets the limit. The adjoint keeps two float32 values per band for
each sample of both inputs, so eight channels of ten seconds took 12.9 GiB. At the
limit, shapes from 64 clips of 15,000 samples to one stereo pair took 2.9 to
3.5 GiB. The
CUDA kernels replay one frame at a time and need far less.

Recorded derivatives keep the limit of 16,384. For one second of mono on CPU
reverse mode took 0.9 to 2.4 GiB, against 0.2 GiB with the adjoint. On the L4,
`create_graph=True` took 71 s and 433 MiB for that second, against 34 ms and 20 MiB.
Forward mode used little memory but took 51 s for 16,384 samples on either device.

From the checkout root we can import the example below. It is outside
the installed package. In [the training example](../examples/batched_backward.py) we instead keep
the results on the input device. We release the scorer graph after each
group, then propagate the assembled gradient through the shared model once.
The model graph remains live until this last step. We support first
derivatives of the predictions only. We zero parameter gradients before
a complete batch and update the model after it.

```python
from examples.batched_backward import backward_batch

for inputs, target in batches:
    optimizer.zero_grad()
    preds = model(inputs)
    scores = backward_batch(preds, target)
    optimizer.step()
```

For an offline example we save `preds` and `target` as two named arrays
in each NumPy archive and process one file at a time. From the development
checkout we run `uv run --locked python examples/batched_backward.py first.npz second.npz`.

## Reproduce the timings

We use a staged CUDA environment with the scorer installed. We run each
shape in a fresh interpreter. The 384,000-sample case measures inference.
The other two include gradient evaluation. Input generation precedes
timing. We use one stream of work on one GPU with no concurrent scorers.

```sh
for samples in 384000 256 1137; do
  for batch in 16 32; do
    uv run --locked --offline --no-sync python -I benchmarks/stream.py \
      --batch "$batch" --samples "$samples"
  done
done
```

We record the two excluded calls, all three timing records, input and
output hashes, and peak allocated and reserved device bytes. The
[run record](https://github.com/turian/torchzimtohrli/issues/96#issuecomment-7732066590) includes the driver, harness fingerprint, sampling
limits and the actual group sizes.


For a small CPU replay of the Torch path we add `--device cpu` and use
`--samples 256`. The report leaves GPU fields empty on CPU. A missing
runtime produces `BLOCKED` and exit 2. A scoring or validation exception
produces `FAIL` and exit 1. We retain unsuccessful runs separately.

We reproduce the Google runs after [staging the pinned extension](benchmark.md).
We set `NATIVE_DIR` to its directory and `GOOGLE_SHA256` to the independently
verified extension digest. We use a fresh Python process per configuration.

```sh
for batch in 16 32; do
  for workers in 1 4; do
    uv run --locked --offline --no-sync python -I benchmarks/google_stream.py \
      --batch "$batch" --workers "$workers" --native-dir "$NATIVE_DIR" \
      --google-sha256 "$GOOGLE_SHA256"
  done
done
```

We hash the Google binding's return values in pair and channel order as
little-endian binary64 (`scores_f64_sha256`) and again after rounding to
binary32 (`scores_f32_sha256`, also recorded as `scores_sha256`). Both
digests must repeat on the warm call. The published Google runs above
recorded only the binary32 digest. We cannot infer binary64 agreement
between their worker counts.

We record the harness hash, Python and NumPy versions, platform, CPU,
available affinity and numeric OpenMP, MKL and OpenBLAS thread settings.
We check the native files before allocating audio. A missing dependency
produces `BLOCKED` and exit 2. A rejected pin, invalid score or failed
replay produces `FAIL` and exit 1. Only `MEASURED` records include timings.

To exercise the four-process pool on short inputs we export `NATIVE_DIR`
and `GOOGLE_SHA256` and run the opt-in check on the staged worker.

```sh
TORCHZIMTOHRLI_GOOGLE_STREAM=1 uv run --locked --offline --no-sync \
  python -m pytest -q tests/test_google_stream.py -k staged_worker_pool
```
