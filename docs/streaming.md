# Streams of complete stereo batches

We submit equal-length pairs through `zimtohrli(preds, target)`. The result
has shape `[B, 2]` for stereo input `[B, 2, T]`. Each call starts with
fresh auditory state. When a recording arrives in pieces we cannot score
each piece and average the distances. The drive uses lookahead. We carry
filter and overlap state across boundaries. Scaling and alignment depend on
the complete pair. We expose no incremental scorer for one unfinished recording.

## Eight-second forward throughput

We scored [the same input bytes](https://github.com/turian/torchzimtohrli/issues/96#issuecomment-7732066590)
on an NVIDIA L4 and a separate four-vCPU Linux worker. The Google columns
use the Python binding compiled with GCC 14.2 for the worker CPU
(Intel family 6 model 85, target `cascadelake`). The two L4 columns use
the [earlier implementation](https://github.com/turian/torchzimtohrli/tree/28d4adfa007c2724af8b46ee39d71267cd45f1c0)
and the [revised filter loop](https://github.com/turian/torchzimtohrli/tree/330cd7ac7021417561790fc7967b938ccdd2cff8).
All timings are mean wall seconds per batch.

| Stereo pairs | Google, 1 worker | Google, 4 workers | Earlier L4 | Revised L4 | Revised L4 pairs/s | Peak Torch allocation |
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

## Where does time go?

An [earlier stage profile](https://github.com/turian/torchzimtohrli/issues/23#issuecomment-7728642972)
of 14 stereo pairs measured 60.802 s for the filterbank and 19.011 s for
the resonator drive on an L4. Alignment took 0.761 s and NSIM took
0.085 s. Those last two stages were faster on the L4 than on the
two-thread Torch CPU run. We report separate medians from that study.

We update the filter state in order across 384,000 samples. The eager
loop dispatches several small tensor operations per step. Batching gives
the device more lanes per step. It leaves the dependency between successive
samples intact. [Moving fixed work outside the loop](https://github.com/turian/torchzimtohrli/issues/23#issuecomment-7732036198)
preserved the observed state and gradient words on our controls. A change
to the arithmetic order needs its own [drift checks](recurrence.md).

## Backward on short windows

We limit each autograd call to 16,384 channel samples. At 256 samples
per channel a batch of 32 fits exactly. At 1,137 samples per channel
we can differentiate seven stereo pairs per call. The final group can
be smaller. We divide each group sum by the original `2 * B`, so every
pair and channel has the same weight. An eight-second stereo pair alone
exceeds the cap. Splitting a batch across examples cannot solve that case.

| Pairs | Samples per channel | Mean forward s | Mean backward s | Mean total s | Peak allocated |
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
