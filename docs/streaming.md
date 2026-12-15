# Streams of complete stereo batches

We submit equal-length pairs through `zimtohrli(preds, target)`. The result
has shape `[B, 2]` for stereo input `[B, 2, T]`. Each call starts with
fresh auditory state. When a recording arrives in pieces we cannot score
each piece and average the distances. The drive uses lookahead, filter and
overlap state cross boundaries, and scaling and alignment depend on the
complete pair. We expose no incremental scorer for one unfinished recording.

## Eight-second forward throughput

On an NVIDIA L4 we measured these [development runs](https://github.com/turian/torchzimtohrli/issues/96#issuecomment-7732066590)
at [the measured revision](https://github.com/turian/torchzimtohrli/tree/28d4adfa007c2724af8b46ee39d71267cd45f1c0).
We timed three consecutive batches per row after a first call and an
identical warmup. We include host transfers and synchronization. We
count each pair once and divide total programme time by total wall time.
We did not measure decoding, queueing or overlapping host transfers.

| Stereo pairs | Wall seconds per batch | Pairs/s | Audio s/s | Peak Torch allocation |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 92.855 | 0.172 | 1.38 | 666 MiB |
| 32 | 101.244 | 0.316 | 2.53 | 1,318 MiB |

Both rows use different complete batches of the deterministic
[performance inputs](benchmark.md). These numbers describe a short
throughput test. Even 2.53 audio seconds per second cannot sustain
32 live sources in real time.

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

These synchronized timings include the estimate-gradient copy back to the
host. Totals include group dispatch and concatenation. We check finite,
nonzero derivatives and replay. We evaluate [derivative accuracy](backward.md)
separately.

In [the training example](../examples/batched_backward.py) we instead keep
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
