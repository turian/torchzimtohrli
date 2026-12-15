# Changelog

## 0.9.0 (unreleased)

We added forward scoring for aligned waveform pairs on CPU and CUDA.
Lower raw Zimtohrli distances mean closer signals. Independent
[wheel qualification](https://github.com/turian/verifyzimtohrli/issues/9)
and [publication](https://github.com/turian/torchzimtohrli/issues/12) remain pending.

### Scoring

- `zimtohrli(preds, target, fs=48000, backend="auto")` returns one distance
  per waveform. We align each channel independently, so `[B, C, T]` inputs
  give `[B, C]` scores. Swapping the operands can change the alignment.
- `Zimtohrli(fs=48000)` returns the current batch mean when called.
  Its `compute()` averages all waveforms seen since `reset()`.
- The [mono and stereo helpers](docs/api.md) take the reference first.
  `distance` and `distance_batch` default to `sample_rate=48000` and
  `reduction="mean"` across channels. Use `"rms"` for root mean square
  or `"none"` for individual scores.

### Inputs and limits

We require matching, nonempty, dense `float32` tensors on one device,
with time last and finite samples in [−1, 1] at 48 kHz. For 1–28 channel
pairs we allow up to 816,000 samples per channel (17 seconds). For 29–64
the limit is 384,000 (8 seconds). Each stereo example counts as two pairs.

The default selects [fused CUDA filters](docs/api.md#automatic-execution)
for compatible inference calls with at least 4,096 samples per channel.
Kernels compile on first use. CPU, shorter inputs and gradient tracking
use PyTorch operations. With reverse-mode gradients we limit each input
tensor to 16,384 samples in total and hold the selected alignment fixed.
