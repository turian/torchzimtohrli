# torchzimtohrli

We measure the raw [Zimtohrli](https://arxiv.org/abs/2509.26133v1) distance
between a predicted waveform and an aligned reference. **Lower means closer.**
Our native PyTorch implementation follows the
[TorchMetrics Audio interface](https://lightning.ai/docs/torchmetrics/stable/audio/perceptual_evaluation_speech_quality).
We pass predictions first and keep time on the last axis.

**Development preview.** We target
[0.9.0](https://github.com/turian/torchzimtohrli/milestone/1).
We have yet to qualify a wheel against the independent reference suite.
We make no speed, CUDA parity or listening-quality claim.

## Score a batch

From the checkout we use uv 0.13.10 and the committed lock. Our
[Python compatibility checks](docs/packaging.md) cover CPython 3.12–3.15
with Torch 2.14.1. We use the PyTorch CPU index on Linux for all four
versions and on macOS arm64 for CPython 3.15.
We run `uv sync --locked`, then `uv run --locked python examples/tensors.py`.
The example uses two short, signed 48 kHz waveforms. We can also install
the checkout with `uv pip install .` in a compatible environment.

```python
import torch
from torchzimtohrli import Zimtohrli
from torchzimtohrli.functional import zimtohrli

t = torch.arange(192, dtype=torch.float32)
target = (0.5 * torch.sin(2 * torch.pi * 440 * t / 48_000)).repeat(2, 1)
preds = torch.stack((target[0], 0.6 * target[1].roll(23))).requires_grad_()

distances = zimtohrli(preds, target, fs=48_000)  # [2]
distances[1].backward()                        # local to the selected path

metric = Zimtohrli(fs=48_000)
metric.update(preds[:1], target[:1])
metric.update(preds[1:], target[1:])
print(metric.compute())                        # average over both waveforms
metric.reset()
```

| Call | What we get |
| --- | --- |
| `zimtohrli(preds, target)` | A tensor shaped `[...]` for inputs shaped `[..., time]`. One waveform returns a scalar. |
| `metric(preds, target)` | The current batch mean. The call also updates the running sum and count. |
| `metric.compute()` | The mean over all waveforms since reset, weighted by waveform count. With no observations the mean is undefined. |

If we pass a batch with an invalid shape, dtype, device or sample value, we
can correct it and continue. The rejected batch leaves the running mean,
waveform count and successful update count unchanged. When we only need
the running mean, we use `metric.update` to avoid the additional input
validation before TorchMetrics computes a batch result.

For stereo batches shaped `[B, 2, T]` the function returns `[B, 2]`.
Each channel has its own alignment. We can take `distances.mean(-1)` for a
channel mean per example. The [explicit channel helpers](docs/api.md)
`distance(reference, estimate)` and `distance_batch(reference, estimate)`
use **reference first** for application compatibility and offer
`reduction="mean"`, `"rms"` or `"none"`.

### Standard batch length

We use **eight seconds at 48 kHz** for our checkpoint benchmark. That is
384,000 samples per channel. Our primary forward workload is 14 aligned
pairs, shaped `[14, 384000]` for mono or `[14, 2, 384000]` for stereo with
the functional API. The reference-first `distance_batch` always takes a
channel axis, including `[14, 1, 384000]` for mono.

We group shorter pairs by their actual sample count or score them separately.
We never append silence to reach eight seconds. Padding changes which frames
enter the alignment. For excerpts of longer recordings we choose the same
start sample on both sides. We report excerpt scores separately from whole
recordings. The current gradient limit is much shorter.

## Inputs and limits

We require identical shapes, dense float32 samples in [−1, 1], one device,
48 kHz and nonempty axes. We reject nonfinite samples. We perform no
resampling, amplitude correction, padding to match lengths or downmixing.
We treat silence and short clips through the same filters. A single sample
cannot affect the final accumulator in time to be distinguished from silence.
We allow up to 64 waveform pairs for eight seconds each. With up to 28
waveform pairs we allow 17 seconds (816,000 samples) so we can score
[whole ODAQ trials](docs/benchmark.md) in batches of up to 14 stereo pairs.
With gradients we cap the total at 16,384 samples per input tensor.
These provisional bounds do not guarantee a peak memory or latency.

The WAV example also takes the reference first. We run
`uv run --locked python examples/score_wav.py reference.wav prediction.wav`.
The [decoder](examples/score_wav.py) divides signed counts by 32,768.
We can try the [tensor example](examples/tensors.py) with `--device cuda`
in a CUDA-enabled installation. The locked Linux environment uses CPU Torch.
We move the metric to the input device with `metric.to(preds.device)`.

## What we check

We target the [pinned Google distance](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L659-L670).
We track the [optional MSR Challenge profile](https://github.com/turian/torchzimtohrli/issues/29) separately. Our
[development guide](docs/omnibus.md) links the filter, alignment,
[derivative checks](docs/backward.md) and [installation checks](docs/packaging.md).
The [independent suite](https://github.com/turian/verifyzimtohrli) owns
the fixtures and numerical policy. Our
[release checklist](https://github.com/turian/torchzimtohrli/issues/12)
requires the exact tested bytes, CPU and CUDA evidence, the real application
and measured performance. A local gradient or a smaller distance establishes
no improvement in listener preference.

## Citation and license

We cite the [software](CITATION.cff) separately from the
[Zimtohrli paper](https://arxiv.org/abs/2509.26133v1) and [Google reference](https://github.com/google/zimtohrli).
For an exact revision, run `uv run --script tools/citation.py --bibtex`
from the clean checkout used in the study.

<!-- citation:start -->
```bibtex
@software{turian_torchzimtohrli,
  author = {Turian, Joseph},
  title = {{torchzimtohrli}},
  version = {0.9.0},
  note = {Development snapshot},
  url = {https://github.com/turian/torchzimtohrli}
}
```
<!-- citation:end -->

We license our original code under [Apache-2.0](LICENSE). See the
[third-party notices](THIRD_PARTY_NOTICES.md).
