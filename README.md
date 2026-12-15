# torchzimtohrli

We measure the raw [Zimtohrli](https://arxiv.org/abs/2509.26133v1) distance
between a predicted waveform and an aligned reference. **Lower means closer.**
Our PyTorch implementation follows the
[TorchMetrics Audio interface](https://lightning.ai/docs/torchmetrics/stable/audio/perceptual_evaluation_speech_quality).
We pass predictions first and keep time on the last axis.

**Development preview.** We target
[0.9.0](https://github.com/turian/torchzimtohrli/milestone/1).
We have yet to qualify a wheel against the independent reference suite.
Our timings describe specific runs. CUDA parity, production throughput
and listening quality remain open.

## Score a batch

From the checkout we use uv 0.13.10 and the committed lock. Our
[Python compatibility checks](docs/packaging.md) cover CPython 3.12–3.15
with a locked Torch 2.14.1 baseline and a separate Torch 2.15.0 CPU check
on CPython 3.13. We publish `torch>=2.14.1` and `torchmetrics>=1.9` so
downstream applications can choose newer releases. For new environments
we recommend a [patched Torch release](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83).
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

## How fast is scoring?

For **32 eight-second stereo pairs**, the installed PyTorch wheel took
**1.312 s** on an NVIDIA L4. Four Google CPU workers took **2.163 s**
on the same host. Google had the lower latency for one pair and the
lower batch time at 14 and 16 pairs.

| Stereo pairs | Google CPU workers | Google CPU | PyTorch L4 | L4 audio seconds per second |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0.254 s | 0.967 s | 8.3 |
| 14 | 4 | 1.047 s | 1.204 s | 93.0 |
| 16 | 4 | 1.086 s | 1.200 s | 106.7 |
| 32 | 4 | 2.163 s | 1.312 s | 195.1 |

We [timed the wheel built from merged source](https://github.com/turian/torchzimtohrli/issues/11#issuecomment-7734305783)
on a four-vCPU Intel guest (family 6, model 85). Each row averages three
disjoint batches after a first call and a replay. We include transfers,
validation, alignment and score retrieval. First CUDA calls took 1.66–1.81 s.
The largest channel gap from Google was 5.96 × 10⁻⁸. These generated
timing inputs give us no listening evidence.

At our 14-pair checkpoint, batching on the L4 took 1.156 s versus
13.965 s for sequential CUDA calls on the same inputs in one trial.
We exceeded our 2× batching target. We missed the separate target of
beating four Google workers at this width. We also report
[an earlier run and the timing procedure](docs/streaming.md#automatic-cuda-forward-scoring).

We use the same call on CPU and CUDA. On supported CUDA installations
we compile the forward filters on first use for at least 4,096 samples.
We keep the PyTorch operations for smaller inputs and when tracking
gradients. See [backend selection](docs/api.md#automatic-execution).

### Earlier eager implementation

For **14 eight-second stereo pairs**, the earlier eager PyTorch call on
an NVIDIA L4 took **85.279 s**. Google’s host-tuned C++ code through Python
took **3.645 s** with one CPU worker and **1.098 s** with four on the same
machine. In this batch CUDA took 23.4 and 77.7 times as long, respectively.

| 48 kHz workload | Google CPU, one worker | Google CPU, four workers | PyTorch L4 |
| --- | ---: | ---: | ---: |
| One 10 s mono pair | 0.166 s | — | 104.571 s |
| One 10 s stereo pair | 0.336 s | — | 106.778 s |
| 14 × 8 s stereo | 3.645 s | 1.098 s | 85.279 s |
| Batch audio seconds per wall second | 30.7 | 102.0 | 1.31 |

We use three warm wall-time measurements per cell, including transfers.
We check identical input bytes and count each stereo pair once. On the
batch, Google with `-march=native` and PyTorch on CUDA agreed exactly on
26 of 28 channel distances. The largest absolute difference was 5.96 × 10⁻⁸. These [diagnostic timings](docs/benchmark.md#measured-forward-times)
use deterministic inputs. We still need a qualified wheel and real recordings
for a production comparison. An [earlier stage profile](https://github.com/turian/torchzimtohrli/issues/23#issuecomment-7728642972)
identified the auditory filterbank and its drive as the largest GPU costs.
The earlier 53.778 s result below used another revision and worker.
We cannot attribute the difference to code changes alone.

**How this compares with published numbers.**
[Google’s README](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/README.md#L87)
reports about **70× real time** on one 2.5 GHz core. We measured **71.9×**
on one Xeon vCPU reporting 2.60 GHz and **108.1×** on one AMD EPYC 9V45
vCPU ([hosted run](https://github.com/turian/verifyzimtohrli/actions/runs/49516954797/job/152446001687))
with the portable build of [Google’s two-second C++ workload](https://github.com/turian/verifyzimtohrli/issues/92#issuecomment-7731459305).
[Table 2](https://arxiv.org/pdf/2509.26133#page=4) reports **1.01 s**
for ten seconds via Python on an Intel Core i9-9900K. Channel count,
compiler flags and timing boundaries are incomplete, so these published
figures provide context for our measurements.

### What changes for training?

We parallelize the [filter states](docs/recurrence.md) across channels and
pairs. Within each channel we preserve sample order. The CUDA forward
kernels keep only the running state. For derivatives we use the original
differentiable operations so PyTorch can retain the required intermediates.

For training we can [backpropagate through short windows](docs/streaming.md#backward-on-short-windows).
We cannot yet differentiate one eight-second stereo pair.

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
The [independent suite](https://github.com/turian/verifyzimtohrli) freezes
the reference inputs and numerical policy. Our [release procedure](docs/release.md)
explains our distribution checks and independent wheel qualification.
These development results cover Linux x86-64 CPU and one NVIDIA L4 with
float32 waveforms. Other GPUs, macOS/MPS and the release artifacts still
need qualification. Listener preference and training benefit remain unmeasured.

| What we tested | Environment and input | Result |
| --- | --- | --- |
| Shared CI, installed distributions ([3c48ca4](https://github.com/turian/torchzimtohrli/commit/3c48ca4f87ed31c445c1c904410a9df16bedab48)) | GitHub-hosted Ubuntu 24.04 x86-64, CPU Torch 2.14.1+cpu, TorchMetrics 1.9.0. Main exercised CPython 3.12.16, 3.13.18, 3.14.10 and 3.15.2. | The wheel and sdist each passed their offline API tests and tensor/WAV examples. CUDA tests skip on CPU-only CI. [CI matrix and commands](docs/packaging.md) · [Four-job run](https://github.com/turian/torchzimtohrli/actions/runs/49512410871) |
| CPU and CUDA forward diagnostics ([c0352c7](https://github.com/turian/torchzimtohrli/commit/c0352c77d8df137a0b6bd2b1a1403cd4f7ede963)) | Two CPU threads (CPU model unreported) and NVIDIA L4, capability 8.9, driver 620.70.06, CUDA 13.0, Torch 2.14.1+cu130. Synthetic float32 stereo batch at 48 kHz, shape `[14, 2, 384000]`. | All 28 channel paths agreed. Eighteen distances differed, with maximum absolute difference 2.98 × 10⁻⁷. [Device comparison](https://github.com/turian/torchzimtohrli/issues/22#issuecomment-7727599518) |
| Waveform backward ([5fd588f](https://github.com/turian/torchzimtohrli/commit/5fd588f44533256b16a28928c00f890d60b30374)) | Hosted CPU and NVIDIA L4, 48 kHz mono, 96 and 1,137 samples. L4 used CPython 3.13.18, Torch 2.14.1+cu130, CUDA 13.0 and driver 620.70.06. | The 96-sample sign direction passed on both. Both 1,137-sample directions remained unresolved on each device despite a decrease after one gradient step. [Directional checks](https://github.com/turian/torchzimtohrli/issues/8#issuecomment-7730292674) |
| Forward timing outside CI ([69fed12](https://github.com/turian/torchzimtohrli/commit/69fed12f8305b969c780a33f4e9ecc80a72881ea)) | NVIDIA L4, driver 620.73.04, CUDA 13.0, Torch 2.14.1+cu130, two CPU threads. Same batch shape, synthetic audio, transfers included. | Median 53.778 s over three timed calls (2.083 stereo audio seconds/s). Matched production speedup remains unmeasured. [Timing and memory](https://github.com/turian/torchzimtohrli/issues/11#issuecomment-7727561933) · [CPU and L4 stage timings](https://github.com/turian/torchzimtohrli/issues/23#issuecomment-7728642972) |
| ODAQ listening comparison ([ece9449](https://github.com/turian/torchzimtohrli/commit/ece944926a161d2cd4dab900d4e70b8ee0d942d8)) | Hosted CPU, 210 full-length stereo trials, 194 distinct decoded pairs, 22 distinct decoded references. | Torch and Google each scored all 210 trials. SciPy reproduced the Rust rank statistic for each. Torch–Google numerical agreement and unseen confirmation require separate checks. [Protocol and counts](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7726921328) |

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
