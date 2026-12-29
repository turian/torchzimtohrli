# torchzimtohrli

**torchzimtohrli implements the Zimtohrli full-reference psychoacoustic dissimilarity score in native PyTorch.**
For inputs shaped `[..., time]`, `zimtohrli(preds, target)` returns one lower-is-closer `float32` score per waveform pair, shaped `[...]` on the input device.
It supports GPU-accelerated batch scoring and experimental [backpropagation](#what-changes-for-training).
See the [0.9.10 hardware and dependency matrix](https://github.com/turian/torchzimtohrli/blob/main/docs/support-matrix.md)
for the tested CPU, CUDA and multi-GPU configurations.
[verifyzimtohrli](https://github.com/turian/verifyzimtohrli) tests the scorer and proves properties of a discrete alignment model in [Lean](https://github.com/turian/verifyzimtohrli/blob/main/docs/lean.md).

## The good, the bad and the ugly

We match Google's program, its limits included, and fix only plain faults such as crashes.

**Good**

- **It matches the original program.** On [210 ODAQ trials](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-8168888736)
  no channel score differed from Google's by more than 2⁻²⁴, on CPU or CUDA.
- **It scores batches on a GPU.** One L4 scored 32 stereo pairs [1.65 times as fast](#how-fast-is-scoring) as four CPU
  workers running Google's program. Small batches are faster on Google's CPU program.
- **It gives gradients** through ordinary PyTorch, up to ten seconds of one stereo pair.

**Bad**

- **The end of a recording can go unscored.** The alignment stops at the first end it reaches, so a small distance does
  not show that everything was compared. To notice, pass `return_alignment=True` and look for
  [time windows without steps](https://github.com/turian/torchzimtohrli/blob/main/docs/alignment.md#does-every-time-window-have-an-aligned-step).
- **Inaudible sound can count more than audible sound.** Added to silence, a constant offset or a 24 kHz tone scored
  [many times higher](#psychoacoustic-blind-spots-and-cross-corpus-summary) than a 6 dB change of a 1 kHz tone. Filter
  both signals first if such content should not count.
- **Level and argument order change the score.** One pair scored [17 times lower](#psychoacoustic-blind-spots-and-cross-corpus-summary)
  when we played it 36 dB quieter, and swapping the two arguments of another
  [changed 0.01363 to 0.00958](https://github.com/turian/torchzimtohrli/issues/180). Pass the estimate first, and
  compare scores only at one level.
- **An optimizer can be led away from the reference,** because a small step can change the alignment. Track a waveform
  or spectral error as well, and [do not train on this score alone](#training-gradient-hazards-do-not-optimize-standalone).

**Ugly: each of these can score 0, as if the recordings were identical**

- **Reversed polarity,** of a whole recording or of one stereo channel. Both
  [scored exactly 0](#psychoacoustic-blind-spots-and-cross-corpus-summary). To notice, check the sign of the correlation,
  or compare the mono mixes.
- **A sound that the alignment skips.** Removing a one-sample click at a quarter of full scale
  [scored exactly 0](https://github.com/turian/verifyzimtohrli/issues/187#issuecomment-7749223502). To notice, look at the
  alignment and at the mean squared difference of the samples.
- **Very quiet audio.** We took a one-second 440 Hz tone that already held some noise, and added more noise 20 dB below it.
  The pair scored 0.002042 with its peak at -9 dBFS, 0.000000 (six decimals) when we played both signals 72 dB quieter,
  and exactly 0 at 84 dB quieter. To notice, check the level of both signals. Raise both by the same gain if they are too
  quiet.
- **A very small change.** Turning a clip down by 0.1 dB can [round to 0](#training-gradient-hazards-do-not-optimize-standalone),
  as it did for a one-second tone. A score of 0 does not show that two files are equal. Compare the samples for that.

## Upgrading from 0.9.9

**Scores on a CPU are faster when nothing records a gradient.** Two loops over the samples now run in compiled C.
For one mono clip of 1 to 10 seconds we measured [23 to 38 times the speed](#cpu-scores-without-gradients) of 0.9.9's loops.

- **The scores do not change.** On the same machine they have the same bits as before. Names, argument order and
  defaults stay the same too.
- **It applies by default** on Linux (x86-64 and ARM), macOS (ARM) and Windows (x86-64). You need no compiler
  and no new dependency.
- **Gradients take as long as before.** They keep the PyTorch loops, as do
  [a few other calls](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md#automatic-execution). Call the scorer under
  `torch.no_grad()` or `torch.inference_mode()` if your inputs require gradients and you need only the score.
- **To keep the old loops,** pass `backend="torch"`.

## Upgrading from 0.9.7

CPU scores, names, argument order and defaults do not change. We skipped 0.9.8 so that
torchzimtohrli, verifyzimtohrli, torch2fmodel and verify2fmodel share one version.

- **Loading a metric in compiled code.** `load_state_dict()` of a `Zimtohrli` metric inside
  `torch.compile` now works on PyTorch 2.4 to 2.9. There it raised an internal
  compiler error on every PyTorch release we tried.
- **Metrics in `torch.func.functionalize`.** [Copies and state dictionaries](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md#recovering-the-running-mean)
  made there now hold the right totals. In 0.9.7 they held arbitrary ones, usually without
  an error. We refuse the copy of a subclass that replaces our state.
- **Constant scores in `torch.func` transforms.** Plain waveforms now
  [score inside `functionalize`](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md#automatic-execution) on CPU and CUDA, and
  inside `grad`, `jvp` and similar transforms on CUDA. In 0.9.7 most of these calls raised
  an error, and one in `functionalize` could end all CUDA work in the process.
- **CPU checkpoints.** On PyTorch 2.12 or later, most non-reentrant checkpoints use our
  faster gradient and accept 960,000 samples instead of 16,384. If the recomputation
  treats a score differently from the forward pass, we [raise a `CheckpointError`](https://github.com/turian/torchzimtohrli/blob/main/docs/filterbank.md#checkpoints)
  where PyTorch could return a wrong gradient.
- **Damaged states.** `load_state_dict()` and `merge_state()` now refuse a sum above 1 per
  example. No update can produce one.

## Upgrading from 0.9.6

Scores, names, argument order and defaults do not change.

- **Longer gradients.** Ordinary gradients accept up to 960,000 samples per input
  tensor, counted over batch, channels and time. That is ten seconds of one stereo
  pair. 0.9.6 stopped at 16,384. On CPU such a call can take
  [about 3.5 GiB of memory](https://github.com/turian/torchzimtohrli/blob/main/docs/streaming.md#backward-on-long-clips).
- **Some derivatives keep the limit of 16,384** and raise a `ValueError` that says
  why: `torch.func`, forward mode, `create_graph=True`, `save_on_cpu`,
  [a few CUDA cases](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md#errors-and-development-limits) and
  non-reentrant checkpoints. From 0.9.9, [most CPU checkpoints](https://github.com/turian/torchzimtohrli/blob/main/docs/filterbank.md#checkpoints)
  on PyTorch 2.12 or later accept 960,000.
- **Repeatable CUDA gradients.** Where [our CUDA kernels run](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md#automatic-execution),
  identical default calls now return the same bits. In 0.9.6 [they could differ](https://github.com/turian/torchzimtohrli/blob/main/docs/filterbank.md#cuda-backward)
  by about 5 × 10⁻⁷ of the largest gradient.

## Upgrading from 0.9.5

**0.9.6 corrects or refuses calls for which 0.9.5 could return a wrong result
without an error.** Names, argument order and defaults stay the same. We list
[the known cases](https://github.com/turian/torchzimtohrli/blob/main/docs/support-matrix.md#what-did-095-get-wrong).
These changes can affect existing code.

- `torch.jit.trace` of the scorer now raises an error.
- Before PyTorch 2.12, so does `torch.compile` around `torch.func.jacrev` or
  `torch.func.vjp` of the score.
- After a manual `sync()`, `compute()` no longer ends the sync. Call `unsync()`
  before `update()`, `forward()`, `merge_state()` or `load_state_dict()`, which
  now raise an error while the metric is synced.
- With `dist_sync_on_step=True`, once one rank rejects a batch and carries on,
  later steps and `compute()` raise an error on every rank.
- 0.9.5 and earlier cannot unpickle a metric that 0.9.6 pickled. State
  dictionaries still load.

## Upgrading from 0.9.4

[0.9.5](https://github.com/turian/torchzimtohrli/releases/tag/v0.9.5) keeps
the same public names, argument order and defaults as
[0.9.4](https://github.com/turian/torchzimtohrli/releases/tag/v0.9.4).
We keep `zimtohrli(preds, target)` and `Zimtohrli()(preds, target)`
estimate first. On Python 3.15 we now require Torch 2.15 or later for
[worker-thread scoring](https://github.com/turian/torchzimtohrli/pull/389).
We keep the Torch 2.4.0 floor on Python 3.11–3.14.

## Upgrading from 0.9.3

> **torchzimtohrli 0.9.4 removes `distance` and `distance_batch` from the
> top-level namespace.** Both took the reference first. Every remaining
> positional scoring call takes the degraded estimate first, so a call renamed
> without reordering silently scores the swapped pair.

On [one 5,640-sample pair](https://github.com/turian/torchzimtohrli/issues/180),
swapping the arguments changed Google's dissimilarity score from 0.01363 to
0.00958. We migrate each call in four steps.

1. **Roles.** We replace `distance(reference, estimate)` and
   `distance_batch(reference, estimate)` with
   `zimtohrli_details(reference=reference, degraded=estimate)` and read
   `.distance`. The positional equivalent is `zimtohrli(estimate, reference)`.
2. **Sample rate.** We rename `sample_rate=48_000` to `fs=48_000`.
3. **Channel pooling.** For `[C, T]` and batched `[B, C, T]` inputs, 0.9.3
   averaged the channels by default. We pass `channel_dim=-2` to keep
   that mean and add `channel_reduction="rms"` where the old call passed
   `reduction="rms"`. Where it passed `reduction="none"`, we omit `channel_dim`.
4. **Pin.** Until every call is migrated, we pin `torchzimtohrli==0.9.3`.

Importing a removed name raises `ImportError`, and the old `sample_rate` and
`reduction` keywords raise `TypeError`. A swapped positional order and a
missing `channel_dim` raise no error.

```python
import torch
from torchzimtohrli import zimtohrli, zimtohrli_details

t = torch.arange(192, dtype=torch.float32)
reference = (0.5 * torch.sin(2 * torch.pi * 440 * t / 48_000)).repeat(2, 1)  # stereo [2, T]
estimate = torch.stack((reference[0], 0.6 * reference[1].roll(23)))

# 0.9.3: distance(reference, estimate, sample_rate=48_000)
details = zimtohrli_details(reference=reference, degraded=estimate, fs=48_000, channel_dim=-2)
score = zimtohrli(estimate, reference, fs=48_000, channel_dim=-2)
assert score.shape == () and torch.equal(details.distance, score)

# 0.9.3: distance(reference, estimate, reduction="none")
per_channel = zimtohrli(estimate, reference, fs=48_000)
assert per_channel.shape == details.channel_distances.shape == (2,)
```

The [migration table](https://github.com/turian/torchzimtohrli/blob/main/COMPATIBILITY.md#upgrading-from-093-to-094)
maps the 0.9.3 call forms to their 0.9.4 replacements.

## What we plan to keep stable in 1.x

We propose to keep the [published 0.9.10 API](https://github.com/turian/torchzimtohrli/releases/tag/v0.9.10)
for scoring. The [compatibility policy](https://github.com/turian/torchzimtohrli/blob/main/COMPATIBILITY.md)
starts at 1.0.0. It covers documented top-level calls and result fields.
Internal modules can change in any release.

- We pass the **estimate first** to `zimtohrli(preds, target)` and the
  optional `Zimtohrli` metric. Both follow the [48 kHz tensor rules](#inputs-and-limits).
  We score each waveform independently unless we select a one- or two-channel
  axis. Then we pool dissimilarities by mean (default) or RMS.
- We use `zimtohrli_details(reference=target, degraded=preds)` for diagnostics.
  In the `ZimtohrliDetails` tuple, `distance` and `mos` have the score shape.
  `channel_distances` adds a final channel axis of length one when no axis
  was selected, or the selected channel count otherwise. All three tensors
  use `float32` on the input device. `sample_rate` is the integer 48,000.
  `zimtohrli_to_mos` maps scores to an approximate scale. We measure no
  listener ratings with this conversion.

From 0.9.6, we accept `return_alignment=True` in
`zimtohrli_details` and return `(details, alignment)` in one call.
This option is not yet part of the interface we plan to keep stable in 1.x.
We use `alignment.windows(16, clock="reference")` for reference-time
questions. We report `step_counts` and treat empty windows as missing.

> [!CAUTION]
> **[Training remains experimental](#what-changes-for-training).** Skipped samples and exactly
> silent estimates can give zero gradients. We limit ordinary gradient calls to 960,000
> samples per input across all channels and pairs.

## Background

[Zimtohrli](https://github.com/google/zimtohrli)
([Alakuijala et al., 2025](https://arxiv.org/abs/2509.26133v1);
[*JASA Express Letters* 6(10), 105205, Oct 2026](https://doi.org/10.1121/10.0046909))
computes a full-reference psychoacoustic dissimilarity score between two audio
recordings. Alakuijala et al. describe it as a psychoacoustic audio similarity
metric in the evaluation sense, while Google’s C++ and Python APIs
(`Zimtohrli::Distance` and `Pyohrli.distance`) name `1 - NSIM` as a distance to
mean lower-is-closer perceptual dissimilarity.

- Lower Zimtohrli perceptual dissimilarity scores indicate greater perceptual
  similarity.
- Zimtohrli aligns auditory representations of the two recordings in time.
  The [C++ scorer](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L659-L670)
  returns one minus their similarity.
- The pinned Google C++ revision `bca3c9cd`, which torchzimtohrli reproduces,
  departs from the cubic/saturation recurrence written in *JASA Express
  Letters* Eqs. 3–4. It applies two parallel 32-tap FIR filters. One feeds a
  linear second-order resonator. The other filter’s output bypasses the
  resonator and is added to the resonator output, and the sum drives the
  rotator bank. Nonlinearity enters downstream. We track the difference in
  [verifyzimtohrli#367](https://github.com/turian/verifyzimtohrli/issues/367).
- Across listening benchmarks in
  [Table 1 of the preprint](https://arxiv.org/pdf/2509.26133v1#page=4),
  Alakuijala et al. reported Spearman rank correlations between Zimtohrli
  similarity and listener ratings ranging from 0.70 on the 240-pair NISQA P501
  speech set (where ViSQOL speech scored 0.79) up to 0.94 on the 30-pair
  SQAM-POP-MUSIC set (raw Pearson correlation 0.95).

**However,** [Google’s official C++ reference implementation](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L498-L535)
offers neither GPU-accelerated batch scoring nor backpropagation in PyTorch.
We found no published formal verification of Google’s specification or reference code.

[verifyzimtohrli](https://github.com/turian/verifyzimtohrli) tests the published model and Google’s implementation, separating algorithmic pathologies from non-metric behavior documented as practitioner guardrails:

- **DTW algorithmic pathology:** Removing a single-sample pulse at 25% of full
  scale [gave a dissimilarity score of exactly zero](https://github.com/turian/verifyzimtohrli/issues/187#issuecomment-7749223502)
  because Google’s forward greedy walk stopped at the boundary and skipped the
  only frame that changed.
- **Non-metric behavior (practitioner guardrails):**
  Human auditory masking and perceptual thresholds do not generally require
  symmetry or the triangle inequality, so we make no claim that a perceptual
  model should be a metric. Our repository witnesses show concrete numerical
  failures of both axioms in Google’s scorer, for example from reference-first
  axial tie-breaking priority in alignment. Swapping two waveforms
  [changed Google’s dissimilarity score from 0.01363 to 0.00958](https://github.com/turian/torchzimtohrli/issues/180),
  and three waveforms
  [violated the triangle inequality](https://github.com/turian/verifyzimtohrli#the-triangle-inequality-fails-on-waveforms).
  We record these failures as guardrails for callers who assume metric axioms.

## Our contribution

On an NVIDIA L4, torchzimtohrli scored 32 generated eight-second stereo pairs
at [1.65× the throughput](#how-fast-is-scoring) of four CPU workers running
Google’s implementation. At smaller batches Google’s CPU scorer was faster.
A single Google CPU worker was 3.8× faster at batch size 1 (0.254 s vs.
0.967 s), and four CPU workers were faster at 14 and 16 pairs.

A [96-sample gradient check](https://github.com/turian/torchzimtohrli/blob/main/docs/backward.md)
passed on CPU and GPU with alignment fixed. Two longer checks remain
unresolved in float32.

In [verifyzimtohrli](https://github.com/turian/verifyzimtohrli) we
use [Lean proofs](https://github.com/turian/verifyzimtohrli/blob/main/docs/lean.md)
and executable tests to find discrepancies between the paper,
Google’s reference code, and downstream practitioner assumptions (such as
whether the dissimilarity score satisfies mathematical metric axioms).

For [the published 0.9.10 files](https://pypi.org/project/torchzimtohrli/0.9.10/#files),
we compared [210 ODAQ trials against Google’s reference](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-8168888736).
The largest absolute differences on CPU and CUDA were 2⁻²⁴ per channel and
3.09 × 10⁻⁸ for stereo RMS. We [reinstalled both files from PyPI](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-8170103936)
and ran the tensor and WAV examples. We report
[the paired verification results](https://github.com/turian/verifyzimtohrli/releases/tag/v0.9.10)
separately from the training limits below.

### Known limitations of torchzimtohrli

- **0.9.5 and earlier can return a wrong result without an error in some known cases.** They
  involve quiet impulses on CPU, manual metric syncs, mixed metric collections,
  one kind of second derivative and `torch.jit.trace`. With
  `dist_sync_on_step=True`, step means are also wrong after one rank rejects a
  batch and carries on. Before PyTorch 2.12, a compiled Jacobian can be zero. We list
  [each case and its status](https://github.com/turian/torchzimtohrli/blob/main/docs/support-matrix.md).
  0.9.6 and later correct or refuse them, apart from the gaps that the list names.
- **Rounding can change the alignment.** On [one 5,640-sample pair](https://github.com/turian/torchzimtohrli/issues/180),
  an earlier CPU build returned 0.00958 where Google returned 0.01363.
  Our regression checks Google’s scores and paths in both argument orders.
  See [how often rounding could change a path and how far the score moves](https://github.com/turian/torchzimtohrli/blob/main/docs/alignment.md).
- **Backpropagation is experimental and can produce misleading gradients.**
  In ordinary reverse mode we accept
  [at most 960,000 primal samples per input tensor](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md#errors-and-development-limits),
  or ten seconds of one stereo pair. Non-reentrant checkpoints, `torch.func`, forward mode and
  `create_graph=True` stop at 16,384. From 0.9.9, on PyTorch 2.12 or later,
  [most CPU checkpoints](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md#errors-and-development-limits)
  accept the full 960,000. Windows of up to 564 samples
  emit only a single frame with zero DTW decisions (see the
  [emitted-frames table](https://github.com/turian/torchzimtohrli/blob/main/docs/streaming.md#backward-on-short-windows)).
  Three active gradient pathologies—upward jumps on route flips, dead gradients
  on unvisited tails, and zero gradients at exact silence—make
  torchzimtohrli unsuitable as a standalone training loss. See
  [training gradient hazards](#training-gradient-hazards-do-not-optimize-standalone).
  [Two 1,137-sample gradient checks](https://github.com/turian/torchzimtohrli/issues/8#issuecomment-7730292674)
  remain unresolved in float32 on CPU and an L4. Binary64 differences on the same
  alignment path [agree with both gradients](https://github.com/turian/torchzimtohrli/blob/main/docs/backward.md).
- **Google’s CPU scorer can be faster.** For [one generated eight-second stereo pair](https://github.com/turian/torchzimtohrli/issues/11#issuecomment-7734305783),
  a single Google CPU worker was 3.8× faster at batch size 1 (0.254 s vs.
  0.967 s on our L4). Four CPU workers also beat the L4 at 14 and 16 pairs.
  The L4 was faster at 32.

## Score a batch

The functional API (`zimtohrli`, `zimtohrli_details`, `ZimtohrliDetails`, and
`zimtohrli_to_mos`) requires Python `>=3.11,<3.16`. We require Torch 2.4.0+
on Python 3.11–3.14 and Torch 2.15+ on Python 3.15 because earlier builds
can [crash in a worker thread](https://github.com/pytorch/pytorch/issues/200779).
On Python 3.15.2 we test a Torch worker and concurrent scoring with
Torch 2.15.0+cpu on Linux x86-64.
The stateful `Zimtohrli` class also needs TorchMetrics, which has been the
optional `metrics` extra since `0.9.1`. Install it with
`pip install "torchzimtohrli[metrics]"`. We import `Zimtohrli` lazily, so
accessing it without the extra raises `ModuleNotFoundError` naming
`torchzimtohrli[metrics]`. Without the extra,
`from torchzimtohrli import *`, `hasattr(torchzimtohrli, "Zimtohrli")` and
`inspect.getmembers(torchzimtohrli)` raise the same error, so we import the
functions by name. See
[the `0.9.3 → 0.9.4` migration guide](https://github.com/turian/torchzimtohrli/blob/main/COMPATIBILITY.md#upgrading-from-093-to-094).

We tested this locked CPU example with uv 0.13.10 on Linux x86-64 (Python
`>=3.12`). The lockfile also covers macOS arm64, and CI runs fast CPU smoke
checks on Linux x86-64 (Python 3.11 with Torch 2.4.0), macOS arm64, Windows
x86-64 and Linux arm64.

```sh
git clone https://github.com/turian/torchzimtohrli.git
cd torchzimtohrli
uv sync --locked --extra metrics
uv run --locked --no-sync python examples/tensors.py
```

The identical pair scored zero and the changed pair scored about 0.00151.
See [Python and Torch compatibility](https://github.com/turian/torchzimtohrli/blob/main/docs/packaging.md) and the
[PyTorch advisory](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83)
when choosing a runtime.

Every public positional scoring call takes the degraded estimate first and the
clean reference second, following the
[TorchMetrics Audio](https://lightning.ai/docs/torchmetrics/stable/audio/perceptual_evaluation_speech_quality)
**`(preds, target)`** convention. Time is on the last axis, and
`higher_is_better=False`. For DSP workflows that prefer explicit reference and
degraded labels, we provide the strictly keyword-only diagnostic helper
`zimtohrli_details(reference=..., degraded=...)`. It rejects positional
arguments with `TypeError`, so asymmetric inputs cannot be silently swapped. See
[COMPATIBILITY.md](https://github.com/turian/torchzimtohrli/blob/main/COMPATIBILITY.md)
for the `0.9.3 → 0.9.4` migration table and the SemVer policy we plan for `1.x`.

```python
import torch
from torchzimtohrli import Zimtohrli, zimtohrli, zimtohrli_details, zimtohrli_to_mos

t = torch.arange(192, dtype=torch.float32)  # 192 samples (1 frame) for a minimal smoke test; use > 564 samples (564 samples/frame) for multi-frame DTW
target = (0.5 * torch.sin(2 * torch.pi * 440 * t / 48_000)).repeat(2, 1)
preds = torch.stack((target[0], 0.6 * target[1].roll(23))).requires_grad_()

scores = zimtohrli(preds, target, fs=48_000)   # [2]
assert scores.shape == (2,) and torch.isfinite(scores).all()
scores[1].backward()                           # local to the selected path

details = zimtohrli_details(reference=target, degraded=preds.detach(), fs=48_000)
assert torch.equal(details.distance, scores.detach())
assert torch.equal(details.mos, zimtohrli_to_mos(scores.detach()))

metric = Zimtohrli(fs=48_000)
metric.update(preds[:1], target[:1])
metric.update(preds[1:], target[1:])
print(metric.compute())                        # average over both waveforms
metric.reset()
```

| Call | What we get |
| --- | --- |
| `zimtohrli(preds, target)` | A tensor shaped `[...]` for inputs shaped `[..., time]`. One waveform returns a scalar. Pass `channel_dim=-2` for `[B, 2, T]` stereo batches to return `[B]` (using `channel_reduction="mean"` or `"rms"`). |
| `zimtohrli_details(reference=..., degraded=...)` | Keyword-only helper returning `ZimtohrliDetails(distance, mos, channel_distances, sample_rate)`. Rejects positional arguments with `TypeError`. With `return_alignment=True` we also get the [per-channel alignment](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md). |
| `zimtohrli_to_mos(distance)` | Maps non-negative dissimilarity to Google's approximate 1–5 MOS scale (`cpp/zimt/mos.h`, pinned `bca3c9cd`). |
| `metric(preds, target)` | The current batch mean (`Zimtohrli` optional extra). The call also updates the running sum and count. |
| `metric.compute()` | The mean over all examples since reset, weighted by example count. With no observations it returns NaN. |

Runnable offline recipes live under `examples/`:
[examples/evaluate.py](https://github.com/turian/torchzimtohrli/blob/main/examples/evaluate.py)
(stereo mean/RMS evaluation and approximate MOS),
[examples/train.py](https://github.com/turian/torchzimtohrli/blob/main/examples/train.py)
(short-window differentiable waveform optimization), and
[examples/distributed_eval.py](https://github.com/turian/torchzimtohrli/blob/main/examples/distributed_eval.py)
(uneven-shard distributed `Zimtohrli` evaluation).

A batch with an invalid shape, dtype, device or sample value raises and leaves
the running mean, example count and successful update count unchanged, so we
can correct it and continue. When we need only the running mean, we call
`metric.update`, which skips the additional input validation that precedes the
TorchMetrics batch result.

For stereo batches shaped `[B, 2, T]`, `zimtohrli(preds, target)` returns
`[B, 2]` (each channel has its own alignment), whereas
`zimtohrli(preds, target, channel_dim=-2)` returns `[B]` pooled by
`channel_reduction="mean"` (default) or `channel_reduction="rms"` (Google CLI
and [ODAQ comparison](https://github.com/turian/verifyzimtohrli/blob/main/docs/odaq.md#what-we-measure)
convention). See [the API reference](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md)
for details.

## Inputs and limits

We require identical shapes, dense float32 samples in [−1, 1], one CPU or CUDA device,
48 kHz and nonempty axes. We reject nonfinite samples. We perform no
resampling, amplitude correction, padding to match lengths or downmixing.
Silence and short clips pass through the same filters as longer audio. A single
sample cannot reach the final accumulator in time to be distinguished from silence.

The development limits below apply per call and count channels across the batch.

| Samples per channel at 48 kHz | Channel pairs | Stereo pairs |
| --- | ---: | ---: |
| Up to 384,000 (8 s) | 64 | 32 |
| 384,001–816,000 (up to 17 s) | 28 | 14 |

For ordinary gradients we also require at most 960,000 samples per input tensor
across all pairs and channels. One stereo pair allows 480,000 per channel.
Derivatives that PyTorch records operation by operation stop at 16,384 in all.
For evaluation we detach both inputs before calling the metric.
See [validation and memory limits](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md#errors-and-development-limits).

Unlike the positional tensor calls, the WAV example takes the reference first.
We run `uv run --locked python examples/score_wav.py reference.wav prediction.wav`.
The [decoder](https://github.com/turian/torchzimtohrli/blob/main/examples/score_wav.py) divides signed counts by 32,768.
We can try the [tensor example](https://github.com/turian/torchzimtohrli/blob/main/examples/tensors.py) with `--device cuda`
in a CUDA-enabled installation. The locked Linux environment uses CPU Torch.
We move the metric to the input device with `metric.to(preds.device)`.

### Level calibration and sample rate

We require strictly 48 kHz waveforms and perform no internal resampling. We
also apply no internal SPL gain scaling. As in Google’s `Pyohrli` library,
`full_scale_sine_db = 78.3` is unused inside `LoudnessDb`. Google’s standalone
C++ `compare.cc` CLI instead defaults to 80 dB playback-level normalization.
`LoudnessDb` adds a fixed band-specific noise floor to each frame energy before
taking the logarithm, so scores remain sensitive to overall input level even
after pair energy rescaling. We avoid trailing zero-padding to match batch
lengths because it can change frame energies and alignment, and long shared
silent tails can dilute dissimilarity.

For 44.1 kHz audio we resample before scoring. [Our example](https://github.com/turian/torchzimtohrli/blob/main/examples/resample.py)
stacks the aligned prediction and target, applies one filter with one time
origin, keeps the leading axes and passes 48 kHz tensors through untouched.
It refuses integer samples, raises if filter overshoot leaves [−1, 1], and we decide on any clipping or
channel mixing ourselves. `fs` describes the samples we pass. Writing
`fs=48_000` over 44.1 kHz samples changes their time scale, and the scorer
cannot detect it from the tensor. A tiny nonzero distance says the pair
differs within the model. An exact zero does not show that the waveforms are
equal, as the next section explains.

### Quiet references and high frequencies

For full-rate subbands we keep the original 48 kHz clock and gain on both
sides. We pass a batch shaped `[bands, samples]` to
`zimtohrli_details(reference=ref, degraded=pred)` without a channel axis.
Each band gets its own distance. We apply no reference activity gate.
Neither the distance nor the MOS or channel fields measure audibility or
the fraction of a band represented by the model.

We [tested](https://github.com/turian/torchzimtohrli/issues/404) one-second
mono sines with peak amplitude `1e-6`. We added a sine of peak `0.5` at the
same frequency and phase. In [Google's pinned build](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94)
the distances in either direction were 0.01340944 at 1 kHz, 0.02804661 at
15 kHz and 0.01617378 at 23 kHz. Both self-comparisons gave zero at each
frequency. The highest [filter center](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h)
is 19,658.3 Hz. A center frequency gives no sharp cutoff. Even the 23 kHz
probe produced a response.

The filter responses, internal noise floor and alignment can leave little
or no distance for different inputs. We keep those scores and report an
aligned residual such as `(pred.double() - ref.double()).square().mean(-1)`
separately when the question is whether the waveform changed. We have no
validated frequency or energy threshold for marking a band unassessed.

### Standard batch length

We use **eight seconds at 48 kHz** for our checkpoint benchmark. That is
384,000 samples per channel. Our primary forward workload is 14 aligned
pairs, shaped `[14, 384000]` for mono or `[14, 2, 384000]` for stereo with
`zimtohrli(preds, target, channel_dim=-2)`.

We group shorter pairs by their actual sample count or score them separately.
We never append silence to reach eight seconds, for the padding reasons above.
For excerpts of longer recordings we choose the same start
sample on both sides. We report excerpt scores separately from whole
recordings. The gradient limit for one stereo pair is ten seconds.

## How fast is scoring?

For **32 eight-second stereo pairs**, the installed PyTorch wheel took
**1.312 s** on an NVIDIA L4. Four Google CPU workers took **2.163 s**
on the same host. A single Google CPU worker was 3.8× faster at batch size 1
(0.254 s vs. 0.967 s), and four Google CPU workers had the lower batch time at
14 and 16 pairs.

| Stereo pairs | Google CPU workers | Google CPU time | PyTorch L4 time | L4 audio seconds per second |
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

We give the commands for timing both scorers on one host in
[the paired timing guide](https://github.com/turian/torchzimtohrli/blob/main/docs/paired.md).
We track the [Google CPU timing baseline](https://github.com/turian/verifyzimtohrli/issues/92)
and the [measurements of each scoring stage](https://github.com/turian/torchzimtohrli/issues/23)
separately.

At our 14-pair checkpoint, batched PyTorch CUDA scoring on the L4 took 1.156 s
in one trial. Sequential batch-1 PyTorch CUDA calls on the same inputs took
13.965 s. This compares PyTorch CUDA batching with itself and says nothing
about Google’s CPU scorer. One trial on generated inputs gives an observed
speed ratio only. It does not show that we meet our 2× median target on real
recordings, which we have not measured. The table above is a separate,
three-batch average. We missed the
separate target of beating four Google CPU workers at this width. We also
report
[an earlier run and the timing procedure](https://github.com/turian/torchzimtohrli/blob/main/docs/streaming.md#automatic-cuda-forward-scoring).

We use the same call on CPU and CUDA. On supported CUDA installations
we compile the forward CUDA kernels on first use for at least 4,096 samples.
For ordinary gradients we use them from 256 samples. We keep the PyTorch
operations for smaller inputs and other derivatives. See [backend selection](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md#automatic-execution).

We keep [earlier eager timings](https://github.com/turian/torchzimtohrli/blob/main/docs/benchmark.md#measured-forward-times)
separate from the fused CUDA runs above.

### CPU scores without gradients

From 0.9.10 our two loops over the samples run in compiled C on a CPU. How much time does that save? We scored
the same generated noise with the C loops and with the PyTorch loops of earlier releases. All 12 cases agreed in every bit.

| Threads | Mono pairs | Length | PyTorch loops, ms | C loops, ms | Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 s | 1,479 | 39 | 37.6 |
| 1 | 1 | 5 s | 6,834 | 229 | 29.8 |
| 1 | 1 | 10 s | 14,276 | 435 | 32.8 |
| 1 | 16 | 1 s | 2,021 | 322 | 6.3 |
| 1 | 64 | 1 s | 3,535 | 1,067 | 3.3 |
| 1 | 64 | 5 s | 19,529 | 7,560 | 2.6 |
| 8 | 1 | 1 s | 1,467 | 45 | 32.6 |
| 8 | 1 | 5 s | 7,171 | 245 | 29.2 |
| 8 | 1 | 10 s | 14,640 | 648 | 22.6 |
| 8 | 16 | 1 s | 1,815 | 219 | 8.3 |
| 8 | 64 | 1 s | 3,182 | 675 | 4.7 |
| 8 | 64 | 5 s | 16,681 | 4,640 | 3.6 |

**MEASURED** on one rented machine with eight vCPUs (AMD EPYC Genoa), PyTorch 2.14.1 and `48 kHz` clips. We give the
[medians, ranges and script](https://github.com/turian/torchzimtohrli/issues/621#issuecomment-8165035647). The PyTorch loops spend most of
their time starting operations for every sample, so a single clip gains most. Batches gain less, because PyTorch
already handles many pairs in each operation.

### Speed and memory frontier

We also timed the historical `torchzimtohrli==0.9.2` release on `48 kHz` mono
input, before the [C loops](#cpu-scores-without-gradients), alongside pinned Google C++ `Pyohrli` (`bca3c9cd`, single-core Highway
dynamic SIMD and portable SSE2). We have not re-timed `0.9.3`, whose
exact-wheel qualification is recorded in
[verifyzimtohrli#9](https://github.com/turian/verifyzimtohrli/issues/9).
The runs used ephemeral Modal containers (`NVIDIA L4 sm_89`, `8` vCPU /
`16 GiB` RAM, `torch 2.16.0+cu132`). Each cell gives wall-clock latency,
throughput `RTF = B × D / wall_s` and reported GPU memory, all `MEASURED` in
[verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948).

| Implementation / device | `B=1, 1 s` | `B=1, 5 s` | `B=1, 10 s` | `B=64, 1 s` | `B=64, 5 s` | `B=64, 10 s` |
| --- | --- | --- | --- | --- | --- | --- |
| torchzimtohrli L4 CUDA (`cuda_fused`) | `55.8 ms` (`17.9x`, `2.6 MiB`) | `205.8 ms` (`24.3x`, `13.1 MiB`) | `396.6 ms` (`25.2x`, `26.3 MiB`) | **`73.2 ms` (`874.5x`, `165.7 MiB`)** | **`374.2 ms` (`855.2x`, `823.9 MiB`)** | `ValueError` (`>384k` samp/ch cap) |
| torchzimtohrli CPU (`8` threads) | `3,578 ms` (`0.28x`) | `18,168 ms` (`0.28x`) | `36,583 ms` (`0.27x`) | `6,818 ms` (`9.39x`) | `36,318 ms` (`8.81x`) | `ValueError` (`>384k` samp/ch cap) |
| torchzimtohrli CPU (`1` thread) | `3,537 ms` (`0.28x`) | `18,047 ms` (`0.28x`) | `36,160 ms` (`0.28x`) | — | — | — |
| C++ `Pyohrli` Highway SIMD (`1` thread) | `8.96 ms` (`111.6x`) | `55.3 ms` (`90.5x`) | `143.8 ms` (`69.6x`) | — | — | — |
| C++ `Pyohrli` SSE2 (`1` thread) | `24.5 ms` (`40.9x`) | `135.9 ms` (`36.8x`) | `293.2 ms` (`34.1x`) | — | — | — |

- **Batched GPU beats native single-core C++ by `~7.8–9.5×`:** `cuda_fused`
  peaks at `874.5x` RTF (`B = 64 × 1 s`, `165.7 MiB` GPU memory) and `855.2x`
  RTF (`B = 64 × 5 s`, `823.9 MiB` GPU memory). This `~855` ch-s/s mono 5 s
  frontier is ~2.2× the earlier 32 stereo 8 s pairs table (`195.1` stereo
  audio-s/s = `~390` ch-s/s). We attribute the gap to two differences. The 5 s
  alignment grid is shorter, and quadratic DTW cost scales with frame count
  squared (426 vs. 681 frames). The earlier run also included end-to-end host
  transfer and validation overhead on a 4-vCPU `torch 2.14.1+cu130` guest,
  where this run used the 8-vCPU `torch 2.16.0+cu132` Modal container.
- **Single-item GPU and PyTorch CPU trailed native C++ in 0.9.2:** unbatched `B = 1` L4
  CUDA (`17.9x–25.2x` RTF) is `2.8–6.2×` slower than native Highway C++
  (`69.6x–111.6x` RTF), and single-item PyTorch CPU (`0.28x` RTF) is `~326×`
  slower at `5 s` (`18,047 ms` vs. `55.3 ms`).
- **Operational caps (`OBSERVED`):** `check_extent` rejects `B = 32 × 10 s` and
  `B = 64 × 10 s` (more than `384,000` samples/ch above `28` channel pairs) and
  rejects `24` real stereo clips exceeding `17.0 s` (`816,000` samples/ch) in
  `ODAQ-Collection`. Forward+backward autograd on L4 CUDA at the maximum then allowed,
  `B = 1, T = 16,384` (`0.341 s`) takes `12,560 ms` (`0.027x` RTF, `49.7 MiB`
  GPU memory) because autograd fell back to un-fused PyTorch in that run. With
  the [gradient kernels](https://github.com/turian/torchzimtohrli/blob/main/docs/filterbank.md)
  the same shape now takes `46 ms` and `7 MiB`.

### First and later calls, with and without `torch.compile`

How long does the first call take, and does `torch.compile` change that? It compiles the code around our
scorer. The scorer itself always runs eagerly, so compiling makes the first call slower and leaves the later
calls about as fast as before. For the same estimate, our score and its gradient kept the same bits in every
row.

| Device | Clips | Call | First call | Later calls | First call, compiled loss | Same, second start | Later calls, compiled loss |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU, 1 thread | 1 × 1 s | Score | 42 ms | 40 ms | 14,907 ms | 2,178 ms | 40 ms |
| CPU, 1 thread | 1 × 1 s | Score and `backward()` | 3,252 ms | 3,126 ms | 19,546 ms | 5,617 ms | 3,465 ms |
| CPU, 8 threads | 1 × 1 s | Score | 58 ms | 49 ms | 14,631 ms | 2,326 ms | 51 ms |
| CPU, 8 threads | 1 × 1 s | Score and `backward()` | 3,227 ms | 3,030 ms | 18,551 ms | 5,537 ms | 3,351 ms |
| NVIDIA L4 | 1 × 1 s | Score | 881 ms | 13.6 ms | 8,894 ms | 6,571 ms | 14.5 ms |
| NVIDIA L4 | 1 × 1 s | Score and `backward()` | 1,125 ms | 50 ms | 8,958 ms | 6,776 ms | 53 ms |
| NVIDIA L4 | 8 × 5 s | Score | 716 ms | 107 ms | 5,464 ms | 4,400 ms | 107 ms |

**MEASURED** with `48 kHz` mono clips and PyTorch 2.14.1. The CPU rows come from one rented AMD EPYC (Genoa)
machine and include the C loops that 0.9.10 adds for scores without gradients. The NVIDIA L4 ran 0.9.9 in
Modal containers with four CPU threads. 0.9.10 does not change our CUDA kernels. Each row is one run. In
three earlier runs in other L4 containers, first calls took between about half and twice as long, not counting the
time to load the compiler. We have no `backward()` row for eight clips, because that batch exceeds our
[gradient limit](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md#errors-and-development-limits).

- **First call:** the first in a new process, without the time to import PyTorch and move the clips. On CUDA it
  includes building our kernels. With `torch.compile` it includes that call itself, which spent 1.3 to 3.7 s
  loading the compiler. The script drops one run before these, so PyTorch's files are already in memory. The
  first start on a fresh machine is slower.
- **Later calls:** the median of the next five.
- **Compiled loss:** a small function that changes the estimate and calls our scorer, passed to
  `torch.compile` with its default compiler. A larger model takes longer to compile.
- **Second start:** a new process that finds what PyTorch compiled and saved in the first one.

Passing the scorer itself to `torch.compile` compiles nothing, so its later calls took about as long as
without it. Its first call still waited for the compiler to load. On a CPU the default compiler needs `g++` and Python's header files (`python3-dev` on Debian).
`make compile-times` repeats the CPU rows. For the L4 rows we ran
[the same script](https://github.com/turian/torchzimtohrli/blob/d8215252826d081dabf264ce6ee9a899fc9972de/benchmarks/compile_times.py) with
`--device cuda --threads 4`, and `--batch 8 --seconds 5` for eight clips.

### What changes for training?

We parallelize the [filter states](https://github.com/turian/torchzimtohrli/blob/main/docs/recurrence.md) across channels and
pairs. Within each channel we preserve sample order. The CUDA forward
kernels keep only the running state. For ordinary CPU gradients we run a
[hand-derived adjoint](https://github.com/turian/torchzimtohrli/blob/main/docs/filterbank.md)
of both filters. On supported CUDA installations we run
[the same adjoint in two compiled kernels](https://github.com/turian/torchzimtohrli/blob/main/docs/filterbank.md)
from 256 samples. Other derivatives use the original differentiable
operations so PyTorch can retain the required intermediates.

For training we can [backpropagate through short windows](https://github.com/turian/torchzimtohrli/blob/main/docs/streaming.md#backward-on-short-windows).
We can also differentiate one stereo pair of up to ten seconds, under the
`B * C * T <= 960,000` primal-sample cap. Windows of `T <= 564` samples
emit only 1 frame (zero DTW alignment decisions),
and `T = 1,024` emits 2 frames with no axial warping choice. See the
[emitted-frames table](https://github.com/turian/torchzimtohrli/blob/main/docs/streaming.md#backward-on-short-windows)
and the [higher-order transform memory caveat](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md#errors-and-development-limits).

#### Training gradient hazards (do not optimize standalone)

> **Warning:** Differentiable `torchzimtohrli` is experimental. Pair it with
> complementary smooth losses, such as waveform L1/L2, multi-resolution STFT,
> and phase/spatial losses, and do not optimize it standalone. Pairing may not
> help: when we [optimized real recordings directly](https://github.com/turian/torchzimtohrli/issues/426),
> adding it to an STFT loss gave worse SNR and band error than the STFT loss alone, on
> average over mostly synthetic damage. In [a larger study](https://github.com/turian/torchzimtohrli/blob/f64866ea97ef90e7efebc46aac51130a22448380/experiments/real-audio/fsd50k.md)
> on 400 FSD50K recordings, adding it gained less than 0.3 dB SNR: -0.11 dB on all damage
> and +0.07 dB on MP3, AAC and Opus. Band error got worse, by 0.95 and 1.31 dB. We have not
> measured training benefit or conducted listener studies on models trained
> with torchzimtohrli.

Three active gradient pathologies inherited from Google’s pinned forward
profile are witnessed deterministically in
[tests/test_gradient_direction.py](https://github.com/turian/torchzimtohrli/blob/main/tests/test_gradient_direction.py):

- **Upward dissimilarity jumps on alignment route flips
  ([torchzimtohrli#216](https://github.com/turian/torchzimtohrli/issues/216)):**
  Autograd differentiates with the discrete DTW alignment route held fixed.
  Even small Adam-sized steps (`h = 1e-5` on the clipped-tone witness) can flip
  the forward route and raise dissimilarity sharply while the fixed-route
  gradient predicts strict descent.
- **Exact zero gradient on unmatched estimate tails
  ([torchzimtohrli#217](https://github.com/turian/torchzimtohrli/issues/217)):**
  Because Google’s forward greedy walk stops at the first boundary it reaches,
  when the estimate leads the reference, samples that feed only unvisited
  trailing estimate frames receive an exact zero derivative until a discrete
  decision (the global scaling peak or the alignment route) flips.
- **Zero loss, and in releases through 0.9.5 a dead gradient, near the reference
  ([torchzimtohrli#212](https://github.com/turian/torchzimtohrli/issues/212)):**
  Small degradations (such as a `0.1 dB` attenuation on our 4,096-sample
  witnesses) can round NSIM to `1.0` in `float32`, yielding dissimilarity
  `0.0`. Through 0.9.5 with PyTorch `2.14+`, the final `torch.clamp(0, 1)` then
  zeroed the whole gradient without a warning. Exact NSIM never exceeds 1, so
  later releases keep the clamped score and differentiate the unclamped
  similarity. With RMS channel pooling, a channel that scores exactly zero
  still gets a zero gradient.
- **Zero gradient at exact silence:** the filterbank squares the signal, so an
  estimate channel that is exactly silent is a stationary point with a zero
  first derivative. Gradient descent cannot leave it, so we start from a
  nonzero estimate.

## Psychoacoustic blind spots and cross-corpus summary

Across `69` deterministic `48 kHz` psychoacoustic probes, the historical
`torchzimtohrli==0.9.2` release on CPU matched pinned C++ `Pyohrli` `bca3c9cd` SSE2 to
`0.00e+00` on `65/69` probes (max `5.96e-08`, 1 ULP `f32`), and L4 CUDA
`cuda_fused` matched CPU to `0.00e+00` on all `69/69` probes. These results are
`MEASURED` on the `0.9.2` baseline in
[verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948).
The historical exact-wheel `0.9.3` qualification against ODAQ and synthetic controls is
recorded in [verifyzimtohrli#9](https://github.com/turian/verifyzimtohrli/issues/9),
and reference classifications live in
[verifyzimtohrli's reference ledger](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md).

On the 0.9.2 probes the scorer was strictly monotonic on AWGN SNR (`60 → 0 dB`), low-pass cutoff
(`16 → 3.5 kHz`) and hard clipping (`-9 → -18 dBFS`). It showed strong
simultaneous masking (`1.05 kHz` in-band `0.000004` vs. `4.0 kHz` out-of-band
`0.011692`) and caught silent-reference injection
`(0, x) → 0.050722`. Practitioners should account for four measured blind spots
and non-metric behaviors inherited from Google's scorer:

- **Polarity invariance and stereo mono-downmix cancellation:**
  `polarity_invert (x, -x)` and single-channel stereo polarity reversal
  `ref = [x, x]` vs. `est = [x, -x]` both score exactly `0.000000` per
  channel, mean-pooled and RMS-pooled, as
  [tests/test_stereo_nsim.py](https://github.com/turian/torchzimtohrli/blob/main/tests/test_stereo_nsim.py)
  checks. The linear front end is odd under negation, the filterbank squares
  band energies (erasing sign flips), and channels are scored independently.
  Consequently, `[x, -x]` scores zero dissimilarity against `[x, x]` even
  though its mono downmix (`est.mean(0)`) cancels completely to silence. For
  stereo codecs, neural audio enhancers, or source-separation models, pair
  torchzimtohrli with complementary phase-, coherence-, or mid/side spatial
  losses (or score mid/side channels explicitly).
- **Level and SPL dependence:** jointly scaling a fixed `20 dB SNR` pair from
  `-12 dBFS` down to `-48 dBFS` drops dissimilarity `17×` (`0.014614` at
  `-12 dBFS` → `0.007133` at `-36 dBFS` → `0.000872` at `-48 dBFS`) as energy
  sinks into the absolute loudness bias floor.
- **Non-monotonic pure-delay response near the `11.75 ms` stride:** a `240`-sample
  (`5.0 ms`) delay scores `0.000862`, whereas a `480`-sample (`10.0 ms`) delay
  drops `3.9×` to `0.000223`. Our untested hypothesis is that `480` samples
  aligns closer to one `564`-sample / `11.75 ms` Zimtohrli frame stride for DTW
  than `240` samples. We have not traced the alignment paths on these probes.
- **Triangle-inequality violations:** on `tri2_snr`,
  `d(x, 20 dB) + d(20 dB, 10 dB) = 0.018883 < d(x, 10 dB) = 0.023715` (`+25.6%`);
  on `tri3_gain`,
  `d(x, 0.9x) + d(0.9x, 0.5x) = 0.000346 < d(x, 0.5x) = 0.000414` (`+19.7%`).

We pin four further behaviors on supplied waveforms on CPU, in
`tests/test_blind_spots.py` in our [tests](https://github.com/turian/torchzimtohrli/tree/main/tests).
They follow from the pinned forward profile. We have not replayed these
waveforms through Google's scorer, and we have no listener ratings for them.

- **The walk can skip most of the reference:** the alignment walks forward
  and [stops at the first edge it reaches](https://github.com/turian/torchzimtohrli/blob/main/docs/alignment.md).
  An estimate that falls silent after its first six frames can reach its last
  frame while the walk is still at reference frame 5 of 20. A chord that
  fills reference frames 6–19 then never enters the similarity, and the score
  is below 1/50 of the score of that stretch alone. We cannot treat a small
  score as evidence that the estimate covers the reference.
- **The front end is far from flat:** its linear filter cuts 26.8 dB at
  1,078 Hz and 25.4 dB at 2,801 Hz, and boosts 15.4 dB at 13 kHz, 8.8 dB at
  22 kHz, 6.6 dB at 24 kHz and 2.2 dB at 0 Hz. Against silence, a constant
  offset of 0.5 or a 24 kHz alternation at 0.5, both outside human hearing,
  scores many times higher than a 6 dB gain change on a 1 kHz tone.
  Callers who want such content ignored must filter both signals themselves.
- **Descending the score can move a peak the wrong way:** the loudest cell
  sets the [pair scaling](https://github.com/turian/torchzimtohrli/blob/main/docs/perceptual.md).
  When one frame of a reference peaks at 1.0 and the estimate's at 0.85,
  seven steps of SGD on that frame's gain lower it to 0.60 and more than
  halve the score. The score at the matching gain of 1.0 is higher than at
  0.85, so the gradient follows the score.
- **A mixture can score further than its endpoint:** for
  `x = 0.5 sin(1 kHz) + 0.3 sin(3 kHz)` and `y` with the second term negated,
  the equal mixture of `x` and `y` scores more than 10 times as far from `x`
  as `y` does.

On open human-listening corpora (`MEASURED` in
[verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948)
and [verifyzimtohrli#368](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7835767822)):

- **Time-aligned speech codecs (`mcernak/EARS-EMO-OpenACE`, `N = 144`, strictly held-out):**
  ties torch2fmodel in global `|ρ|` (`0.7437` vs. `0.7437`; torchzimtohrli
  `95% CI [0.677, 0.802]`; paired `Δ|ρ| = -0.0001`, `95% CI [-0.070, +0.058]`),
  with P.1401 `r = 0.7949` (vs. `0.7929` for torch2fmodel), while torch2fmodel
  leads within-trial (`0.7889` vs. `0.7000`).
- **Simulated VoIP and packet-loss speech (`NISQA_TEST_FOR` & `NISQA_TEST_P501`, `N = 240` each, strictly held-out):**
  global `|ρ| = 0.6392` (`80/240` length-mismatched pairs) and `0.7007`
  (`96/240` length-mismatched pairs), outperforming torch2fmodel by `+0.306`
  and `+0.311` Spearman. This advantage is consistent with torchzimtohrli's
  smaller delay penalty in the delay probe above (whereas torch2fmodel, which
  scores on a 0–100 higher-is-better scale, drops to
  `74.30` and `60.98` at `240` and `480` samples), though the corpus comparison
  does not isolate timing jitter from length mismatches or other VoIP
  degradations.
- **Source separation (`SEBASS-DB`, overlap-marked global `|ρ|` point estimates; CIs `UNMEASURED`):**
  higher on `SAOC` (`0.8044` vs. `0.7838`) and `PEASS-DB` (`0.5202` vs.
  `0.4393`) and lower on `SASSEC` (`0.8797` vs. `0.8999`, exposed calibration
  corpus for torch2fmodel), `SiSEC08` (`0.8414` vs. `0.8737`), and `SiSEC18`
  (`0.6858` vs. `0.7957`). The historical 210-trial ODAQ baseline `|ρ| = 0.8369` is
  recorded in
  [verifyzimtohrli#368](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7835767822).
- **`UNMEASURED`:** `WASPAA 2025 Metrics Bake-Off` (Zenodo returned `HTTP 403`
  to Modal cloud egress), full four-cohort `ODAQ-Collection` statistics,
  temporal forward/backward masking offsets, resampler variance (`soxr` vs.
  `torchaudio` vs. `scipy`), and targeted 1-ULP DTW tie-break discontinuity
  audits.

## What we check

We target the [pinned Google dissimilarity scorer](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L659-L670) (`Zimtohrli::Distance`).
We track the [optional MSR Challenge profile](https://github.com/turian/torchzimtohrli/issues/29) separately. Our
[development guide](https://github.com/turian/torchzimtohrli/blob/main/docs/omnibus.md) links the filter, alignment,
[derivative checks](https://github.com/turian/torchzimtohrli/blob/main/docs/backward.md) and [installation checks](https://github.com/turian/torchzimtohrli/blob/main/docs/packaging.md).
We report [installed checks, CPU and A100 comparisons, and gradient limits](https://github.com/turian/verifyzimtohrli#what-we-have-tested)
in the companion verifier. We describe the [numerical budgets](https://github.com/turian/verifyzimtohrli/blob/main/docs/budgets.md)
and [release qualification](https://github.com/turian/torchzimtohrli/blob/main/docs/release.md).
Cross-corpus results above measure retrospective correlation on public corpora;
we have not measured training benefit or conducted new listener tests.

## Citation and license

We cite the [software](https://github.com/turian/torchzimtohrli/blob/main/CITATION.cff) separately from the
[Zimtohrli preprint](https://arxiv.org/abs/2509.26133v1),
[*JASA Express Letters* article](https://doi.org/10.1121/10.0046909) and
[Google reference](https://github.com/google/zimtohrli).
For an exact revision, run `uv run --script tools/citation.py --bibtex`
from the clean checkout used in the study.

<!-- citation:start -->
```bibtex
@software{turian_torchzimtohrli,
  author = {Turian, Joseph},
  title = {{torchzimtohrli}},
  version = {0.9.10},
  note = {Development snapshot},
  url = {https://github.com/turian/torchzimtohrli}
}
```
<!-- citation:end -->

We license our original code under [Apache-2.0](https://github.com/turian/torchzimtohrli/blob/main/LICENSE). See the
[third-party notices](https://github.com/turian/torchzimtohrli/blob/main/THIRD_PARTY_NOTICES.md).
