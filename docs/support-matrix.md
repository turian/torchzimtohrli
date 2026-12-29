# Where did we test torchzimtohrli 0.9.10?

**We compared scores on an AVX512 CPU with one thread per process and
on an A100-SXM4-40GB.** Only these two environments have the
[full 210-trial ODAQ comparison](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-8168888736)
for this release. On both, no stereo RMS score changed rank against Google, and no
tie appeared or split. The other devices have narrower checks, and most of the CUDA rows
come from 0.9.9, whose kernels 0.9.10 ships unchanged.

We used [verifyzimtohrli 0.9.10](https://github.com/turian/verifyzimtohrli/releases/tag/v0.9.10)
for the ODAQ comparison on [torchzimtohrli 0.9.10](https://github.com/turian/torchzimtohrli/releases/tag/v0.9.10).
We report the separate GPU audits below.
The wheel SHA-256 was `ddfa1795d84531a0887aa6d72ebb44aa0a369d5dfce6f0ebc6bc343328ccd9c5`.
The [0.9.9 results](https://github.com/turian/torchzimtohrli/blob/v0.9.10/docs/support-matrix.md) stay with the 0.9.10 tag.
The [published metadata](https://github.com/turian/torchzimtohrli/blob/v0.9.10/pyproject.toml)
allows Python `>=3.11,<3.16` and optional TorchMetrics ≥1.9. It requires
Torch ≥2.4.0 on Python 3.11–3.14 and Torch ≥2.15 on Python 3.15.
Torch wheel availability depends on the interpreter and platform.

**Python 3.15.** [PyTorch reports worker-thread crashes](https://github.com/pytorch/pytorch/issues/200779)
with Torch 2.14.1 on macOS and Windows. Since 0.9.5 the wheel
[requires Torch 2.15 or later there](https://github.com/turian/torchzimtohrli/pull/389).
Earlier releases accept the affected version.

## CPU

| Evidence | CPython | Torch | Result |
| --- | --- | --- | --- |
| [Retained wheel, ODAQ comparison](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-8168888736) | 3.13.18 | 2.14.1+cpu | One AVX512 thread per process. Two processes agreed exactly. |
| [Release commit, Ubuntu x86-64](https://github.com/turian/torchzimtohrli/actions/runs/52406772376) | 3.12.16, 3.13.18, 3.14.10 | 2.14.1+cpu | CPU suite and archive checks passed |
| Same run | 3.15.2 | 2.15.0+cpu | CPU suite and archive checks passed |
| [Release commit, macOS arm64, Windows x86-64 and Linux arm64](https://github.com/turian/torchzimtohrli/actions/runs/52406772195) | 3.13 | 2.14.1 | CPU smoke checks passed. We run them on every change to `main`. The same workflow checked Linux x86-64 with Python 3.11 and Torch 2.4.0. |
| [Both files from PyPI, Linux](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-8170103936) | 3.13.18 | 2.16.0+cpu | The tensor and WAV examples ran from the wheel and from the source archive. |
| [Retained wheel, clean Linux installs](https://modal.com/apps/turian/main/ap-8NUzhhr3ktEvwSwYRTY7Ho) | 3.13.18 and 3.11.18 | 2.14.1 and 2.4.0 | Both gave the same example scores. We tried 3.13.18 with and without TorchMetrics. |

The release commit rows used CI builds, and we published those files. From 0.9.10 one machine
cannot build them again, because each of the four systems compiles its own C file. We
[compared each compiled file with the one that its build job made](https://github.com/turian/torchzimtohrli/issues/25#issuecomment-8168326512)
and repeated the installation checks on a clean second machine.

**The compiled CPU loops.** The verifier found
[the same frame energies and scores in every bit](https://github.com/turian/torchzimtohrli/issues/25#issuecomment-8168326512)
from the C loops and the PyTorch loops of this wheel, on Linux x86-64. On macOS arm64, Windows x86-64 and Linux arm64
only our own CI compares the two.

A [search over 1,200 generated inputs](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-8168888736)
on an L4 compared 4,918 CPU and CUDA scores with Google's. The largest difference was 2.98 × 10⁻⁷.
It used the source files of this release. We did not repeat the
[weekly comparison](https://github.com/turian/torchzimtohrli/actions/runs/52247987782) of 573 inputs, which we ran on the
commit of 0.9.9.

## CUDA

We ran the ODAQ comparison with 0.9.10 on one A100, and part of the GPU test suite beside it. **The other rows are from 0.9.9.**
We did not repeat them, because [the kernels are the same files](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-8168888736).
Three Python files on the way to them changed. On a GPU only the A100 run, the L4 search above and a
[loader check on an L40S](https://modal.com/apps/turian/main/ap-QktyMjMyLeLAXl9WGOF7YF) with the 0.9.10 wheel cover those.

| Device | Evidence and limits |
| --- | --- |
| A100-SXM4-40GB | [Installed wheel, ODAQ comparison](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-8168888736), Python 3.12.3, Torch 2.14.1+cu130 (CUDA 13.0 build). Both ODAQ replays agreed exactly with each other. In the same run 231 GPU tests passed, 4 were skipped and none failed. |
| T4 (7.5), A100-SXM4-40GB (8.0), A10 (8.6), L40S (8.9), H200 (9.0), B200 (10.0), RTX PRO 6000 (12.0) | **0.9.9:** [seven installed wheel runs](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-8144551013) with Torch 2.16.0+cu132. The scoring, alignment and gradient kernels loaded and ran, and the quiet-band scores passed. The largest gradient error was 0.25 of what we allow, and 16 identical gradient calls returned the same bits on each GPU. A constant score inside `functionalize`, `grad`, `vjp`, `jvp`, `jacrev`, `jacfwd` and `hessian` equaled the score outside them. Parentheses give compute capability. We used NVIDIA driver 620.70.10. |
| The same seven | **0.9.9:** [the GPU test suite from source](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-8144551013) with Torch 2.14.1+cu130. Each GPU passed 302 tests and failed none. Each skipped four: three longer cases that we run on request, and one that needs a disassembler. |
| Two L40S GPUs | **0.9.9:** [the two-device run](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-8144551013) passed all 10 tests. |
| L4 | **0.9.9:** [the sanitizer audit](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-8144551013) passed all ten sections. |
| H200, driver 595.112.13 | **0.9.9:** [an older driver](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-8144551013), CUDA 13.2, with NVRTC 13.5 and Torch 2.15.0+cu132. The four native binaries loaded, and 138 tests passed. This driver cannot load PTX from that NVRTC, and we refused PTX. |

We last tested driver 580 [with 0.9.4](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7877733829).
We have no general minimum-driver result. We claim no training accuracy from
these gradient checks.

## What did 0.9.7 get wrong?

0.9.9 corrects these faults, and so does 0.9.10. Earlier releases can have them too. We know of no
wrong result in 0.9.9 that 0.9.10 corrects.

- **Copied metrics.** `copy.deepcopy(metric)`, `metric.clone()` and `metric.state_dict()` inside
  `torch.func.functionalize` [hold arbitrary totals](https://github.com/turian/torchzimtohrli/issues/575),
  usually without an error. Copy the metric outside it. 0.9.9 refuses the copy of
  [a subclass that replaces our state](api.md#recovering-the-running-mean).
- **Damaged states.** `load_state_dict()` and `merge_state()` [accept a state](https://github.com/turian/torchzimtohrli/issues/576)
  whose sum is above 1 per example, so the mean can exceed 1. No update produces one.
- **An extra score in a checkpoint's recomputation.** If a region runs a score only when PyTorch
  recomputes it, a gradient [can be silently wrong](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md#torchzimtohrli-accepts-an-extra-score-in-a-checkpoints-recomputation).
  We measured this on 0.9.6 and 0.9.7. 0.9.9 raises a `CheckpointError` on PyTorch 2.12 or later,
  in [most such programs but not all](filterbank.md#checkpoints).
- **Constant scores in `torch.func` transforms, CUDA.** Scoring plain waveforms inside `grad`, `jvp`
  and similar transforms [raises an error](https://github.com/turian/torchzimtohrli/issues/567). Inside `functionalize` it
  [ends all CUDA work in the process](https://github.com/turian/torchzimtohrli/issues/571). We measured both on 0.9.7.
- **Forward mode over a recorded backward pass, CPU.** `torch.func.jvp` over a backward pass with
  `create_graph=True` [raises an error](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md#torchzimtohrli-raises-when-forward-mode-runs-over-a-recorded-backward-pass)
  in 0.9.6 and 0.9.7.
- **Loading a metric in compiled code.** `load_state_dict()` inside `torch.compile`
  [raises an internal compiler error](https://github.com/turian/torchzimtohrli/pull/604) on PyTorch 2.4 to 2.9.

## What did 0.9.6 get wrong?

**Identical CUDA gradient calls could return different bits.** The alignment path can
visit one frame several times, and PyTorch added those visits in any order. On an L40S
and an A10G, [16 identical calls gave 16 different gradients](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md#torchzimtohrli-gives-identical-cuda-gradient-calls-different-bits).
In our own runs values differed by at most 5e-7 of the largest gradient. Scores repeated
exactly. We have not measured earlier releases. From 0.9.7,
[one more kernel adds the visits in path order](filterbank.md#cuda-backward).
In 0.9.6, call `torch.use_deterministic_algorithms(True)`. Derivatives that PyTorch
records operation by operation, such as those with `create_graph=True`, still need that call.

These gaps remain in 0.9.6 and later:

- With `channel_reduction="rms"`, a channel that scores exactly 0 gets a zero gradient.
- Before PyTorch 2.12, [one compiled gradient we cannot catch](api.md#automatic-execution)
  can still be zero.
- With `dist_sync_on_step=True`, a batch that one rank skips before `forward()`
  [can go unnoticed](api.md#mixed-precision-collections-and-distributed-training).
- After a `compute()` over several ranks, a second `compute()` with synchronization switched off
  still returns the mean over all ranks, unless new audio came in between. `main` [has the fix](https://github.com/turian/torchzimtohrli/pull/629),
  and 0.9.10 does not.

We list the known differences from Google [below](#how-do-scores-differ-from-google).

## What did 0.9.5 get wrong?

Later checks found cases in which 0.9.5 returns a wrong result without an error.
"Fixed" and "Refused" mean from 0.9.6. The
[paired ledger](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md#summary-of-findings)
holds the witnesses.

| Case | Observed | Status |
| --- | --- | --- |
| [Quiet impulses before a loud one, CPU](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md#equal-alignment-costs-rounded-differently-by-position) | Equal alignment costs rounded differently by position. With AVX2 or AVX-512, three constructed pairs took a path Google does not take. The largest score change was 0.00148, and one pair changed with its place in the batch. We have not measured CUDA. | [Fixed](https://github.com/turian/torchzimtohrli/pull/438) |
| [Metric read after a manual `sync()`, CPU](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md#torchzimtohrli-returns-a-cached-mean-after-a-manual-sync) | With `sync_on_compute=False`, `compute()` could return the mean from before the sync. An interrupted `reset()` or `unsync()` could leave mismatched totals. An `update()`, `merge_state()` or `load_state_dict()` between `sync()` and `unsync()` was lost. Default distributed use was right. | [Fixed](https://github.com/turian/torchzimtohrli/pull/450) |
| [Differently configured metrics in one `MetricCollection`, CPU](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md#torchzimtohrli-merges-differently-configured-metrics-in-one-collection) | A mono and a stereo metric could share one state, so the stereo metric returned the mono result. We measured this on 0.9.4 and found the same gap in the 0.9.5 source. | [Fixed](https://github.com/turian/torchzimtohrli/pull/450) |
| [Gradient of a very small degradation, PyTorch 2.14 and later](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md#a-small-degradation-gets-an-all-zero-gradient) | When the distance rounds to 0, the whole waveform gradient was 0. White noise that is 0.1 dB quieter than its reference does this. The score was right. We measured the published wheel on CPU. On a T4, 7 of 20 pairs had this fault in the code before the fix. | [Fixed](https://github.com/turian/torchzimtohrli/pull/531), except with `channel_reduction="rms"`. There, a channel that scores exactly 0 still gets a zero gradient, on every PyTorch version. |
| [Selective activation checkpointing around `Zimtohrli`, CPU](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md#torchzimtohrli-breaks-backward-under-a-selective-checkpoint-around-its-stateful-metric) | Depending on the checkpoint policy, `forward()` could return a wrong input gradient and wrong running totals, and `compute()` a wrong input gradient, without an error. Other combinations raised an error in backward. | [Fixed](https://github.com/turian/torchzimtohrli/pull/530) |
| [Second derivatives by `jvp` of `jvp`, CPU](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md#torchzimtohrli-loses-second-derivatives-of-forward-mode) | The Hessian was off by about 110% on our test signals. Scores and first derivatives were right. | [Fixed](https://github.com/turian/torchzimtohrli/pull/448) |
| [`torch.jit.trace` of the scorer, CPU](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md#torchjittrace-drops-torchzimtohrlis-input-checks) | A traced program scored NaN, infinite and out-of-range audio without an error. | [Refused](https://github.com/turian/torchzimtohrli/pull/498) |
| [One rank rejects a batch and carries on, `dist_sync_on_step=True`](https://github.com/turian/torch2fmodel/issues/592) | Its later steps pair with earlier steps on the other ranks, so step means are wrong. Measured with two CPU ranks. The default setting synchronizes only in `compute()`. From 0.9.6 every rank raises an error instead, but a batch skipped before `forward()` [can still go unnoticed](api.md#mixed-precision-collections-and-distributed-training). | [Fixed](https://github.com/turian/torchzimtohrli/pull/503) |
| [Compiled Jacobian before PyTorch 2.12, CPU](api.md#automatic-execution) | `torch.compile` of `torch.func.jacrev` over arithmetic after the score can return zeros, and so can later compiled Jacobians in that process. The fault is in PyTorch. | [Refused](https://github.com/turian/torchzimtohrli/pull/544), with [one case we cannot catch](api.md#automatic-execution) |

## How do scores differ from Google?

We know of these differences. 0.9.6 closed one of them.

- On one synthetic 15 kHz pair, CPU and CUDA scored exactly `2^-24` below Google
  [on all seven devices](https://github.com/turian/verifyzimtohrli/blob/main/docs/gpu-sweep.md#seven-device-rehearsal),
  measured on a rehearsal wheel of 0.9.5. We allow `2^-24` in this check and on
  ODAQ. We do not know the cause.
- On other generated pairs, CPU scores differ from Google's SSE2 build
  by up to 3.0 × 10⁻⁷ on an unchanged path, about five times that tolerance. On 1
  of 4,096 pairs constructed to tie, the path changed and the score moved by
  0.0008. We describe both in
  [the alignment guide](alignment.md#how-closely-do-we-match-google).
- Closed in 0.9.6: 0.9.5 adds squared frame differences in another order than
  Google, on CPU and CUDA. With that order, 71 supplied frame grids took another path on CPU, and
  scores moved by [up to 0.030](https://github.com/turian/verifyzimtohrli/blob/main/docs/reference-bugs.md#equal-alignment-costs-rounded-differently-by-position).
  We know of no waveform that does so for this reason.
  0.9.6 uses Google's order [on CPU](https://github.com/turian/torchzimtohrli/pull/444)
  and [on CUDA](https://github.com/turian/torchzimtohrli/pull/506).
- CUDA powers can differ from the CPU's in the last bit. One 9,024-sample waveform
  [took another path](https://github.com/turian/torchzimtohrli/issues/491) on an
  L4 for this reason. Its score did not change, but its estimate gradient differed
  from the CPU's by 1.0% in norm (cosine 0.99995). On the CPU's path the
  difference was 6e-7. T4, A10, A100 and L40S gave the same path as the L4.
  On supplied spectrograms made of repeated frames, such a tie can also
  [change the score](https://github.com/turian/torchzimtohrli/blob/main/docs/alignment.md), by up to 0.0089 in our search.

## What remains for 1.0?

We separate the [1.0 checks](https://github.com/turian/torchzimtohrli/issues/382)
from the [proposed expansion](https://github.com/turian/torchzimtohrli/issues/288).
No row above qualifies a new artifact.

1. **Before publication**, check the dependency limits in both archives.
   Repeat the minimum, Linux CPU and cross-platform installs, including
   a worker-thread operation and scoring on Python 3.15 with Torch ≥2.15.
   Repeat the paired comparisons and changed-input controls on the proposed
   wheel. For each claimed GPU, record the actual model, memory, compute
   capability, driver, Torch and NVRTC versions and executed backend.
   Report the [four CUDA checks](release.md#custom-cuda-verification-matrix)
   separately, including the older-driver controls and two-device isolation.
2. **After separately approved publication**, download both files from PyPI,
   match the reviewed digests and install the wheel in a clean environment.
   Repeat the dependency, tensor, WAV and optional metric checks. The
   [0.9.10 PyPI reinstall](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-8170103936)
   passed the dependency, tensor and WAV checks on Linux.
   Fresh PyPI GPU installs on T4, L40S, RTX PRO 6000 and H200 with driver
   580 remain proposed coverage.
