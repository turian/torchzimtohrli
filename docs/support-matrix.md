# Where did we test torchzimtohrli 0.9.4?

**We compared scores on an AVX512 CPU with one thread per process and
on an A100-SXM4-40GB.** Only these two environments have the
[full 210-trial ODAQ comparison](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-7878203306)
for this release. All 21,945 pairwise comparisons of stereo RMS scores preserved ordering and ties
on both. The other devices have narrower checks.

We used [verifyzimtohrli 0.9.4](https://github.com/turian/verifyzimtohrli/releases/tag/v0.9.4)
for the ODAQ comparison on [torchzimtohrli 0.9.4](https://github.com/turian/torchzimtohrli/releases/tag/v0.9.4).
We report the separate GPU audits below.
The wheel SHA-256 was `3b2d98b407a057cbdade2dfde1fb3719484bd83d6afc34a3d22853cfa9d70cd1`.
The [published metadata](https://github.com/turian/torchzimtohrli/blob/v0.9.4/pyproject.toml)
allows Python `>=3.11,<3.16`, Torch ≥2.4.0 and optional TorchMetrics ≥1.9.
Torch wheel availability depends on the interpreter and platform.

**Python 3.15 warning.** Avoid Torch 2.14.1 on Python 3.15.
[PyTorch reports worker-thread crashes](https://github.com/pytorch/pytorch/issues/200779)
on macOS and Windows. Passing Linux CI on 3.15.2 with Torch 2.14.1+cpu
does not establish worker safety. We track the
[proposed 2.15 floor and worker test](https://github.com/turian/torchzimtohrli/pull/389)
separately from the published wheel.

## CPU

| Evidence | CPython | Torch | Result |
| --- | --- | --- | --- |
| [Retained wheel, Linux x86-64](https://github.com/turian/torchzimtohrli/issues/25#issuecomment-7877609677) | 3.13.18 | 2.14.1+cpu | Wheel and source installs passed API, metric and WAV tests with TorchMetrics 1.9.0. The ODAQ comparison used one AVX512 thread per process. |
| [Retained wheel, Linux minimum versions](https://github.com/turian/torchzimtohrli/issues/25#issuecomment-7878209836) | 3.11.18 | 2.4.0 | The stereo WAV example passed. |
| [Release commit, Ubuntu x86-64](https://github.com/turian/torchzimtohrli/actions/runs/50559321845) | 3.12.16, 3.13.18, 3.14.10, 3.15.2 | 2.14.1+cpu | CPU suite and archive checks passed |
| [Release commit, macOS arm64, Windows x86-64 and Linux arm64](https://github.com/turian/torchzimtohrli/actions/runs/50559321856) | 3.13 | 2.14.1 | CPU smoke checks passed. The same workflow checked Linux x86-64 with Python 3.11 and Torch 2.4.0. |

The last two rows used CI builds. Only the [3.13.18 build](https://github.com/turian/torchzimtohrli/issues/25#issuecomment-7877609677)
has a recorded byte comparison with the retained build.

## CUDA

| Device | Evidence and limits |
| --- | --- |
| A100-SXM4-40GB | [Installed wheel](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-7878203306), Python 3.12.3, Torch 2.14.1+cu130 (CUDA 13.0 build). We enabled deterministic algorithms, used IEEE matrix multiplication and convolution and disabled cuDNN benchmarking. Both ODAQ replays agreed exactly with each other. The installed suite passed 121 tests and skipped four. |
| T4 (7.5), A100-40GB (8.0), A10 (8.6), L4 and L40S (8.9), H200 (9.0), B200 (10.0), RTX PRO 6000 (12.0) | [Eight installed wheel runs](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7877691449) loaded native binaries, compared automatic and fused execution, checked eager and CPU results and exercised 192- and 4,800-sample backward passes. Parentheses give compute capability. The receipt identifies driver 620.70.10 on H200 only. |
| Two L40S GPUs | [Installed wheel](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7877733829) passed six device and stream audit groups and all six multi-GPU tests. |
| L4 | [Installed wheel](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7877733829) passed all ten audit sections. We detected the planted controls and observed clean workloads with four sanitizer tools. |
| H200, driver 580.196.11 | [Source with all eleven module hashes matched to the wheel](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7877733829), host CUDA 13.0 and NVRTC 13.2. Both native binaries loaded. Forced PTX failed and the package blocked the incompatible route before loading. All 49 tests passed. |

We have no general minimum-driver result. We leave unreported runtime
versions unknown and claim no training accuracy from the backward smoke
checks.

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
   [0.9.4 PyPI reinstall](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-7879848849)
   passed with Python 3.13.18, Torch 2.14.1+cpu and TorchMetrics 1.9.0.
   Fresh PyPI GPU installs on T4, L40S, RTX PRO 6000 and H200 with driver
   580 remain proposed coverage.
