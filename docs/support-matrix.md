# Where did we test torchzimtohrli 0.9.5?

**We compared scores on an AVX512 CPU with one thread per process and
on an A100-SXM4-40GB.** Only these two environments have the
[full 210-trial ODAQ comparison](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-7903882779)
for this release. All 21,945 pairwise comparisons of stereo RMS scores preserved ordering and ties
on both. The other devices have narrower checks.

We used [verifyzimtohrli 0.9.5](https://github.com/turian/verifyzimtohrli/releases/tag/v0.9.5)
for the ODAQ comparison on [torchzimtohrli 0.9.5](https://github.com/turian/torchzimtohrli/releases/tag/v0.9.5).
We report the separate GPU audits below.
The wheel SHA-256 was `1b4cc61865e5de65ea94fbb9e30bcd59b490b74d6fca450879c63e992a492645`.
The [published metadata](https://github.com/turian/torchzimtohrli/blob/v0.9.5/pyproject.toml)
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
| [Retained wheel, ODAQ comparison](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-7903882779) | 3.13.18 | 2.14.1+cpu | One AVX512 thread per process. Two processes agreed exactly. |
| [Retained wheel, Linux minimum versions](https://github.com/turian/torchzimtohrli/issues/25#issuecomment-7902636998) | 3.11.18 | 2.4.0 | The stereo WAV example gave the same channel distances as the default installation. |
| [Release commit, Ubuntu x86-64](https://github.com/turian/torchzimtohrli/actions/runs/50732458916) | 3.12.16, 3.13.18, 3.14.10 | 2.14.1+cpu | CPU suite and archive checks passed |
| Same run | 3.15.2 | 2.15.0+cpu | CPU suite and archive checks passed |
| [Release commit, macOS arm64, Windows x86-64 and Linux arm64](https://github.com/turian/torchzimtohrli/actions/runs/50732458903) | 3.13 | 2.14.1 | CPU smoke checks passed. The same workflow checked Linux x86-64 with Python 3.11 and Torch 2.4.0. |

The release commit rows used CI builds. An
[independent build on 3.13.18](https://github.com/turian/torchzimtohrli/issues/25#issuecomment-7902343577)
reproduced the hosted archives byte for byte, and we published those files.

## CUDA

| Device | Evidence and limits |
| --- | --- |
| A100-SXM4-40GB | [Installed wheel, ODAQ comparison](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-7903882779), Python 3.12.3, Torch 2.14.1+cu130 (CUDA 13.0 build). Both ODAQ replays agreed exactly with each other. |
| T4 (7.5), A100-SXM4-40GB (8.0), A10G (8.6), L40S (8.9), H200 (9.0), B200 (10.0), RTX PRO 6000 (12.0) | [Seven installed wheel runs](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7902514829) loaded both native binaries and passed four loader and fallback checks. CPU, eager, fused and automatic execution gave identical scores on 12 quiet-band comparisons. Parentheses give compute capability. We used NVIDIA driver 620.70.10. |
| Two L40S GPUs | [The two-device run](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7902514829) passed 62 tests, including device and stream checks. |
| L40S | [The audit](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7902514829) passed all ten sections. Four sanitizer tools each caught a planted fault and reported a clean workload. |
| H200, driver 595.112.13 | [Rebuilt source with the published wheel’s SHA-256](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7902514829), host CUDA 13.2 and NVRTC 13.5. Both native binaries loaded. Forced PTX failed and the package blocked the incompatible route before loading. All 60 tests passed. |

We last tested driver 580 [with 0.9.4](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7877733829)
and ran backward smoke checks on [eight GPUs with 0.9.4](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7877691449).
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
   [0.9.5 PyPI reinstall](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-7904095780)
   passed the dependency, tensor and WAV checks on Linux, before and after
   installing TorchMetrics.
   Fresh PyPI GPU installs on T4, L40S, RTX PRO 6000 and H200 with driver
   580 remain proposed coverage.
