# Third-party notices

We license our original code under [Apache-2.0](LICENSE).

## Google Zimtohrli

Copyright 2025 The Zimtohrli Authors. All Rights Reserved.

We adapted the [Google Zimtohrli algorithms and parameter tables](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt)
from `zimtohrli.h` and `zimtohrli.cc` under the
[upstream Apache-2.0 license](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/LICENSE).
We translated the FIR filters, resonator, rotators, loudness and scaling,
alignment and similarity into batched PyTorch operations.
Our changes include explicit lane dimensions, a rolling cost grid and
masked path padding. We also adapted the FIR, resonator, rotator and
alignment-walk stages into forward CUDA kernels, and the resonator and rotator
loops into C for the CPU. We include no Google binary
or third-party recording.

## Interfaces and dependencies

We use the [TorchMetrics Audio interface](https://lightning.ai/docs/torchmetrics/stable/audio/perceptual_evaluation_speech_quality)
for functional and accumulated distances. We install
[PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) and
[TorchMetrics](https://github.com/Lightning-AI/torchmetrics/blob/v1.9.0/LICENSE)
separately under their own terms. The project license grants no additional
rights to third-party libraries, audio, datasets or reference artifacts.
