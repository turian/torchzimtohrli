# torchzimtohrli

We’re building a native PyTorch implementation of [Zimtohrli](https://arxiv.org/pdf/2509.26133), a
full-reference audio similarity metric. Given a reference recording and an
estimate, we want to compute the raw distance for each channel and score a
batch of clips in one call. A smaller distance means the metric considers the
signals more similar.

**Private development preview.** We have a [0.9.0 roadmap](https://github.com/turian/torchzimtohrli/issues/1)
and a [release checklist](https://github.com/turian/torchzimtohrli/milestone/1).
There is no installable scorer or measured speedup yet.

## What we plan to ship

| Part | Proposed 0.9.0 contract |
| --- | --- |
| Inputs | Reference first, then estimate. Matched 48 kHz mono or stereo, finite float32 samples in [−1, 1]. |
| Shapes | One signal as `[T]` or `[C, T]`. Equal-length batches as `[B, C, T]`. |
| Outputs | Raw distances for each channel, with explicit mean and RMS reductions. |
| Execution | Native CPU and CUDA batches with independent filter state and alignment paths. |
| Autograd | Local derivatives with respect to estimate samples where the selected branches remain stable. |

We start with [the audio-factors scoring interface](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/metric_environments/zimtohrli/README.md).
It uses two native builds. We’ll compare them separately before choosing the
default [numerical profile](https://github.com/turian/torchzimtohrli/issues/2).
The proposed target is the raw distance returned by
[Google’s pinned implementation](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L659-L670).

## Why batching takes care

Two eight-second clips can have the same sample count and different alignment
paths. A path may repeat a frame or stop at one edge of the cost matrix.
Treating padded path positions as observations changes the similarity statistic.
We’ll compare the paths and channel values before reducing the batch.

The first [benchmark](https://github.com/turian/torchzimtohrli/issues/15) uses
14 pairs of eight-second clips. We’ll report transfer costs, synchronized
runtime and peak memory alongside the independent numerical checks.

## How we’ll check a release

[verifyzimtohrli](https://github.com/turian/verifyzimtohrli) owns the independent
reference builds, fixtures and comparison policy. We’ll test the
[exact wheel](https://github.com/turian/verifyzimtohrli/issues/9) outside the
checkout. Ordinary scoring will need only the package and its runtime dependencies.

A numerical match applies to the tested inputs and environments. A gradient
check applies to the tested local branches. Neither establishes that optimizing
the score improves what listeners hear.

[Development guide](docs/omnibus.md) · [All issues](https://github.com/turian/torchzimtohrli/issues) · [Verification roadmap](https://github.com/turian/verifyzimtohrli/issues/1)

## License

Our original code uses [Apache-2.0](LICENSE). Vendored verification code retains
its own license. See [third-party notices](THIRD_PARTY_NOTICES.md).
