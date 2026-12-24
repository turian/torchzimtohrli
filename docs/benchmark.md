# Replaying a timing measurement

The harness times one implementation per process on a deterministic synthetic
workload and writes one JSON record per run. It lets us examine the cost of a
particular forward call before the
[native baselines](https://github.com/turian/torchzimtohrli/issues/15)
and [production trial](https://github.com/turian/torchzimtohrli/issues/11) are complete.
We use these timings only to diagnose execution costs. We have no qualified
production speedup or recommended batch size, and we reserve release
comparisons for the [frozen real recordings](https://github.com/turian/verifyzimtohrli/issues/6).

## Measured forward times

The PyTorch measurements below cover the earlier eager implementation. We report
[later fused CUDA timings](../README.md#how-fast-is-scoring) separately.
Another [eager run](https://github.com/turian/torchzimtohrli/issues/11#issuecomment-7727561933)
took 53.778 s for 14 eight-second stereo pairs on an L4. Both the revision
and the worker changed, so we cannot isolate the effect of the code change.

We ran [the package and harness at this revision](https://github.com/turian/torchzimtohrli/tree/5fd588f44533256b16a28928c00f890d60b30374)
with CPython 3.13.18, NumPy 2.5.5, Torch 2.14.1+cu130, TorchMetrics 1.9.0
and an NVIDIA L4. Each shape used its own Linux worker with four x86-64
virtual CPUs and 16 GiB of RAM. We measured Google and Torch on the same
worker for each row. The single-pair workers reported Intel family 6 model
85. GCC 14.2.0 selected `cascadelake`. The exposed clock snapshot was 2.20
GHz. We could not establish the physical model or sustained frequency.
The batch worker exposed no model name. We make no assumption that it
matched the other workers.

| Input | Google portable | Google host | Torch CUDA | Largest absolute difference, host vs CUDA |
| --- | ---: | ---: | ---: | ---: |
| One 10 s mono pair | 0.305 s | 0.166 s | 104.571 s | 5.96 × 10⁻⁸ |
| One 10 s stereo pair | 0.603 s | 0.336 s | 106.778 s | 5.96 × 10⁻⁸ |
| 14 × 8 s stereo, one CPU worker | 6.097 s | 3.645 s | 85.279 s | 5.96 × 10⁻⁸ |
| Same batch, four CPU workers | 1.887 s | 1.098 s | same run | 5.96 × 10⁻⁸ |

For each shape we use `--scope host --warmup 1 --repeats 3`. We report
medians. We use `--case stress --batch 1` with `--channels 1` or
`--channels 2` and `--case checkpoint --batch 14 --channels 2` for the
batch. We use `google --workers 1` or `google --workers 4` with the matching
extension pin, and `functional --device cuda`. OMP, MKL and OpenBLAS each
use one thread per CPU worker and two in the GPU process. We compile
[Google’s binding](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94)
with `-O3 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC` and either
`-march=x86-64` or `-march=native`. We retain the [batch observations](https://github.com/turian/torchzimtohrli/issues/89#issuecomment-7731459786)
and [single-pair observations](https://github.com/turian/torchzimtohrli/issues/89#issuecomment-7731569124). We exclude an earlier CUDA timeout
that produced no complete median.

We check the [CPU workload and hardware measurements](https://github.com/turian/verifyzimtohrli/issues/92#issuecomment-7731459305) separately.
The C++ loop times two analyses and distance on two-second mono tones,
with construction outside the timer. The [published README](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/README.md#L87)
does not identify the input behind its approximate 70× claim. We observed
71.9× on an Intel Xeon vCPU (family 6 model 106, 2.60 GHz snapshot) and [108.1× on an AMD
EPYC 9V45 vCPU](https://github.com/turian/verifyzimtohrli/actions/runs/49516954797/job/152446001687)
for the portable target. Each used a single logical CPU and 31 wall times.
The same two-second workload with host tuning on the two single-pair
workers above yielded 80.6× and 80.2× with one thread. The [paper](https://arxiv.org/pdf/2509.26133#page=4)
reports 1.01 s ± 11.1 ms for 10 s via Python on an i9-9900K. Its build,
channel count and recording are unknown. We do not normalize by GHz.

### Check a pair of reports

We run the following from the staged environment after saving each JSON
record from the same workload. We run once per CPU build and worker count.

```sh
uv run --locked --offline --no-sync python -I benchmarks/compare_timings.py google.json functional.json
```

We regenerate the input hashes and recompute medians, throughput and
per-channel differences. The output ratio divides Google’s median by
Torch’s median. A value below one means Google took less time. We reject
unequal inputs, mismatched timing boundaries, malformed samples and
inconsistent summaries. A matching report cannot authenticate the binaries
that generated it. We require the independent release checks separately.

## Match the inputs

We use 48 kHz audio with one or two channels and 1, 2, 8, 14, 16 or 32 pairs.
The default latency case has 512 samples. The checkpoint case has 384,000
samples per channel (eight seconds). With `--case checkpoint --channels 2`
we can use `--batch 16` or `--batch 32` for 32 or 64 channel pairs. One
complete batch covers 128 or 256 seconds of stereo programme. We time
repeated calls on the same inputs here and treat sustained throughput
on a stream of different batches as a [separate measurement](streaming.md).

The ten-second stress case exceeds the [forward limit](api.md) for more
than 28 channel pairs in one Torch call. We report those `functional` and
`batch` runs as blocked before allocating inputs. For example, 16 mono
pairs fit but 16 stereo pairs do not. The sequential and native callers
score one pair or channel at a time. We never shorten or split a requested
Torch batch to make it fit.

For recipe `zim-bench-v1`, we hash the ASCII string
`zim-bench-v1/{pair}/{channel}` with SHAKE256 using zero-based indices.
We decode the first 4T bytes as two consecutive arrays of T signed little-endian
16-bit words, *a* and *b*. The reference is *a* / 32768 and the estimate is
(6*a* + *b*) / 262144. Each pair has two SHA-256 digests over contiguous
little-endian binary32 arrays in channel-major order. Increasing the batch
size preserves earlier pairs. We compare shape, rate, order and both digests
before comparing observations.

On a prepared worker we run the locked project with the desired CPU thread
budget. We time the same eight-second stereo workload through all three APIs.
We call `zimtohrli(preds, target, fs=48000)` on `[B,T]` or `[B,2,T]` and
`distance_batch(reference, estimate, reduction="none")` on `[B,C,T]`.
We record the input hashes in reference–estimate order and compare raw
channel distances as `[B,C]`.

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
uv run --locked --offline python -I benchmarks/measure.py functional --case checkpoint --batch 14 --channels 2
uv run --locked --offline python -I benchmarks/measure.py sequential --case checkpoint --batch 14 --channels 2
uv run --locked --offline python -I benchmarks/measure.py batch --case checkpoint --batch 14 --channels 2
```

The locked Linux build uses CPU Torch. An authorized CUDA environment needs
its own pinned GPU build. With `--device cuda` we synchronize before and after
each timed call. The default `--scope host` includes input transfers and the
return to host memory. With `--scope resident` we transfer inputs during setup
and retrieve outputs after the timer. We use inference mode and retain channel
order in both scopes.

## Measure one native build

We stage the [reference environments](https://github.com/turian/verifyzimtohrli/issues/2)
separately. We use the wrapper digest from the [Google pin](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/pyohrli.py)
and the extension digest from the independent build receipt. For the
[challenge wheel](https://pypi.org/project/zimtohrli/0.2.1.post1/) we pin its
Linux CPython 3.13 x86-64 extension separately. We skip the unsafe native
call for challenge inputs shorter than eight allocated frames. The command
exits 2 and describes the missing observation.

We point `STAGE` at the verified directories and set `GOOGLE_SHA256` from the
sealed build receipt. Each directory contains a wrapper and its own
`_pyohrli` extension. We run one profile per fresh interpreter and use
`Pyohrli.distance` separately for each channel.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked --offline python -I benchmarks/measure.py google --case checkpoint --batch 14 --channels 2 \
    --native-dir "$STAGE/google_latest" --google-sha256 "$GOOGLE_SHA256" --workers 4
uv run --locked --offline python -I benchmarks/measure.py challenge --case checkpoint --batch 14 --channels 2 \
    --native-dir "$STAGE/challenge_era" --workers 1
```

We also run Google with one worker. Parallel samples include process-pool
data transfer. The first parallel call includes worker startup. The staging
timer covers input generation and hashing. Setup covers the scorer import
and preparation in the parent. We report the first call separately, discard
`--warmup` further calls and keep `--repeats` samples. Defaults are one and
five. We report the median, nearest-rank p95 and the duration of all reference
clips divided by median time. Stereo counts once per pair.

## Interpret the record

We reject nonfinite, incorrectly shaped or changed channel values, including
a swap hidden by a channel mean. An exact repeat tests consistency only. We
report failed observations with exit 1, missing implementations or unsupported
configurations with exit 2 and completed measurements with exit 0. Parent
peak RSS excludes parallel workers. When available, the cgroup peak covers
its lifetime, including cache and any other processes in that group. CUDA
allocator peaks cover the call series, including input transfers.

We leave release agreement, application timing, file staging, compilation
and backward unmeasured. We time [forward stages](stages.md) separately. We need the
independent numerical checks, hardware and memory limits, matched thread
budgets, a repeat policy and application replay before a production comparison.
The proposed 14-pair target is twice sequential Torch throughput on the same
device and a gain over matched parallel Google. Every individual record
keeps the speedup verdict blocked.

## Replay Google’s ODAQ listening-test pairs

We follow [Google’s ODAQ trial selection](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/go/bin/odaq/odaq.go)
using the [verifier’s private `odaq-v1-bsu` stage](https://github.com/turian/verifyzimtohrli/issues/6).
The full study includes noncommercial material. We use it only where all
source terms allow the intended use. We keep audio, ratings and private
outputs outside distributions and public logs. We supply the SHA-256 of
the frozen manifest independently and choose a new private output filename.
In the prepared environment we run the installed functional API offline.

```sh
uv run --locked --offline --no-sync python -I benchmarks/odaq.py \
    "$STAGE" "$MANIFEST_SHA256" "$OUTPUT" --device cpu
```

We verify 30 trials with seven distinct estimate IDs each, check the byte
length and SHA-256 of both channel-major float32 recordings, and pass each
complete 48 kHz estimate as `preds` and its reference as `target`. We group
only identical sample counts and score up to 14 stereo pairs per call.
We keep every full recording, including repeated references. The [forward
limit](api.md) for these 28 or fewer channel pairs is 816,000 samples per
channel (17 seconds). An unsupported duration, corrupt input or missing
device blocks the run without publishing a partial result. We reserve
aligned eight-second excerpts for timing and never assign them the
full-recording listener scores.

We restore manifest order and write two raw distances per pair. We record
the device type (`cpu` or `cuda`) after checking the input and output
devices in every batch. The [budget reader](https://github.com/turian/verifyzimtohrli/pull/142)
can then reject a mismatch with the selected policy. We still need
separate evidence of the installed wheel and hardware. The verifier
computes the channel RMS in binary64 and the absolute Spearman correlation
against the listening scores. We keep that statistic separate from timing
and numerical agreement with Google.

## Investigate a difference

We [profile the forward stages](stages.md) before selecting an optimization.
We compare [a compact alignment prototype](compact-alignment.md) on supplied
local costs and [replay filterbank coefficients](coefficient-replay.md)
on identical drive samples. Neither experiment changes public scoring.

## A compiled prototype of the CPU forward stages

We asked whether the CPU forward score can be faster than Google's C++ without
changing any bit of it. On CPU the package runs its two recurrences as Python
loops over samples, so one second of audio costs about 1.4 s of one core.
[`benchmarks/native_forward.py`](../benchmarks/native_forward.py) compiles the
FIR filters, resonator, rotator bank, alignment and NSIM prefix sums for the
host CPU. The other stages stay in PyTorch. It is a measurement tool and is not
part of the installed package.

Drives, energies, alignment paths and distances were bit-identical to the
package on generated inputs, with PyTorch's scalar, AVX2 and AVX-512 kernels.
[The test](../tests/test_native_forward.py) repeats this where a compiler is
available. PyTorch's vector kernels fuse the rotator's multiply and add, so the
prototype follows the kernel that PyTorch selects. It inherits the package's
differences from Google, which reached 6 × 10⁻⁸ on these inputs.

We built Google's `pyohrli` at
[`bca3c9cd`](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94)
with GCC 14.2 and Highway `7fff3c66` three ways. These were `-O3` with dynamic
dispatch, the same with the extra math flags of Google's CMake library target,
and the static SSE2 reference profile. Each time below is the fastest of nine
interleaved calls on generated mono noise on a Ryzen 9 7950X3D. The one-minute
load was 20 to 77 on 32 logical CPUs. "Google" is the faster of all three
builds. With two threads and eight pairs, Google ran in two processes.

| Threads | Pairs | Seconds | Prototype ms | Google ms | Prototype / Google |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 6.1 | 5.3 | 1.14 |
| 1 | 1 | 5 | 30.8 | 29.0 | 1.06 |
| 1 | 1 | 10 | 62.2 | 74.8 | 0.83 |
| 1 | 8 | 1 | 34.0 | 38.0 | 0.89 |
| 1 | 8 | 5 | 183.7 | 218.5 | 0.84 |
| 1 | 8 | 10 | 463.1 | 526.5 | 0.88 |
| 2 | 1 | 1 | 4.0 | 5.1 | 0.78 |
| 2 | 1 | 5 | 21.1 | 35.5 | 0.59 |
| 2 | 1 | 10 | 48.2 | 66.6 | 0.72 |
| 2 | 8 | 1 | 22.4 | 26.2 | 0.86 |
| 2 | 8 | 5 | 126.4 | 143.5 | 0.88 |
| 2 | 8 | 10 | 268.2 | 319.5 | 0.84 |

On one thread the prototype was still slower for one pair of one or five
seconds. Its two-thread gain for one pair comes from scoring the reference and
estimate in parallel, which Google's single call does not do. The machine was
shared, so we treat ratios within 0.2 of one as unresolved.

The installed package is unchanged. On one thread it took 200 to 260 times as
long as Google for one pair, and about 40 times as long for eight one-second
pairs. Shipping these kernels would need platform wheels or a compiler on the
user's machine. We have not measured compile time, peak memory, other CPUs,
Arm, recorded audio or stereo.
