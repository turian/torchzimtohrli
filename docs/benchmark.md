# Replaying a timing measurement

We time one implementation per process on a deterministic synthetic workload.
We use these timings only to diagnose execution costs. We reserve release
comparisons for the [frozen real recordings](https://github.com/turian/verifyzimtohrli/issues/6).
Each run writes one JSON record. We can examine the cost of a particular
forward call before the [native baselines](https://github.com/turian/torchzimtohrli/issues/15)
and [production trial](https://github.com/turian/torchzimtohrli/issues/11) are complete.
We have no measured speedup or recommended batch size.

## Match the inputs

We use 48 kHz audio with one or two channels and 1, 2, 8, 14, 16 or 32 pairs.
The default latency case has 512 samples. The checkpoint case has 384,000
samples per channel (eight seconds). With `--case checkpoint --channels 2`
we can use `--batch 16` or `--batch 32` for 32 or 64 channel pairs. One
complete batch covers 128 or 256 seconds of stereo programme. We time
repeated calls on the same inputs here and treat sustained throughput
on a stream of different batches as a separate measurement.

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

We leave cross-implementation agreement, the application worker, file
staging, compilation, backward and stage profiles unmeasured. We need the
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

We restore manifest order and write two raw distances per pair. The verifier
computes the channel RMS in binary64 and the absolute Spearman correlation
against the listening scores. We keep that statistic separate from timing
and numerical agreement with Google.

## Investigate a difference

We [profile the forward stages](stages.md) before selecting an optimization.
We compare [a compact alignment prototype](compact-alignment.md) on supplied
local costs and [replay filterbank coefficients](coefficient-replay.md)
on identical drive samples. Neither experiment changes public scoring.
