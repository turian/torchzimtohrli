# Time Google CPU and default CUDA scoring together

We use [paired.py](../benchmarks/paired.py) to repeat the
[installed-wheel comparison](https://github.com/turian/torchzimtohrli/issues/11#issuecomment-7734305783)
on one host. We stage the [Google binding](benchmark.md#measure-one-native-build)
and its independently recorded extension digest, then install the wheel under
test in a prepared CUDA environment. We keep the wheel digest, source revision,
native compiler flags and hardware description with the results. The installed
package must resolve to the distribution's package directory.

We set `NATIVE_DIR` to the staged Google directory and `GOOGLE_SHA256` to the
receipt digest. We run each width in a fresh interpreter. We use `--no-sync`
to keep the staged CUDA installation.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for batch in 1 2 8 14 16 32
do
  uv run --locked --offline --no-sync python -I benchmarks/paired.py \
    --native-dir "$NATIVE_DIR" --google-sha256 "$GOOGLE_SHA256" \
    --batch "$batch" || exit $?
done
```

We generate four disjoint stereo batches at each width with
[`measure.inputs`](../benchmarks/measure.py). Each channel has 384,000 float32
samples at 48 kHz. Widths share prefixes. We copy into the same host buffers
and check the hashes before timing. We alternate which scorer runs first, call
by call, starting with Google, and record the order in each record. With five
calls the three new batches run Google first twice and CUDA first once, so the
order is not balanced. Google uses up to four workers, capped at the pair
count. Its interval includes pool dispatch,
collection and conversion to binary64. The first pool call includes startup.
We synchronize CUDA, start the clock, transfer both inputs, call
`zimtohrli(preds, target)` without gradients, return the channel scores to
the host and synchronize again. We observe actual automatic dispatch and
require fused CUDA for this comparison. We also record the grid shape of each
compiled alignment walk that launches, in `walk_launches`. An empty list means
the eager walk ran. First use includes any kernel compilation.

The first call and its warm replay score the same inputs. Google's scores must
repeat bit for bit and CUDA's within `1e-6 + 1e-5 × abs(first)`. We record the
largest CUDA difference in `warm_replay`. We have not run this version of the
script on a GPU.

Each JSON record separates the first call, its warm replay and three new
batches. We report the mean for comparison with earlier runs and divide
`8 × batch` by the median of the three new times for stereo audio seconds
per second. With three trials the nearest-rank p95 is simply the maximum.
We retain input and score digests, per-call peak CUDA allocation and the largest channel gap.
On the first new batch we check the reference-first batch API and, at width
14, time the same pairs sequentially on CUDA. These controls sit outside
the summary.

Every channel must be finite and within `1e-6 + 1e-5 × abs(Google)` of the
unrounded Google result. We check the extra CUDA calls against the functional
call using the same tolerances. A failed check exits 1. A missing prerequisite
exits 2. Only a complete run emits timings. These generated inputs measure
forward execution. We draw no production speed conclusion from them. For 0.9.0 we use
[all 210 full-length ODAQ trials](odaq.md) separately, preserving repeats.
We defer independent holdout confirmation and accelerated backward.
