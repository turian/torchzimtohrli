# Preflight for the ODAQ listening study

This preflight checks the whole private ODAQ stage before the first forward
call, so a bad file, device or batch plan stops the run before it writes any
result. We keep the [independent regression controls](replay-controls.md)
outside the real listening trials.

We use [the verifier’s stage](https://github.com/turian/verifyzimtohrli/blob/4e921bd4a6b37671b20fc52cac9ddf9712dae309/docs/odaq.md)
and the [offline command](benchmark.md#replay-googles-odaq-listening-test-pairs).
We supply the frozen manifest SHA-256 independently. We keep recordings,
ratings and per-pair results outside the checkout and public logs. We
run the study only with explicit authorization for a use permitted by
all source terms, including the noncommercial restrictions. The terms are
stated on the [ODAQ release](https://zenodo.org/records/10405774) and the
[additional ratings release](https://zenodo.org/records/13377284).

Before the first forward call, we check the entire study.

1. We require an ordinary staging directory and regular files. We reject
   symbolic links at the stage, manifest and PCM file names. We check the
   manifest digest before parsing and reject duplicate JSON fields at
   every depth. Only validated lowercase SHA-256 digests determine PCM
   filenames. We use trial and file names solely as identifiers.
2. We require 30 trials, each with seven distinct non-reference IDs and
   one consistent reference digest and length. Each row must have a mean
   rating in [0, 100] and the [full 42 responses](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7726921328).
   We check these fields before scoring and exclude them from the tensors.
   We match the verifier's identifier rules. Any repeated PCM digest
   must declare the same length across trials and operand roles.
   The CLI and direct Python calls to `run` and `score` accept only the
   strings `"cpu"` and `"cuda"`. Before reading PCM we check the requested
   device and every planned batch against the installed scorer's input limits.
   We group complete 48 kHz stereo signals by exact sample count up to
   816,000 samples per channel. Each call has at most 14 pairs, or
   28 channels. We keep the final smaller batch at each length.
3. We check the length, SHA-256 and finite normalized samples of every
   distinct channel-major binary32 payload. We retain all 210 rows even
   if a supplied estimate has the same decoded bytes as its reference. Google’s
   [selection rule](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/go/bin/odaq/odaq.go#L153-L273)
   excludes the hidden reference by filename. We make no claim about
   how many supplied estimates are byte-identical without a private run.
4. We recheck the batch limits at the scoring entry point so direct
   calls have the same guard. We recheck each file as we fill
   a contiguous buffer for each operand in batch, channel and sample order.
   We wrap those buffers directly as CPU tensors. A changed file aborts
   the run. We write a fresh private result only after scoring all 210
   pairs, in manifest order, with two raw distances per row.
   If a batch returns scores on a different device from its inputs, we
   withhold both the scores and the optional resource report.
   The [comparison reader](https://github.com/turian/verifyzimtohrli/blob/01b214a57528dfe9cf2ae656e87743118d86e9ce/src/bin/odaq.rs#L143-L159)
   checks the recorded device against the selected budget.

Our [offline controls](../tests/test_odaq.py) include a corrupt estimate
unique to the final batch and a check that scoring never starts. We
also interleave 35 declarations per length, including 815,999 and
816,000 samples. Both allocate 1,447 frames. Each length still needs
separate calls of 14, 14 and seven whole pairs. We exercise this plan
without long recordings and require a rejected final call to block
before the first PCM read. These controls contribute no listening-study
evidence.

## Diagnose a private run

We require a little-endian POSIX worker with `O_NOFOLLOW`. We refuse a
stage we cannot open with these protections. A failed file check identifies
the manifest, the initial preflight or the batch recheck. For a PCM file we
report its operand and one-based row in the **original manifest**, even when
length grouping changes processing order. We keep paths, trial names, hashes,
ratings and distances out of diagnostics.

After preflight we show scoring progress on interactive standard error.
With redirected standard error we stay silent on success unless we add
`--progress` to log updates such as `ODAQ 105/210 [elapsed 08:32, ETA 08:48]`.
We update after each batch and estimate the time left from waveform
samples scored per second. Until the first batch finishes we show `--:--`.
Alignment cost grows quadratically with clip length, so the estimate can be
low when the remaining clips are longer. We have not measured how far. After a
failed progress write we discard further standard error output, continue
scoring and keep the exit status of the run.

Both measurement modes suppress progress, even with `--progress`.
To inspect elapsed time, we can add `--timings` to the same private replay.

```sh
uv run --locked --offline --no-sync python -I benchmarks/odaq.py \
  "$STAGE" "$MANIFEST_SHA256" "$OUTPUT" --timings
```

After the result file is complete, we write one JSON object to standard
error. All four durations are wall-clock nanoseconds.

| Field | Work measured |
| --- | --- |
| `preflight_ns` | Manifest checks, scorer import, device and batch checks, input reads, hashes and sample validation |
| `import_ns` | The part of preflight spent importing PyTorch and the scorer, near zero when already imported |
| `range_scan_ns` | The part of preflight spent checking finite samples and range, once per distinct payload |
| `forward_ns` | The sum of calls to the functional API including input validation, synchronized on CUDA |

We count the range scan inside preflight only once. Forward time excludes
file rechecks, transfers, imports and result writing. The first call
contributes to the sum. This diagnostic cannot establish throughput on the
eight-second checkpoint workload. Our synthetic tests at 29 and 64 lanes
exercise acceptance of 384,000 samples at the input gate only.

## Inspect whole-trial resource use

We can inspect `workload(inventory(stage, pin))` before reading the PCM.
This counts manifest declarations. For measurements we use the following
private CPU replay in a fresh process. We choose two different, unused
filenames in existing private directories outside the checkout.

```sh
umask 077
uv run --locked --offline --no-sync python -I benchmarks/odaq.py \
  "$STAGE" "$MANIFEST_SHA256" "$OUTPUT" --resource-report "$REPORT"
```

We check both final names with `lstat` before reading the manifest. We
reject existing entries, including dangling symbolic links, and require
both directories to accept a private temporary file. After scoring we link
the complete report first and the complete score file last. Neither link
replaces an existing entry. On a caught failure or interrupt we remove
links that still identify our temporary files. An interrupt returns exit
130. The two links are separate operations, so after a crash we require
both files and a successful exit before using either result.

We leave `SIGTERM` at its default action, so orderly termination by a
scheduler or `timeout` does not undo anything the way Ctrl-C does. The
process dies at once. Its private temporary files, named `tmp*`, stay in
the destination directories and can hold results. A signal between the
two links also leaves the report without the score file. We treat this
like a crash: we require both files and a successful exit, and we remove
the leftovers before a rerun. We have tested the symbolic link refusals
on Linux only.

The command stays silent on success.
We read the raw channel distances from `OUTPUT`. The separate `REPORT`
contains the three aggregate `timings` and the `resources` object below.
We keep both files private. We add `--timings` to the same command to
receive an identical copy of `REPORT`’s three aggregate durations on
standard error after both files are complete. The sum of the per-batch
`forward_ns` values must match the aggregate exactly.

We count distinct reference hashes, ordered pairs of PCM hashes and rows
with identical reference and estimate bytes. We still score every trial,
including repeated pairs, for 420 channel comparisons. We report each
forward call separately in execution order. For $L$ channel pairs of $T$
samples we need $8LT$ bytes for the two input tensors. With $F$ allocated
frames the [rolling alignment](../src/torchzimtohrli/_alignment.py)
evaluates $L(F-1)^2$ interior cells. We derive these examples for 14 stereo
pairs from the [frame calculation](../src/torchzimtohrli/_perceptual.py).

| Seconds | Samples per channel | Input bytes | Frames | Interior cells |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 384,000 | 86,016,000 | 681 | 12,947,200 |
| 17 | 816,000 | 182,784,000 | 1,447 | 58,545,648 |

These are shape calculations. We measure `forward_ns` per call and read
the process peak resident set in bytes immediately before and after the
call on Linux and macOS. These peaks include Python, imports, file loading
and prior batches. An unchanged peak can hide allocations below an earlier
high-water mark. These host counters give no GPU memory measurement. When
we record resources, each batch also includes `cuda_peak_allocated_bytes`
for PyTorch’s CUDA allocator peak including the resident input tensors
(`null` on CPU). We keep the whole-trial results separate from
[eight-second timings](benchmark.md) and
[independent CPU qualification](https://github.com/turian/torchzimtohrli/issues/21).

## Score in parts that run side by side

The CPU scorer steps through the samples one by one, in C where the wheel holds a file for the system and in Python
elsewhere. More threads hardly help. We can score different batches in different processes instead. The option
`--batches 2,5` scores only those batches of the plan, numbered from 1. The plan itself stays the
same: we group by exact length, with at most 14 pairs in a call. We still check the complete
manifest first. The scores of a part carry a `batches` field, so a reader of complete results
refuses them.

[`odaq_split.py`](../tools/verification/odaq_split.py) starts the parts, checks them and joins them.
It imports neither PyTorch nor the wheel. It writes two complete repeats, which must agree bit for bit:

```sh
export VIRTUAL_ENV ZIMT_WHEEL_SHA256
"$VIRTUAL_ENV/bin/python" -I -B tools/verification/odaq_split.py benchmarks/odaq.py \
  "$STAGE" "$MANIFEST_SHA256" "$NEW_DIRECTORY"
```

- **Every part is a fresh process with one thread.** It checks the installed wheel, scores its
  batches, and records the alignment paths and the peak scaling. No two parts share a process,
  and neither do the two repeats.
- **Joining refuses anything that is not exactly the plan.** We refuse a part that is missing,
  repeated, altered or left over from another run, and one that used another wheel, manifest, repeat,
  device or settings. We require every batch once, and 210 pairs and 420 channels in each repeat.
- **The joined files are the ones that a single process writes**, byte for byte: the scores, the
  installation receipt, the calls, the paths and the peak scaling. Readers therefore need no change.
- **We balance the parts by audio length**, because the time of a batch follows its samples per
  channel. The longest batch sets the shortest possible run. We use the fewest parts that reach the best
  balance, at most 16 for each repeat.
- **We count the CPUs and the memory that this process may use**, including the limits of its
  container (cgroup v1 or v2), and start no more processes than fit. We allow 2 GiB for each process.
  `--cpus` and `--parts` set the numbers by hand.
- **A failure leaves nothing behind.** The first failed part, SIGTERM or SIGHUP stops the other parts,
  and we delete the output directory that we made.

We split only CPU scoring. On a GPU the samples run in compiled kernels.
