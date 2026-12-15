# Preflight for the ODAQ listening study

We use [the verifier’s stage](https://github.com/turian/verifyzimtohrli/blob/4e921bd4a6b37671b20fc52cac9ddf9712dae309/docs/odaq.md)
and the [offline command](benchmark.md#replay-googles-odaq-listening-test-pairs).
We supply the frozen manifest SHA-256 independently. We keep recordings,
ratings and per-pair results outside the checkout and public logs. We
run the study only for a use permitted by the source terms.

Before the first forward call, we check the entire study.

1. We require an ordinary staging directory and regular files. We reject
   symbolic links at the stage, manifest and PCM file names. We check the
   manifest digest before parsing and reject duplicate JSON fields at
   every depth. Only validated lowercase SHA-256 digests determine PCM
   filenames. We use trial and file names solely as identifiers.
2. We require 30 trials, each with seven distinct non-reference IDs and
   one consistent reference digest and length. We match the verifier's
   identifier rules. We group complete 48 kHz stereo signals by exact
   sample count. We check the 816,000-sample limit before reading the
   recordings. Each call has at most 14 pairs, or 28 channels.
3. We check the length, SHA-256 and finite normalized samples of every
   distinct channel-major binary32 payload. A repeated digest must have
   the same length. We retain all 210 rows even if a provider-supplied
   estimate has the same decoded bytes as its reference. Google’s
   [selection rule](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/go/bin/odaq/odaq.go#L153-L273)
   excludes the hidden reference by filename. We make no claim about
   how many supplied estimates are byte-identical without a private run.
4. We check the actual bytes again when loading each batch. A changed file
   aborts the run. We write a fresh private result only after scoring all
   210 pairs, in manifest order, with two raw distances per row.

Our [offline controls](../tests/test_odaq.py) include a corrupt estimate
unique to the final batch and a check that scoring never starts. These
controls test input handling. They contribute no listening-study evidence.

## Diagnose a private run

We require a little-endian POSIX worker with `O_NOFOLLOW`. We refuse a
stage we cannot open with these protections. A failed file check identifies
the manifest, the initial preflight or the batch recheck. For a PCM file we
report its operand and one-based row in the **original manifest**, even when
length grouping changes processing order. We keep paths, trial names, hashes,
ratings and distances out of diagnostics.

The three-argument command remains silent on success. To inspect elapsed
time, we can add `--timings` to the same private replay.

```sh
uv run --locked --offline --no-sync python -I benchmarks/odaq.py \
  "$STAGE" "$MANIFEST_SHA256" "$OUTPUT" --timings
```

After the result file is complete, we write one JSON object to standard
error. All three durations are wall-clock nanoseconds.

| Field | Work measured |
| --- | --- |
| `preflight_ns` | Manifest checks, input reads, hashes and sample validation before scoring |
| `range_scan_ns` | The part of preflight spent checking finite samples and range, once per distinct payload |
| `forward_ns` | The sum of calls to the functional API including input validation, synchronized on CUDA |

We count the range scan inside preflight only once. Forward time excludes
file rechecks, transfers, imports and result writing. The first call
contributes to the sum. This diagnostic cannot establish throughput on the
eight-second checkpoint workload. Our synthetic tests at 29 and 64 lanes
exercise acceptance of 384,000 samples at the input gate only.
