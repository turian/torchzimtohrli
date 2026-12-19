# Staged pair replay

The [candidate worker](../integrations/audio_factors/score_pairs.py) scores
staged WAV pairs with torchzimtohrli for the
[private application protocol at c51dd342](https://github.com/turian-2027/audio-factors/blob/c51dd342b248ff88ad715777991c3e2c6c0861d6/metric_environments/zimtohrli/README.md).
The pinned application registers two native builds. This third command is
opt-in for an isolated replay and leaves both registered columns unchanged.
We exercise it separately from both historical scorers.

The worker writes one series named
`torchzimtohrli_0_9_4_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`.
The suffix identifies the proposed [Google distance profile](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L659-L670).
We have yet to establish numerical compatibility.

## Replay

From the development checkout, after staging the locked development
environment, we run

```sh
uv run --locked --offline python -m pytest -q tests/test_adapter.py tests/test_adapter_batches.py
uv run --locked --offline python integrations/audio_factors/score_pairs.py \
  --pairs pairs.jsonl --scores candidate.jsonl --device cpu --batch-size 14
```

The tests exercise the worker on SciPy WAVs, check the public single-pair
calls and reproduce 256 scheduling combinations without loading long
recordings. The second command accepts a separately staged manifest.

NumPy and SciPy belong to this development environment. The wheel contains
neither this worker nor a dependency on the application. We use CPU by
default. Requesting CUDA without a device fails. For an installed-artifact
replay we run the same script with the exact candidate wheel installed in
the isolated worker environment and record the imported file and wheel hash.

We expect UTF-8 JSON lines with a unique nonempty `pair_key`, optional
text values `item_key` and `role` (both fields must be present, use `null`
if absent), and four fields that identify the inputs. The fields
`reference_path` and `output_path` name the reference and estimate relative
to the working directory or as absolute paths. The fields `reference_sha256`
and `output_sha256` hold lower-case hexadecimal digests of the WAV files.
Before decoding the first pair we stream each distinct path through SHA-256
and check every row's digest, including repeated paths. We then verify the
bytes we decode again so a file changed after that first pass cannot supply
different samples. We neither parse identifiers nor use them as filenames.

We group up to 32 pairs by matched length and channel count. Beyond eight
seconds we split the group before device allocation to stay within 28
channel pairs per call. For example, 32 stereo pairs become groups of
14, 14 and 4. We check every block size from 1 to 32 for mono and stereo
at 1, 384,000, 384,001 and 816,000 samples. We return results in input
order, even when mono and stereo inputs alternate.
Each result contains `pair_key`, `metric_name` and `outputs`. Beside
`outputs.channel_distances` (an ordered list of `value`, `status` and
`reason` records), we emit the four raw excursion outputs defined in
[`unit_range.py`](https://github.com/turian-2027/audio-factors/blob/c51dd342b248ff88ad715777991c3e2c6c0861d6/metric_environments/zimtohrli/unit_range.py#L24-L29):
`reference_peak_absolute`, `reference_samples_outside_unit_range`,
`estimate_peak_absolute` and `estimate_samples_outside_unit_range`. Each is a
scored measurement record (`value`, `status: "scored"`, `reason: null`)
computed on CPU from the raw decoded float32 samples before clipping. The
peak is the largest magnitude over every channel and sample, widened from
binary32 to binary64. The count is accumulated in signed 64-bit integer
arithmetic and serialized as a float. The host computes `distance` as the
arithmetic mean and `channel_rms` as the square root of the mean squared
channel distance. For channel distances 0 and 1 these are 0.5 and
approximately 0.7071. A missing channel prevents both reductions.

## Failure boundaries

We validate the staged inventory independently from scoring eligibility.
We replace the destination atomically only after every block completes.

- **Invalid run.** We withhold the entire new file for an empty or malformed
  manifest, duplicate JSON fields or pair keys, missing files, mismatched
  digests, an output path that would overwrite an input, or invalid WAVs.
  The two sides must have identical shapes and contain nonempty finite mono
  or stereo float32 samples at 48 kHz. Both sides must pass these checks
  before any clipping or excursion measurement. A failure in a late block
  leaves any previous result file unchanged.
- **Unit-range clipping.** Following
  [turian-2027/audio-factors#7795](https://github.com/turian-2027/audio-factors/pull/7795)
  and [`unit_range.py`](https://github.com/turian-2027/audio-factors/blob/c51dd342b248ff88ad715777991c3e2c6c0861d6/metric_environments/zimtohrli/unit_range.py#L42-L54),
  the worker clips finite float32 samples outside [−1, 1] out-of-place on CPU
  with `samples.clamp(-1.0, 1.0)` before calling `distance_batch`, scores
  every valid pair, and emits no `ineligible` rows. The packaged
  `torchzimtohrli` library remains unchanged and strictly fail-closed on
  samples with `|x| > 1`.
- **Failed pair.** If scoring raises a value, runtime or floating-point
  error, we retry the members of a failed batch individually on the same
  device. A persistent error marks every channel of that pair `failed`
  with a null value and `candidate_scoring_error`. We preserve the other
  pairs in order for diagnosis. The host rejects a run with a failed row.
  A failure can arise from the [public limits](api.md) or a nonfinite
  channel distance. The candidate raises on a nonfinite distance. We
  reserve `upstream_undefined` for a nonfinite measurement returned by a
  native build.

We keep the candidate file separate. To roll back, we omit this command
and continue using the two pinned native commands. We have changed no
production registry, worker or default.

The [application replay](https://github.com/turian/verifyzimtohrli/issues/21)
still needs a pinned host run, including host key association, reductions,
staging time, both native baselines and the approved candidate. The worker
cannot infer that a caller paired the wrong key with two otherwise valid
files. We check this against the independent inventory at the host boundary.
