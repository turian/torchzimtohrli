# Staged pair replay

We exercise the [candidate worker](../integrations/audio_factors/score_pairs.py)
separately from both historical scorers. We target the
[application protocol at 6de41a1](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/metric_environments/zimtohrli/README.md).
The pinned application registers two native builds. This third command is
opt-in for an isolated replay. It leaves both registered columns unchanged.

The worker writes one series named
`torchzimtohrli_0_9_0_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`.
The suffix identifies the proposed [Google distance profile](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L659-L670).
We have yet to establish numerical compatibility.

## Replay

From the development checkout, we run the following commands after staging
the locked development environment. The test generates WAVs with the
application's SciPy encoder, invokes the worker and checks the public
single-pair calls. The second command accepts a separately staged manifest.

```sh
uv run --locked --offline python -m pytest -q tests/test_adapter.py
uv run --locked --offline python integrations/audio_factors/score_pairs.py \
  --pairs pairs.jsonl --scores candidate.jsonl --device cpu --batch-size 14
```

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
We decode the same bytes that we hash. We neither parse identifiers nor
use them as filenames.

We group up to 32 pairs at a time by matched length and channel count. We
return results in input order, even when mono and stereo inputs alternate.
Each result contains `pair_key`, `metric_name` and
`outputs.channel_distances`, an ordered list of `value`, `status` and
`reason` records. The host computes `distance` as the arithmetic mean and
`channel_rms` as the square root of the mean squared channel distance.
For channel distances 0 and 1 these are 0.5 and approximately 0.7071.
A missing channel prevents both reductions.

## Failure boundaries

- Empty or ambiguous manifests, stale digests, mismatched shapes and
  malformed inputs prevent publication of the entire new result file.
  We require nonempty finite mono or stereo float32 WAVs at 48 kHz.
- If either signal exceeds the inclusive range [−1, 1], every channel is
  `ineligible`. We check the reference first and preserve
  `reference_samples_outside_unit_range` or
  `estimate_samples_outside_unit_range`.
- A scoring exception triggers a retry of each group member alone on the
  same device. A persistent error produces `failed` with a null value and
  `candidate_scoring_error` for each affected channel. This includes
  recordings beyond the [public scorer's limits](api.md). The worker
  protocol represents these rows, but the current host rejects them.
  We retain the other results for diagnosis and block acceptance.
- We keep the candidate file separate. To roll back, omit this command
  and continue using the two pinned native commands. We have changed no
  production registry, worker or default.

The [application replay](https://github.com/turian/verifyzimtohrli/issues/21)
still needs a pinned host run, including host key association, reductions,
staging time, both native baselines and the approved candidate. The worker
cannot infer that a caller paired the wrong key with two otherwise valid
files. We check this against the independent inventory at the host boundary.
