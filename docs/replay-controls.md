# CPU replay of the verifier’s regression controls

We check the public waveform call on the verifier’s
[129 ordered pairs](https://github.com/turian/verifyzimtohrli/blob/48eb2a1404e3ed3bf165b50dcc2f2b8c257cacb7/docs/synthetic.md).
The 104 mono and 25 stereo pairs give 154 raw channel distances and
**zero benchmark pairs**. We keep the [real ODAQ study](odaq.md) separate.

## Reproduce on a CPU worker

We use a fresh private working directory in `RUNNER_TEMP`, the verifier
checkout in `VERIFY` and the candidate checkout as our current directory.
We stage the locked Cargo dependencies and run `uv sync --locked` before
the offline steps. We record the candidate commit with the job.

```sh
set -eu
(
  cd "$VERIFY"
  test "$(git rev-parse HEAD)" = 48eb2a1404e3ed3bf165b50dcc2f2b8c257cacb7 || exit 1
  cargo run --locked --offline --bin synthetic -- export "$RUNNER_TEMP/inputs"
)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --offline --no-sync python -I tools/replay_controls.py \
  "$VERIFY/fixtures/synthetic/v1.json" "$RUNNER_TEMP/inputs" \
  "$RUNNER_TEMP/candidate-controls.json"
```

The [replay](../tools/replay_controls.py) pins the inventory SHA-256, checks
the complete directory and verifies each recipe, layout and ordered pair
of little-endian binary32 hashes before scoring. We use those same bytes
with `zimtohrli(preds=estimate, target=reference, fs=48000)` once per pair,
preserving both channels and the exact length. We require finite binary32
results. Before scoring we reject existing destinations, including dangling
symlinks, and create a private temporary file in the destination directory.
We link the completed report to its final name only if that name is still
free. Scoring or serialization failures leave no partial report.

The private report records per-channel input hashes and scores,
package module hashes, Python and Torch versions, CPU dispatch and threads.

## Does batch position change a channel's score?

With `--native-batches native.json` in place of `--native`, we group the pairs
by their exact `[channels, samples]` shape, in the order each shape first
appears in the inventory. Within a group we keep inventory order, rotate it
left by one and score it in one `[batch, channels, samples]` call. A group of
one keeps its only pair. The report's rows stay in inventory order.

We also write `OUTPUT.batch-order.json`, private like the report, and refuse to
start if either name is taken. We link the sidecar first and the report last,
and remove our sidecar if the report cannot be linked.

| Sidecar field | Value |
| --- | --- |
| `schema` | `torch-cpu-batch-order-v1` |
| `inventory_sha256` | The pinned inventory digest |
| `candidate_score_sha256` | The same digest as `comparison.candidate_score_sha256` in the report |
| `calls` | One entry per group, in call order |
| `calls[].shape` | `[batch, channels, samples]` of that call |
| `calls[].indices` | Zero-based inventory positions of the pairs, in batch order |

## Isolate CPU variation on two controls

The [independent recount](https://github.com/turian/verifyzimtohrli/issues/17#issuecomment-7729565718)
identified two different first disagreements across runs. We can replay
just those 31-sample mono cases in fresh processes using the export above.

```sh
for run in 1 2; do
  uv run --locked --offline --no-sync python -I tools/replay_controls.py \
    "$VERIFY/fixtures/synthetic/v1.json" "$RUNNER_TEMP/inputs" \
    "$RUNNER_TEMP/cpu-diagnostic-$run.json" --cpu-diagnostic
done
```

We verify the inventory digest and the two selected files, leaving other
files unread. The reference in `first-31` starts with +0.75. The estimate
in `final-31` ends with −0.75. Every other sample on either side is zero.
We compare channel zero to the published Google words `3b9dca00` and
`3c6e37c0`, respectively. We store both operands and the signed difference
(candidate minus Google). A disagreement is an observation. We have no
acceptance threshold or evidence that dispatch caused it.

The private `torch-cpu-diagnostic-v1` report records numeric CPU family
and model from the first processor when available, architecture, Torch
dispatch, Python and Torch versions, thread counts and deterministic mode.
Unknown identifiers are null and unrecognized strings become `UNKNOWN`.
We keep host names, raw CPU descriptions and environment variables out
of the report. We emit no scores on stdout. `full_native_score_sha256`
identifies the published full baseline. This mode cannot take `--native`
or supply a complete `torch-cpu-controls-v1` report. It adds zero benchmark
pairs.

## Interpret the full comparison

We encode the candidate’s ordered IDs, channel indices and distance words
in the verifier’s [synthetic-scores-v1 format](https://github.com/turian/verifyzimtohrli/blob/48eb2a1404e3ed3bf165b50dcc2f2b8c257cacb7/adapters/reference/repeat.py)
with the target profile tag `google_latest`. We compare this digest to the
[published native observation](https://github.com/turian/verifyzimtohrli/issues/18#issuecomment-7727507983).
We check the encoding against the [verifier’s digest function](https://github.com/turian/verifyzimtohrli/blob/48eb2a1404e3ed3bf165b50dcc2f2b8c257cacb7/adapters/reference/repeat.py#L161-L171)
using two [sentinel rows](../tests/test_replay_controls.py) that distinguish
positive and negative zero. These values test serialization only.
Without native rows we report whether the digests agree and leave channel
differences unmeasured.

To compare individual score words we append `--native "$RUNNER_TEMP/zimt/fixtures.json"`
to the same command with a fresh output path after the
[verifier’s native replay](https://github.com/turian/verifyzimtohrli/blob/48eb2a1404e3ed3bf165b50dcc2f2b8c257cacb7/adapters/reference/README.md).
We require the Google rows in exact input and channel order, including
sample counts and channel hashes, and verify the native score digest
before running the candidate. We save each differing ID and channel,
both words and the absolute error in order. A null `channel_differences`
means we lacked native rows. An empty list means every word agreed.
We print only counts, the candidate score digest and the comparison status.

Termination that skips Python cleanup, such as a crash, can leave a partial pair
of report and `.batch-order.json` file. We use a result only when the command
exited successfully and, for a batched comparison, both files exist.
The two links are separate operations, so an interruption between them leaves
the sidecar alone and blocks the next run on that name.

We require exclusive ownership of the destination directory. Before removing
our sidecar we compare it with the file we created, but another writer could
replace it between that check and the removal. If the removal itself fails,
the command raises that `OSError`, keeps the failed report link as its context
and leaves the sidecar in place.

A successful exit means we completed the diagnostic. We report a score
difference without assigning a tolerance. Invalid evidence or a failed
public call stops the run. We have no frame, path, intermediate, historical
profile or held-out result here. [CPU qualification](https://github.com/turian/torchzimtohrli/issues/21)
also requires a [frozen numerical policy](https://github.com/turian/verifyzimtohrli/issues/17)
and independent evidence on the real pairs.
