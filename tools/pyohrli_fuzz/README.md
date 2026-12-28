# Persistent Google C++ differential discovery fuzzer

This directory holds **discovery tooling** for probing `torchzimtohrli` (CPU `torch`, CUDA `torch`, and CUDA `cuda_fused`) against unmodified `google/zimtohrli@bca3c9cd` and `google/highway@7fff3c66`. It consists of a persistent Google C++ reference worker and a `Hypothesis` differential fuzzing harness. Its results point to discrepancies worth investigating. They are not verification evidence. The worker invokes the Google C++ library as Pyohrli does without loading Python Pyohrli itself. The harness lives in `tools/pyohrli_fuzz/` outside the installed `torchzimtohrli` package and runs off PR CI on a digest-pinned Modal Linux sandbox (`docker.io/library/gcc:14.2.0-bookworm@sha256:82549aa8f90ada3236a8be70c74543132a76662ef33f0c3271ed802b81584a82`, 16 vCPU, NVIDIA L4 GPU, 32 GiB RAM). Only fast, pure-stdlib offline unit tests (`tests/test_pyohrli_fuzz_protocol.py`) run in PR CI.

## Scope, triage threshold, and primary metrics

- **Discovery tooling only:** Release tolerances, independent expectations, and verification verdicts belong in `verifyzimtohrli` (see [`verifyzimtohrli/docs/budgets.md`](https://github.com/turian/verifyzimtohrli/blob/main/docs/budgets.md)). A zero exit code from this harness is not verification evidence.
- **Triage threshold (`1e-6`):** The default `--abs-tol 1e-6` is a triage threshold chosen for fuzz discovery to separate larger discrepancies from small `f32` rounding differences. It is not an approved release tolerance.
- **Non-bit-exact reporting and path coverage:** Every run reports `non_bit_exact_count` alongside explicit path-coverage counts (`paths_checked`, `paths_matched`, `within_tol_path_mismatches`, and `paths_skipped`) as primary top-level metrics. Deterministic adversarial cases, all non-bit-exact cases, and a bounded deterministic schedule of bit-exact Hypothesis cases verify DTW alignment paths and fail on any path mismatch even when distances agree. Full per-case witness records are written only to a private (`0o600`) `--output-json` file when configured. Stdout prints a redacted summary by default.

## Security findings and bug reporting

Because this harness drives Google's C++ code with adversarial inputs, any reference worker abort, timeout, unexpected EOF, `ERR` reply, unexpected restart, address-space limit hit (`RLIMIT_AS`), or non-finite distance must be treated as **potentially security-relevant**. All `Hypothesis` campaigns and controls run with `verbosity=Verbosity.quiet`, `print_blob=False`, and `database=None` so a crashing worker does not print the generating `spec` or `@reproduce_failure` blob to stdout, stderr, or exception `__notes__` by default (including under `CI=true`).

- **Do not paste witnesses publicly:** If you reproduce a crash, timeout, EOF, `ERR`, restart, `RLIMIT_AS` hit, or non-finite distance privately, never paste the generating `spec`, seed, case label, input hashes, stderr tail, or JSON report into public issues, PRs, or comments.
- **Route privately:** Report any potentially security-relevant finding through a private security advisory. Public notes may state only that a finding was routed privately.
- **Non-security findings:** Route non-security numerical or behavioral findings through the bug-to-claim rule in `AGENTS.md`: file a finding issue, add a deterministic `verifyzimtohrli` claim with a planted-mistake negative control, and record pinned-reference findings in `verifyzimtohrli`'s `docs/reference-bugs.md`.

## Pinned reference and guardrails

- **Compiler and flags:** GCC 14.2.0 (`gcc:14.2.0-bookworm`) with `-std=c++17 -O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC`. The Modal run uses this image. The weekly workflow uses the hosted runner's own `g++`.
- **SHA-256 verified inputs:** `google/zimtohrli@bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`, `google/highway@7fff3c667fb62475cdfb2b6c441452c8223c1a67`, and `cpython-3.13.9+20251014` standalone runtime matching [`verifyzimtohrli/adapters/reference/pins.json`](https://github.com/turian/verifyzimtohrli/blob/main/adapters/reference/pins.json).
- **Startup SSE2 verification:** [`worker.cc`](worker.cc) enforces `static_assert(HWY_TARGETS == HWY_SSE2)` and `static_assert(HWY_STATIC_TARGET == HWY_SSE2)` at compile time and emits the active target and mask (`0x4000`) in its `READY` handshake. [`protocol.py`](protocol.py) fails closed on any non-`SSE2` target, unexpected mask, or commit mismatch.
- **Resource and IPC isolation:** [`worker.cc`](worker.cc) and [`protocol.py`](protocol.py) enforce `RLIMIT_AS` (4 GiB default), monitor stderr size limits during execution, bound stdout line length, reject truncated EOF lines without a trailing newline, verify exact echoed request IDs, clean up child processes and temporary files on `BaseException`, and cleanly reap and restart terminated workers while recording unexpected restarts.
- **Hypothesis cache:** Every `@settings` sets `database=None` so failing examples are not persisted to a Hypothesis example database. Hypothesis may still create a `.hypothesis/constants/` cache (with its own `.gitignore`, holding no examples) in the working directory.

## Files

- [`worker.cc`](worker.cc): Persistent C++ reference worker calling the pinned Google C++ library as Pyohrli does. It replicates `Zimtohrli::Distance`'s `RescaleToMatchEnergy + DTW + 1 - NSIM` sequence so it can emit big-endian IEEE-754 binary32 and binary64 hex distances alongside DTW alignment path length and packed `<2I` SHA-256 path digest, guarded by a `VERIFY_DISTANCE` mode checking bit-exact equality against `Zimtohrli::Distance`.
- [`protocol.py`](protocol.py): Pure-stdlib IPC client, strict IEEE-754 hex codec, ULP distance and non-bit-exact witness helpers, order-permutation state-leakage gate, and `±1 ULP` DTW tie-flip classifier.
- [`fuzz_driver.py`](fuzz_driver.py): Runs startup/state-leakage/816,001-rejection gates, two differential planted controls against Google C++ (`+1e-4` distance bias and off-by-one sample shift), a separate candidate-vs-unmodified-candidate CUDA `--fmad=true` contraction check (on GPU), deterministic boundary/DTW-plateau/stereo checks (`1..816,000` samples), and `Hypothesis` short (`0.01 s–1 s` plus `1..4,097` and `564 ± 1` boundaries) and long (`1 s–17 s`, up to `815,999` and `816,000` samples) discovery campaigns.
- [`branches.py`](../weekly/branches.py): Steers short inputs toward exact alignment ties, silence, onsets at frame edges, gains down to the smallest subnormal and single frames. We fail if a named branch is never reached, a path differs, a score differs by more than the triage threshold or [a spectrogram differs by more than rounding](#spectrograms-and-near-ties). We excuse one near tie in the campaign with a fresh seed and none in the fixed one. We otherwise shorten the worst case and save it. We run it in the [weekly workflow](../../.github/workflows/weekly.yml), where GitHub's runner supplies the compiler and Google's source.
- [`saved_cases.py`](saved_cases.py): Saves comparisons as recipes that rebuild their inputs, and counts the comparisons that ran.
- [`replay.py`](../weekly/replay.py): Rebuilds saved comparisons and scores them again. The weekly job also uses it to plant a wrong tie-break, find it, replay it in a new process and confirm that the real scorer passes.
- [`shrink.py`](shrink.py): Searches six kinds of input with Hypothesis and shortens the first difference in each, as described [below](#shorten-a-difference). It records observations and gives no verdict.
- [`modal_fuzz.py`](modal_fuzz.py): Modal launcher (`uv run --script tools/pyohrli_fuzz/modal_fuzz.py`). Dry-runs staging unless `--run` is passed. Modal uploads what a file link points to, so we exit with code 2 on a staged link that points outside the hashed files of its tree. It installs only the wheels whose hashes [`requirements.lock`](requirements.lock) names, then builds the scorer's wheel and installs that. A sandbox's private witness report is discarded when the sandbox is terminated, so we reproduce a failing case outside it to keep its witness.

## Tie-flip classification

Whenever `|torch - cpp|` exceeds the triage threshold (`--abs-tol`), we compare exact DTW alignment path hashes (`SHA-256` over little-endian `(uint32, uint32)` pairs). Disagreements on an identical DTW path are always classified as `same_path_divergence`. When paths differ, we evaluate four `±1 ULP` float32 input perturbations (`ref ± 1 ULP`, `est ± 1 ULP`, clamped to `[-1, 1]`):

- If any `±1 ULP` probe reaches an agreeing DTW path yet still exceeds the triage threshold or produces a non-finite distance, we classify the case as `same_path_divergence`.
- If any `±1 ULP` probe produces a non-finite distance on disagreeing paths, we reject it unconditionally as `path_divergence`.
- Otherwise, if at least one `±1 ULP` probe reaches same-path agreement within the triage threshold and that same probe's path is one of the two baseline paths, we classify the case as a discrete `dtw_tie_flip`.
- Otherwise, if either side's path flips under `±1 ULP`, or the sides agree only on a third path, we classify the case as `unresolved_path_sensitive` (never excused as a tie flip).
- Otherwise, both paths are locally stable under `±1 ULP` perturbation and we classify the case as a `path_divergence`.

## Spectrograms and near ties

The branch campaign also compares our two spectrograms with Google's for every input. It fails if any value differs by more than `0.001`. The values run from 6 to about 64, and rounding moved them by at most `0.0008` in 77,000 cases. This finds a small front-end mistake even if the score barely changes. A smaller mistake can still escape. A failure names the largest difference, each saved comparison holds its own and the `Comparisons` line holds the largest of the campaign.

Two alignment steps can cost almost the same. Then the last bits of the spectrograms can pick another path. In [the clip that first failed the weekly job](https://github.com/turian/torchzimtohrli/issues/598), the two costs differed by 4 parts in 100 million. We excuse such a case if the spectrograms agree as above and Google's program takes our path when we give it our spectrograms, with a score within the triage threshold. A mistake in our scaling, alignment or final score would fail here.

We saw 101 such cases in 305,600, or about one in 3,000. The fixed campaign has none, so we excuse none there. In the campaign with a fresh seed we excuse only the first, also while we shorten its worst case. We count them as `excused_tie_flips` and save each one. An excused case never counts as the largest difference, so `Worst branch case` and the last saved comparison describe the same case. A replay still reports them as `FAIL`. This rule accepts more near ties than the tie-flip classification above, but only one per campaign.

The older `short` and `long` campaigns meet near ties too: 3 of 63 jobs did, with 300 or 4 examples each. With a fresh seed the weekly job passes `--excuse-near-tie`, and each of the two then excuses one by the same proof. Hypothesis may try the same samples again under another recipe, so we count distinct inputs by their samples. We excuse none with a fixed seed or in the `tied` stage. Our public score must also equal the diagnostic score that the proof checks. `shrink.py` uses the same proof, as described [below](#shorten-a-difference).

Most weeks bring no near tie, so we first check the excuse on the clip above, in a stage called `near_tie`. If this build of Google's program happens to take our path on it, we pretend that it took another. Either way, Google's alignment of our spectrograms must take our path with our score. We save this clip only if the check fails or Google took our path, because a replay reports an excused case as `FAIL`.

## Saved comparisons

The weekly log keeps the first five failing or excused inputs of each stage and the largest difference of every stage, including stages that pass. Each `Saved comparison` line holds the recipe with the input's own seed, a hash of the generator's source, SHA-256 hashes of the samples, both scores and paths, and the versions used. We save no samples and no campaign seed. We withhold an input if any of its scores or spectrogram values is nonfinite, its spectrogram has another number of frames than Google's or its comparison did not end normally, because it may be security-relevant. We only count it, as `withheld`, and the run then fails. If the run is stopped, for example by its time limit, we count the input in progress as `interrupted` instead.

To score the saved inputs again with the scorer in this checkout, save the job log to a file and run:

```sh
make google-replay CASE=weekly.log
```

We print one line per record: `PASS`, `FAIL` or `NOT MEASURED`. An input passes only if it follows Google's path and its score is within the triage threshold, so a replay never excuses a tie flip. It does not compare spectrograms, so an input that failed only on those is `NOT MEASURED`. So is an otherwise passing branch case that we saved before we compared spectrograms. `replay.py` exits 0 if all pass, 1 if one fails and 2 if one could not be measured. `make` turns 1 into 2, so read the printed lines. We first rebuild the samples and skip the record if any hash differs, it cannot be read or it asks for more samples than the scorer accepts. We compare with the saved Google scores, so the replay needs no C++ compiler. To run Google's program again too, build the worker and pass `--worker` to `replay.py`.

Each stage also prints a `Comparisons` line with the number of scores compared, distinct inputs, exactly tied inputs and excused tie flips, also when the stage fails or the run is asked to terminate. The weekly job fails unless all ten stages compared something and withheld nothing.

When [`reference.py`](../weekly/reference.py) fails, it names the failure and the stage in one line. `FAIL numerical difference` (exit 1) means the engines disagreed, and names the first stage that did. `NOT MEASURED` (exit 2) names a setup failure, timeout, worker error, failed control, withheld input or incomplete coverage. A setup failure includes a worker that never started. A worker error means that the reference program crashed, broke its protocol or rejected an input. `run stopped` means that the whole run was stopped, usually by its 43-minute limit. We announce the first difference of a subprocess campaign at once, unless we withhold its input, so a later time limit cannot hide it. The two branch campaigns run in our own process and report their differences when they end. The line never repeats an error message, because one could describe a private input.

## Exactly tied alignment costs

When two alignment steps cost exactly the same, one rounding difference can choose another path and change the score. In 800 inputs from the branch campaign, 157 had an exact tie on the path and 88 of those had sound in both clips. That campaign still missed the position bug of published `0.9.0` to `0.9.5` when we planted it, so ties alone do not expose such a bug.

We therefore added `tied_clicks`: quiet clicks on frame boundaries, which tie about half the time, followed by loud clicks that turn a wrong path into a wrong score. Six of its first 20,000 seeds expose the position bug. The weekly job compares those six with Google and never excuses them as tie flips. The weekly job also plants a wrong tie-break in a copy of the scorer, checks that they find it, replays the saved inputs in a new process and checks that they pass on the real scorer.

Google's own result on a tied input depends on how its program is built, because the C library sets the last bits of `cosf`, `sinf`, `logf` and `expf`. Zig links its own copies of these functions. A Clang build through Zig took another path than glibc on six tied inputs we checked, and changed four of the scores by up to `0.0011`. With glibc, Google matched our scores and paths on all six. Each saved comparison therefore names the compiler, the C library and a hash of these four functions' results. Compare those before treating a difference as a scorer bug.

The weekly job compares only the six known inputs. To search fresh ones, run `fuzz_driver.py --worker-bin BIN --mode tied --tied-examples 300 --seed 77`. With glibc 2.41, those 300 followed Google's path and differed by at most `6e-8`. Fresh tied inputs may still fail about once in 4,000, depending on how Google's program was built. On [4,096 others](https://github.com/turian/torchzimtohrli/issues/421), our scorer and Google's own AVX2 build both left the path of Google's SSE2 build on the same one.

## Shorten a difference

The short and long campaigns above generate inputs but do not shorten them. We run `shrink.py` before a release and after a change of the reference pin. It compares CPU `torch` and `cuda_fused` with Google on six kinds of input:

| Kind | Inputs | What we call |
| --- | --- | --- |
| `short` | fewer than 564 samples | public scorer |
| `boundary` | 564k and one sample either side, for k up to 20 | public scorer |
| `unequal` | two clips of different lengths | our internal stages, because the public scorer refuses such a pair. We check the refusal too |
| `channels` | 2 to 8 independent channels in one call | public scorer |
| `views` | interleaved, strided and repeated channels that are not contiguous in memory | public scorer |
| `spectra` | two supplied spectrograms whose alignment costs tie or nearly tie | our internal scaling, alignment and similarity stages |

We write comparisons to a private file in the order they ran, so it holds the first differing input as well as the shortened one. The launcher copies the files out of the sandbox before it is terminated. A near tie would stop the search at the first other path and hide a real difference behind it. We therefore excuse it with [the same proof](#spectrograms-and-near-ties) and keep searching. Among 200 inputs of one kind we met at most two unrelated near ties, so we excuse up to three distinct inputs of each kind. We print the number of excused comparisons and write them only in the last line of the file, as `near_ties`. A search that stops early loses them, but the verifier refuses an unfinished file anyway. Each one holds Google's repeated result, its result on our spectrograms and the largest spectrogram difference. verifyzimtohrli judges these again with its own limits. A comparison with any other difference stays among the cases, and so does a near tie beyond the three. Supplied spectrograms have no such excuse, because both programs start from the same values. Exit 0 means only that the search finished. [verifyzimtohrli](https://github.com/turian/verifyzimtohrli/blob/main/docs/comparison.md) plants the mistakes, sets the budget and gives the verdict:

```sh
make -C ../verifyzimtohrli differential-fuzz TORCH="$PWD" OUT="$(mktemp -d)/search"
```

## Usage

Dry-run staging (allocates no Modal resources):

```sh
python3 tools/pyohrli_fuzz/modal_fuzz.py --scorer-commit HEAD
```

Execute the full discovery campaign (`2,000` short + `100` long cases plus gates and planted controls) on Modal L4 + 16 vCPU:

```sh
MODAL_PROFILE=turian python3 tools/pyohrli_fuzz/modal_fuzz.py --scorer-commit HEAD --run
```
