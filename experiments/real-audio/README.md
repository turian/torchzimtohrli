# Do these gradients improve real audio?

A score can rise while the audio moves away from the reference. We asked whether
following the gradient of 2f or Zimtohrli moves damaged recordings toward the
original, judged by two measures that no arm optimizes. We fixed the
[protocol](https://github.com/turian/torchzimtohrli/issues/426), including its
amendments, before scoring any recording.

- **Neither scorer improved on a spectral loss alone.** None of the three
  combinations passed our rule. Adding Zimtohrli made both measures worse on average
  over mostly synthetic damage. The effect is inconclusive on ODAQ's own processing.
- **Passing 2f gradients through truncation beat the released 2f gradient.** It
  passed our rule for an experimental option, by 0.40 dB SNR. The SNR advantage
  showed only on synthetic damage.
- **On ODAQ damage (coding artifacts and dialogue separation), no arm reliably raised
  SNR.** The spectral loss alone changed it by -0.66 dB.

We ran no listening test. These results do not show that anything sounds better.

## Method

- **Recordings.** We used the originals and processed versions in ODAQ, an open
  dataset of audio with listener ratings. Its 22 distinct originals form 17
  families, because some are remixes of one source. We tuned on 4 families and
  held out 13, which contain 15 originals.
- **Excerpts.** Each is 16,384 samples of the left channel at 48 kHz, about a
  third of a second. That is the longest clip Zimtohrli can differentiate. 2f also
  sees the preceding 24,576 samples of the original, because it ignores modulation
  in its first frames.
- **ODAQ damage.** ODAQ [processes its originals](https://arxiv.org/abs/2401.00197) in six
  ways. Five imitate audio coding artifacts: low-pass filtering, tonality mismatch,
  unmasked noise, spectral holes and pre-echoes. The sixth separates dialogue from its
  background and remixes it, in 10 of the 30 trials. For each trial we took the version
  with the lowest mean rating, leaving out the low-pass anchors. We do not report the
  two groups separately.
- **Synthetic damage.** We applied 6 dB attenuation, noise at 20 dB SNR, and
  clipping at 30% of peak.
- **Optimization.** Adam changed the waveform for 50 steps. Each arm tried the same
  four learning rates, and we kept the one with the best SNR on the tuning
  families. We then ran the held-out families once, with 68 runs per arm.
- **Arms.** A multi-resolution STFT loss (*spectral*), each scorer alone, and each
  scorer plus the spectral loss, scaled to equal gradient norms at the first step.
  *Released* is the package's 2f gradient. *Straight-through* treats 2f's truncation
  of level differences as the identity in the backward pass. The score is unchanged.

**SNR gain** is the change in waveform SNR against the original, so higher is
better. **Band error change** is the change in mean absolute log power over
ERB-spaced bands, so lower is better. It uses 38 of 40 bands, because the other two
contain no frequency bin. The spectral loss is related to band error,
though it does not optimize it directly.

We average within a family, then resample families for 95% intervals. "All damage"
gives ODAQ damage and each synthetic kind equal weight, so ODAQ damage counts for a
quarter of it.

## Which options passed?

| Rule, fixed in advance, on all damage | Result | Met? |
| --- | ---: | --- |
| Straight-through beats released on SNR | +0.402 [+0.203, +0.567] dB | Yes |
| Straight-through raises SNR on its own | +0.556 [+0.330, +0.744] dB | Yes |
| Its band error is not shown to be worse than released | -1.035 [-1.209, -0.876] dB | Yes |
| 2f released + spectral beats spectral on both measures | SNR -0.170 [-0.357, +0.001], band error +0.756 [+0.397, +1.222] | No |
| 2f straight-through + spectral beats spectral on both | SNR -0.064 [-0.177, +0.055], band error -0.074 [-0.313, +0.213] | No |
| Zimtohrli + spectral beats spectral on both | SNR -0.337 [-0.495, -0.191], band error +0.301 [+0.028, +0.651] | No |

The straight-through gradient therefore qualifies as an
[experimental option](https://github.com/turian/torch2fmodel/issues/550). We
recommend no combined loss.

## How did each arm do?

SNR gain in dB, higher is better:

| Arm | Learning rate | All damage | ODAQ damage | Synthetic |
| --- | ---: | ---: | ---: | ---: |
| Spectral | 3e-4 | +1.629 [+1.302, +1.923] | -0.663 [-1.729, -0.020] | +2.393 [+2.114, +2.663] |
| 2f released | 1e-4 | +0.154 [+0.099, +0.210] | -0.012 [-0.073, +0.041] | +0.209 [+0.146, +0.278] |
| 2f straight-through | 3e-4 | +0.556 [+0.330, +0.744] | -0.212 [-0.965, +0.367] | +0.811 [+0.687, +0.937] |
| Zimtohrli | 1e-5 | +0.006 [-0.006, +0.017] | -0.002 [-0.025, +0.014] | +0.008 [-0.005, +0.021] |
| 2f released + spectral | 3e-4 | +1.459 [+1.114, +1.794] | -0.257 [-0.756, +0.059] | +2.031 [+1.641, +2.428] |
| 2f straight-through + spectral | 3e-4 | +1.565 [+1.248, +1.886] | -0.234 [-0.985, +0.337] | +2.165 [+1.827, +2.514] |
| Zimtohrli + spectral | 3e-4 | +1.292 [+0.876, +1.631] | -0.799 [-2.076, +0.025] | +1.990 [+1.723, +2.259] |

Band error change in dB, lower is better:

| Arm | All damage | ODAQ damage | Synthetic |
| --- | ---: | ---: | ---: |
| Spectral | -1.888 [-2.484, -1.427] | -1.988 [-4.634, +0.280] | -1.855 [-2.214, -1.515] |
| 2f released | -0.333 [-1.107, +0.464] | -2.075 [-4.411, -0.139] | +0.248 [-0.161, +0.799] |
| 2f straight-through | -1.367 [-2.198, -0.596] | -2.923 [-5.923, -0.390] | -0.849 [-1.145, -0.488] |
| Zimtohrli | -0.499 [-1.117, +0.013] | -2.416 [-4.711, -0.687] | +0.140 [-0.045, +0.359] |
| 2f released + spectral | -1.133 [-1.947, -0.376] | -1.930 [-4.845, +0.588] | -0.867 [-1.124, -0.558] |
| 2f straight-through + spectral | -1.962 [-2.720, -1.327] | -2.864 [-5.842, -0.351] | -1.661 [-1.848, -1.454] |
| Zimtohrli + spectral | -1.587 [-2.339, -0.929] | -2.104 [-5.225, +0.710] | -1.415 [-1.660, -1.165] |

## Does the result hold on ODAQ damage?

Only in part. Our rules use all damage together. This split is for context, and its 16
intervals are not corrected for multiple comparisons.

| Comparison | SNR, ODAQ | Band error, ODAQ | SNR, synthetic | Band error, synthetic |
| --- | ---: | ---: | ---: | ---: |
| Straight-through minus released | -0.201 [-0.898, +0.338] | -0.847 [-1.585, -0.130] | +0.602 [+0.511, +0.696] | -1.097 [-1.357, -0.873] |
| 2f released + spectral minus spectral | +0.406 [+0.042, +0.936] | +0.057 [-0.392, +0.490] | -0.362 [-0.604, -0.150] | +0.988 [+0.557, +1.534] |
| 2f straight-through + spectral minus spectral | +0.429 [+0.058, +0.918] | -0.877 [-1.332, -0.454] | -0.228 [-0.381, -0.083] | +0.193 [-0.085, +0.543] |
| Zimtohrli + spectral minus spectral | -0.136 [-0.366, +0.058] | -0.117 [-0.687, +0.552] | -0.403 [-0.577, -0.242] | +0.440 [+0.222, +0.698] |

- **Straight-through against released.** Its SNR advantage is inconclusive on ODAQ
  damage. Its band error advantage holds.
- **No arm reliably raised SNR.** No interval lies above zero. The spectral loss alone
  was slightly below zero, at -0.663 [-1.729, -0.020] dB.
- **Adding Zimtohrli was inconclusive here** on both measures. Its harm shows on
  synthetic damage.
- **Adding straight-through 2f to the spectral loss did better than the spectral loss
  on both measures here.** It still did not reliably raise SNR, and it gained less SNR on
  synthetic damage. We did not plan a decision on this split, so it is a question for new
  recordings rather than a recommendation.

## Does a higher score mean closer audio?

Not reliably. The straight-through arm raised the raw 2f score by 31 points on
average for 0.56 dB of SNR. In every arm that used a scorer, that scorer improved
while SNR fell in 16% to 26% of runs.

Changes from start to end, over all damage:

| Arm | Raw 2f score | Zimtohrli distance | SNR gain, dB | Own score improved, SNR fell |
| --- | ---: | ---: | ---: | ---: |
| Spectral | +7.763 [+6.329, +9.155] | -0.001 [-0.001, -0.000] | +1.629 | |
| 2f released | +11.610 [+10.271, +13.084] | +0.000 [-0.000, +0.001] | +0.154 | 21% |
| 2f straight-through | +30.989 [+27.514, +34.439] | -0.001 [-0.002, -0.000] | +0.556 | 16% |
| Zimtohrli | +1.595 [+1.271, +1.927] | -0.002 [-0.002, -0.001] | +0.006 | 26% |
| 2f released + spectral | +17.625 [+14.879, +20.448] | +0.000 [-0.001, +0.001] | +1.459 | 26% |
| 2f straight-through + spectral | +31.691 [+28.817, +34.493] | -0.002 [-0.002, -0.001] | +1.565 | 16% |
| Zimtohrli + spectral | +8.284 [+5.719, +10.552] | -0.004 [-0.005, -0.004] | +1.292 | 24% |

- **ODAQ damage shows the gap most clearly.** There the straight-through arm raised
  the 2f score by 35.384 [+28.003, +43.180] points, with no reliable SNR gain.
- **Straight-through 2f also lowered Zimtohrli distance on ODAQ damage,** where lower is
  better. The change was -0.003 [-0.005, -0.001], as large as in Zimtohrli's own arm,
  -0.003 [-0.004, -0.002]. Released 2f left it at +0.000 [-0.001, +0.002].
- **No held-out run failed numerically.** None had a zero gradient, a nonfinite value or
  a score the package rejected. We did not log failures during tuning.
- **Zimtohrli's alignment path changed** between steps 1.3 times per run alone, and
  7.9 times with the spectral loss.

## Do the chosen learning rates limit these results?

Yes. We tried 1e-5, 3e-5, 1e-4 and 3e-4. Six of the seven arms chose a rate at the
edge of that range.

- **Five arms chose the largest rate.** A larger one might have done better, so we
  cannot say how much any of them could gain, or that their ranking would hold.
- **Zimtohrli alone chose the smallest rate.** No larger rate did better in
  tuning, so small steps do not excuse its near-zero SNR gain. We did not test a smaller
  rate.
- **The two 2f arms chose different rates**, 1e-4 for released and 3e-4 for
  straight-through. We compared each gradient at its own tuned rate, so we cannot say
  how much comes from direction. Larger steps may explain some or all of the advantage.

The spectral loss and all three combinations used the same rate, so a difference in
rate does not explain why the combinations failed.

## Do the gradients know pitch and level?

This part is descriptive and changed no decision. We resampled each held-out excerpt
to shift its pitch and tempo together, by 10 to 600 cents, and changed its level by 1
to 12 dB. We then asked whether each gradient points back toward the original, and
whether the score prefers the shifted excerpt to one moved a further 30 or 600 cents.
There are 300 pairs. For pitch, guessing gives 0.50.

| Pitch | Gradient | 30 cents | 600 cents |
| --- | ---: | ---: | ---: |
| 2f released | 0.606 [0.525, 0.687] | 0.838 [0.758, 0.912] | 0.981 [0.962, 0.996] |
| 2f straight-through | 0.617 [0.527, 0.712] | 0.838 [0.758, 0.912] | 0.981 [0.962, 0.996] |
| Zimtohrli | 0.869 [0.800, 0.931] | 0.940 [0.875, 0.985] | 0.967 [0.921, 1.000] |

On [clean tones](https://github.com/turian/torch2fmodel/blob/main/experiments/clean-tones/README.md),
all three gradients were at chance. The two tests differ in signal, range and tempo, so
we cannot say which difference matters.

For level, **0.50 is not the guessing rate**. We raised the level only when nothing
would clip, so the direction depends on the recording. These shares describe our pairs
and have no chance level to compare with. We raised 97 pairs, from 11 families, and
lowered 203, from 12.

| Level | Gradient | 2 dB | 10 dB |
| --- | ---: | ---: | ---: |
| 2f released, raised | 0.944 [0.852, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| 2f released, lowered | 0.676 [0.523, 0.829] | 0.984 [0.967, 1.000] | 1.000 [1.000, 1.000] |
| 2f straight-through, raised | 0.955 [0.864, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| 2f straight-through, lowered | 0.982 [0.965, 0.996] | 0.984 [0.967, 1.000] | 1.000 [1.000, 1.000] |
| Zimtohrli, raised | 0.618 [0.399, 0.817] | 0.602 [0.393, 0.786] | 0.681 [0.482, 0.858] |
| Zimtohrli, lowered | 0.810 [0.720, 0.894] | 0.776 [0.679, 0.865] | 0.722 [0.617, 0.809] |

There were no ties and no rejected scores.

## Limits

- **Few recordings.** Thirteen families give little power, and intervals from
  resampling so few run slightly narrow.
- **Four comparisons, no correction.** Each could have led to an offer, so a chance
  pass is more likely than the 95% intervals suggest.
- **Mostly synthetic damage.** Three of the four kinds are synthetic, and they drive
  the overall result. The results for ODAQ damage mix coding artifacts with dialogue
  separation, so they do not describe codecs alone.
- **Short mono excerpts.** We tested 16,384 samples of the left channel. We did not
  test stereo or longer clips.
- **One setup.** We used 50 Adam steps, one spectral loss and a CPU. We changed
  waveforms directly and trained no model.
- **Shortened tables.** We quote changes in each score by damage type only where they
  matter to a point above.
- **No listening test.** SNR and band error do not measure how audio sounds.

## Run it again

Rehearse on synthetic audio with `make real-audio-check` on a Python devbox. The full
run, `make real-audio`, needs a box that can read Hugging Face. We used this command,
with a box profile approved for this run only:

```sh
devbox run -workload python-hugging-face-reader-torchzimtohrli -size 4xlarge -timeout 6h \
  turian/torchzimtohrli@7aad70791fb5d46b16816eb17c0c860dd0f2165c -- make real-audio
```

All results above come from that one complete run:

| Item | Value |
| --- | --- |
| Launched | 02:46:40 UTC, 2026-12-24 |
| Commit | [`7aad707`](https://github.com/turian/torchzimtohrli/commit/7aad70791fb5d46b16816eb17c0c860dd0f2165c) |
| Box | 16 vCPU, 32 GB, deleted afterwards |
| Job time | 1h40m44s |
| Exit status | 0 |
| Versions | Python 3.13.5, Torch 2.14.1 on CPU, torch2fmodel 0.9.6, torchzimtohrli from the commit |

**An earlier launch scored nothing.** At 02:21:26 UTC that day we launched the same
command and commit on a smaller box, to test the download. We stopped it 40 seconds into
the job, after at least 75 of 284 files. We posted the last protocol amendment at
02:24:14 UTC, saying that no real audio had been downloaded. The log records durations,
not clock times. They put the start of the job at about 02:24:11 to 02:24:13, and the
download after that, by 02:24:39. An install and a self-check came first, so the download
probably began after the amendment, but the log does not prove it.

**The scorer's source has changed since.** The run came before
[a faster CPU gradient](https://github.com/turian/torchzimtohrli/pull/433), whose tests
found gradients bitwise equal to the old ones. We have not repeated the experiment with it.

A repeat checks this result. It is not new evidence, and choosing a method by its
held-out scores would spoil these recordings for that purpose.
[`stage.py`](stage.py) fetches and cuts the recordings, [`descend.py`](descend.py)
defines the arms and measures, and [`study.py`](study.py) tunes, runs and applies the
rules.

## Which study comes next?

We have built, but not yet run, a second study on freely licensed
[FSD50K](https://zenodo.org/records/4060432) recordings. It addresses three limits
above: few recordings, learning rates at the edge of the range and mostly synthetic
damage. It holds out 400 clips of two seconds, each from a different Freesound
uploader, and half of its damage comes from MP3, AAC and Opus.
[`fsd50k.py`](fsd50k.py) chooses the clips and writes their credits,
[`fsd50k_study.py`](fsd50k_study.py) holds the decision rules, and
[`fsd50k_modal.py`](fsd50k_modal.py) runs them on Modal and lists the commands. We
publish the protocol before this study scores any clip. FSD50K is by Eduardo Fonseca,
Xavier Favory, Jordi Pons, Frederic Font and Xavier Serra, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each clip keeps its own licence.

## Data and credits

- **ODAQ v1:** [Torcoli et al., Fraunhofer IIS and Netflix](https://zenodo.org/records/10405774),
  described in [*ODAQ: Open Dataset of Audio Quality*](https://arxiv.org/abs/2401.00197)
  (ICASSP 2024).
- **Additional ratings:** [Dick et al., Ball State University](https://zenodo.org/records/13377284).

Both provide the listening data under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each processed recording
inherits the terms of its original, and some are CC BY-NC. We read both releases from
a [pinned mirror](https://github.com/turian/verifyzimtohrli/blob/main/docs/odaq.md) and
follow its rules. We publish averages only. The recordings and per-item results stayed
on the box and were deleted with it.
