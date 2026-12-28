# Do these gradients improve freely licensed recordings?

We repeated [our ODAQ study](README.md) on 400 new recordings, with real codecs and more
learning rates. We published [the protocol](https://github.com/turian/torchzimtohrli/issues/426#issuecomment-8131325253)
before scoring any clip.

- **Passing 2f gradients through truncation is no better than the released gradient by our
  rule.** Its SNR advantage is below 0.3 dB, the smallest effect that we act on. On codec
  damage it is slightly negative. The 0.40 dB advantage on ODAQ did not repeat.
- **Adding Zimtohrli to a spectral loss does not help.** It lowered SNR by 0.11 dB on all damage,
  made no clear difference to SNR on codecs, and made band error worse.
- **Adding 2f to a spectral loss is not shown to help.**
- **We do not recommend the spectral loss alone either.** It lost 0.55 dB of SNR on codec damage.

We ran no listening test and trained no model. These results do not show how anything sounds.

## Which comparisons passed?

SNR gain is better when higher, and band error change when lower. Every condition had to hold on
all damage and on codecs alone. Brackets hold 98.75% intervals.

| Comparison | SNR, all damage | SNR, codecs | Band error, all damage | Band error, codecs | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| 2f straight-through minus released | +0.157 [+0.111, +0.192] | -0.057 [-0.139, -0.004] | -0.370 [-0.517, -0.208] | -0.121 [-0.329, +0.112] | Ruled out |
| 2f released + spectral minus spectral | -0.090 [-0.124, -0.058] | +0.276 [+0.240, +0.319] | +0.996 [+0.844, +1.160] | +1.040 [+0.817, +1.283] | Not shown |
| 2f straight-through + spectral minus spectral | +0.034 [-0.006, +0.073] | +0.395 [+0.340, +0.456] | -0.200 [-0.288, -0.116] | -0.435 [-0.564, -0.317] | Not shown |
| Zimtohrli + spectral minus spectral | -0.112 [-0.165, -0.068] | +0.070 [-0.000, +0.130] | +0.951 [+0.748, +1.178] | +1.314 [+0.999, +1.668] | Ruled out |

**Ruled out** means that the whole SNR interval is below 0.3 dB on all damage and on codecs.
**Not shown** covers everything else that did not pass. To pass, a comparison needed all of these:

- **Straight-through against released:** at least 0.3 dB more SNR with an interval above zero, and band error not shown to be worse.
- **A scorer + spectral against spectral:** at least 0.3 dB better on both measures, with both intervals clear of zero.
- **Both kinds:** the first arm also raises SNR on its own. We consider straight-through + spectral only if
  straight-through itself passes.

### What else do the comparisons show?

- **On codecs, straight-through 2f + spectral beat the spectral loss on both measures.** It
  still lost SNR there against the untouched audio, by 0.158 [0.081, 0.260] dB. We saw a similar
  pattern on ODAQ's own damage. It is not shown because it gained only 0.034 dB on all damage, lost SNR on
  codecs, and straight-through itself did not pass.
- **At equal learning rates, straight-through did better than released.** At 3e-4 it gained 0.372
  [0.323, 0.428] dB more SNR on all damage and 0.205 [0.156, 0.262] on codecs, with band error lower
  by 1.72 and 1.61 dB. At 1e-4 it gained only 0.116 [0.109, 0.124] and 0.013 [0.006, 0.020] dB, with band error
  lower by 0.82 and 0.83 dB. Each gradient at its own best rate is the fair comparison, and there
  the advantage mostly disappears. These intervals are 95%, and this decided nothing.
- **Both controls passed.** Following the waveform error raised SNR by 23.7 dB, and reversing it
  lowered SNR by 33.9 dB. So the procedure can detect a gain and a loss on these clips.

## How did each arm do?

These intervals are 95%. SNR gain in dB, higher is better:

| Arm | Learning rate | All damage | Codecs | Synthetic |
| --- | ---: | ---: | ---: | ---: |
| Spectral | 3e-4 | +1.010 [+0.960, +1.057] | -0.552 [-0.666, -0.452] | +2.573 [+2.486, +2.660] |
| 2f released | 1e-4 | +0.069 [+0.056, +0.080] | +0.035 [+0.030, +0.039] | +0.103 [+0.079, +0.123] |
| 2f straight-through | 3e-4 | +0.226 [+0.186, +0.260] | -0.023 [-0.085, +0.024] | +0.474 [+0.425, +0.515] |
| Zimtohrli | 1e-4 | +0.003 [-0.030, +0.030] | -0.015 [-0.061, +0.020] | +0.022 [-0.011, +0.049] |
| 2f released + spectral | 3e-4 | +0.920 [+0.871, +0.967] | -0.276 [-0.378, -0.190] | +2.116 [+2.028, +2.205] |
| 2f straight-through + spectral | 3e-4 | +1.044 [+1.000, +1.088] | -0.158 [-0.235, -0.094] | +2.246 [+2.156, +2.335] |
| Zimtohrli + spectral | 3e-4 | +0.898 [+0.832, +0.956] | -0.482 [-0.627, -0.357] | +2.279 [+2.190, +2.368] |
| Control: follow the waveform error | 1e-2 | +23.665 [+23.317, +23.993] | +22.892 [+22.439, +23.315] | +24.438 [+24.113, +24.747] |
| Control: the same, reversed | 1e-2 | -33.893 [-34.443, -33.380] | -37.766 [-38.473, -37.092] | -30.021 [-30.509, -29.549] |

Band error change in dB, lower is better:

| Arm | Learning rate | All damage | Codecs | Synthetic |
| --- | ---: | ---: | ---: | ---: |
| Spectral | 3e-4 | +0.088 [-0.314, +0.520] | +1.226 [+0.686, +1.802] | -1.050 [-1.340, -0.744] |
| 2f released | 1e-4 | +0.584 [+0.373, +0.817] | +0.463 [+0.210, +0.743] | +0.706 [+0.532, +0.897] |
| 2f straight-through | 3e-4 | +0.215 [-0.085, +0.539] | +0.342 [-0.034, +0.750] | +0.088 [-0.143, +0.339] |
| Zimtohrli | 1e-4 | +0.765 [+0.373, +1.187] | +0.647 [+0.145, +1.185] | +0.882 [+0.596, +1.193] |
| 2f released + spectral | 3e-4 | +1.083 [+0.666, +1.526] | +2.266 [+1.695, +2.885] | -0.100 [-0.381, +0.196] |
| 2f straight-through + spectral | 3e-4 | -0.112 [-0.478, +0.281] | +0.791 [+0.311, +1.310] | -1.016 [-1.284, -0.724] |
| Zimtohrli + spectral | 3e-4 | +1.039 [+0.548, +1.560] | +2.539 [+1.845, +3.278] | -0.462 [-0.772, -0.127] |
| Control: follow the waveform error | 1e-2 | -2.019 [-2.199, -1.828] | -0.415 [-0.762, -0.056] | -3.624 [-3.743, -3.505] |
| Control: the same, reversed | 1e-2 | +29.652 [+28.845, +30.477] | +35.786 [+34.693, +36.909] | +23.518 [+22.947, +24.097] |

Mean SNR gain in dB for each kind of damage:

| Arm | MP3 64 kbps | AAC 48 kbps | Opus 24 kbps | attenuation 6 dB | noise 20 dB | clipping 30% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spectral | -0.928 | -0.541 | -0.188 | +0.245 | +7.168 | +0.306 |
| 2f released | +0.034 | +0.043 | +0.027 | +0.001 | +0.301 | +0.008 |
| 2f straight-through | -0.113 | +0.041 | +0.004 | +0.161 | +1.194 | +0.067 |
| Zimtohrli | -0.011 | -0.075 | +0.041 | +0.021 | +0.030 | +0.014 |
| 2f released + spectral | -0.430 | -0.320 | -0.078 | +0.097 | +5.991 | +0.261 |
| 2f straight-through + spectral | -0.425 | -0.021 | -0.027 | +0.225 | +6.227 | +0.285 |
| Zimtohrli + spectral | -0.663 | -0.648 | -0.136 | +0.088 | +6.499 | +0.249 |

Mean band error change in dB for each kind of damage:

| Arm | MP3 64 kbps | AAC 48 kbps | Opus 24 kbps | attenuation 6 dB | noise 20 dB | clipping 30% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spectral | +1.459 | +0.475 | +1.743 | +0.041 | -4.836 | +1.644 |
| 2f released | +0.256 | -0.302 | +1.435 | +0.906 | -0.516 | +1.727 |
| 2f straight-through | -0.162 | -0.166 | +1.352 | +0.477 | -2.154 | +1.942 |
| Zimtohrli | +0.021 | +0.212 | +1.708 | +0.856 | -0.830 | +2.620 |
| 2f released + spectral | +1.850 | +1.781 | +3.166 | +1.800 | -3.983 | +1.884 |
| 2f straight-through + spectral | +0.324 | +0.315 | +1.733 | +0.276 | -4.816 | +1.492 |
| Zimtohrli + spectral | +2.057 | +2.173 | +3.388 | +1.398 | -4.836 | +2.052 |

Most of the spectral loss's gain comes from added noise. On all three codecs it lost SNR.

## Does a better score mean closer audio?

Not reliably. Changes over all damage, where a higher 2f score and a lower Zimtohrli distance
are better:

| Arm | 2f score | Zimtohrli distance | Own score improved, SNR fell | Own loss fell, error grew (steps) |
| --- | ---: | ---: | ---: | ---: |
| Spectral | +0.555 [-0.268, +1.338] | +0.001 [+0.001, +0.001] |  | 16% |
| 2f released | +4.964 [+4.519, +5.398] | +0.001 [+0.001, +0.001] | 9% | 9% |
| 2f straight-through | +26.121 [+24.533, +27.636] | +0.001 [+0.001, +0.001] | 17% | 13% |
| Zimtohrli | +0.069 [-0.951, +1.043] | -0.002 [-0.002, -0.002] | 17% | 20% |
| 2f released + spectral | +2.954 [+1.983, +3.848] | +0.002 [+0.002, +0.003] | 9% | 14% |
| 2f straight-through + spectral | +27.461 [+26.086, +28.783] | +0.000 [+0.000, +0.001] | 21% | 14% |
| Zimtohrli + spectral | -4.411 [-5.897, -2.996] | -0.002 [-0.002, -0.002] | 15% | 22% |

Straight-through raised the 2f score by 26 points for 0.23 dB of SNR. On codecs it
raised the score by 30 points and SNR did not improve. There, 28% of its runs raised the score while SNR fell.
The first share counts whole runs and the second counts single steps.

**Zimtohrli's alignment path** changed 15.5 times in a 50-step run on average, and 20.7 times with the spectral loss added.

## What did we run?

- **Recordings.** 60 tuning and 400 held-out clips from the FSD50K evaluation split, each from
  a different Freesound uploader: 301 CC0 and 159 CC BY 3.0. We refused 198 clips that were too short
  and 10 that were too quiet.
- **Damage.** MP3 at 64 kbps, AAC at 48 kbps and Opus at 24 kbps make up half. The other half is
  6 dB attenuation, noise at 20 dB SNR and clipping at 30% of peak.
- **Runs.** 2,400 held-out runs of 50 Adam steps for each arm. No arm's best rate was at the edge of the range.
  No run had a zero or nonfinite gradient.
- **Opus shifts.** 27 held-out Opus clips matched best at a shift, 17 of them by one sample and
  the largest by 140. No MP3 or AAC clip did. Without those clips, or without Opus, all four verdicts are the same.
- **Second calculation.** A separate script computed the four comparisons from the saved rows. The
  differences agree to three decimals and the verdicts are the same.
- **Learning rates.** The waveform control first chose the highest rate, 1e-2, so we also tried 3e-2 as
  planned. It kept 1e-2.
- **Restart.** The first launch stopped during tuning. We resumed the same
  commit from its 128 saved shards. No held-out clip had been scored.

| Item | Value |
| --- | --- |
| Commit | [`69562d6`](https://github.com/turian/torchzimtohrli/commit/69562d65f52a529a70f9588af09b8ad2cb54dfbf) |
| Date | 2026-12-27 |
| Versions | PyTorch 2.14.1+cu130 on L4 GPUs, torch2fmodel 0.9.8, torchzimtohrli from the commit |
| Cost | $11.59 billed by Modal that day, including rehearsals and review |

## Limits

- **Lossy originals.** Freesound accepts MP3 and Ogg uploads, so some originals may carry codec damage.
- **Sound events.** The clips are mostly short sound events, with little speech or music.
- **Tuning on SNR.** We chose learning rates by SNR, one of the two outcome measures, on separate clips.
- **One setup.** Two seconds of mono audio, 50 Adam steps, one spectral loss and one bit rate for each codec.

## Data and credits

[`fsd50k-data`](fsd50k-data) holds one row for each clip, arm, learning rate and kind of damage, for
[held-out](fsd50k-data/fsd50k-held-out.csv.gz) and [tuning](fsd50k-data/fsd50k-tuning.csv.gz) clips.
[`credits.csv`](fsd50k-data/credits.csv) names the author, licence and Freesound page of every recording,
and our changes to it. For one CC0 clip we leave out the author's name, because it is contact details.

FSD50K is by Eduardo Fonseca, Xavier Favory, Jordi Pons, Frederic Font and Xavier Serra, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We used a selection and altered the audio.
The authors do not endorse this work. Paper:
[FSD50K: An Open Dataset of Human-Labeled Sound Events](https://arxiv.org/abs/2010.00475).
