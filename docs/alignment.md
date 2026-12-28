# Which frames enter the similarity calculation?

We follow the [pinned frame cost](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L103-L141)
and [prefix recurrence and walk](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L545-L622).
Each lane is one pair of channels. For scaled frames $a_i$ and $b_j$,
we subtract in binary32, widen to binary64, square and sum over bins.
We raise that sum to $p$, the binary32 rounding of 0.32264042946823823.
We call this local cost
$d_{ij} = \left(\sum_k (a_{i,k}-b_{j,k})^2\right)^p = \|a_i - b_j\|_2^{2p} \approx \|a_i - b_j\|_2^{0.64528}$,
a powered Euclidean norm (distinct from an $L_p$ norm).

We set $C_{00}=0$ and the remaining top and left borders to the largest
finite binary64 value. For positive $i,j$ we compute

$$
C_{ij} = \min\left(C_{i-1,j-1} + 0.90394786214451761\,d_{ij},
\min(C_{i-1,j}, C_{i,j-1}) + d_{ij}\right).
$$

We start at the origin and select the successor with the smallest **prefix**
cost. On ties we prefer advancing both indices, then the reference alone,
then the estimate alone. We include the first point on the last row or
column and stop there. A singleton dimension gives the origin alone.

Equal frame costs must compare equal wherever they sit in a tensor. Torch’s
contiguous CPU `pow` rounds some values differently in its SIMD loop and in
the leftover elements. That broke ties between quiet repeated frames, so three
copies of one pair in a batch could score 0.0326 and 0.0338. On CPU we evaluate
the power on strided memory, where Torch calls `std::pow` for every element.

The order of the 128 additions can also change the last bit of a cost and break
a tie. On CPU we add in the order of Google’s SSE2 build: every fourth square
goes to one of four totals $t_0,\ldots,t_3$, then we form
$(t_0+t_2)+(t_1+t_3)$. Google’s other builds can differ. SSE4 and 128-bit NEON
use the same order, AVX2 keeps eight totals and AVX-512 keeps sixteen. CUDA
adds in the same order: a small kernel on the fused route and ordinary Torch
additions elsewhere. The CUDA power can still differ from the CPU power in the
last bit of an equal sum, so CPU and CUDA can take different paths through a
[tie](https://github.com/turian/torchzimtohrli/issues/491). That can change the
score too. When we supplied spectrograms made of repeated frames, an L4 took
another path than the CPU on 28 of 10,159 pairs and the score moved by up to
8.85 × 10⁻³. The CPU agreed with Google on all 28. We know of no waveform whose
score changes for this reason, and none of the 1,296 that we compared on both
devices in the same search did.

For example, take one-bin frames $a=(0,0,8)$ and $b=(0,0,0)$, already
scaled. From $(1,1)$ we choose $(1,2)$ at zero cost and stop. Tracing back
from $(2,2)$ includes the unmatched 8. This [independent alignment
probe](https://github.com/turian/verifyzimtohrli/issues/7) distinguishes
two routes even when an application only returns one number. We do not
assume these supplied frames arise from waveforms.

Stopping at the first edge is a choice of this walk, which we reproduce from
Google’s implementation. It is not part of dynamic time warping, whose usual
path joins both corners. It can also matter on audio. In a [native
example](https://github.com/turian/verifyzimtohrli/issues/187#issuecomment-7749223502)
removing a late impulse left a dissimilarity of exactly zero in both Google’s
C++ and torchzimtohrli, while a forced diagonal path did not. We have not
measured whether that difference is audible.

## Does every time window have an aligned step?

No. During inference a pair can have a valid distance and no aligned steps
in its last reference window. For a question about reference time, we keep
that clock for every pair. We report the count with each window and mark
an empty window as missing. A zero distance would imply a comparison.

Here we divide one second into 16 equal windows. We label frame `i` by
sample `564 * i` on its own clock. A step can repeat one index. We count
every valid step once and exclude padding. We request the
[alignment](api.md#inspecting-the-alignment) along with the usual scores.
This option requires 0.9.6 or later.

```python
import math
import torch
from torchzimtohrli import zimtohrli_details

t = torch.arange(48_000, dtype=torch.float64) / 48_000
x = (0.5 * torch.sin(2 * math.pi * (300*t + 3200*t*t))).float()
y = torch.nn.functional.pad(x[:-4096], (4096, 0))
ref, deg = torch.stack([x, x, y]), torch.stack([x, y, x])
details, alignment = zimtohrli_details(
    reference=ref, degraded=deg, return_alignment=True
)
windows = alignment.windows(16, clock="reference")
missing = ~windows.has_steps
print(alignment.lengths[:, 0].tolist())       # [86, 92, 92]
print(alignment.last_frames[:, 0].tolist())   # [[85, 85], [78, 85], [85, 78]]
print(windows.step_counts[:, 0, -1].tolist()) # [6, 0, 7]
print(windows.visited_frames[:, 0, -1].tolist()) # [6, 0, 6]
print(windows.mean_similarity[1, 0, -1].item()) # nan
later = alignment.windows(16, clock="later")
print(later.step_counts[:, 0, -1].tolist())   # [6, 7, 7]
```

The final window begins at sample 45,000 and contains frame labels 80–85.
With the delay, the walk ends at (78, 85). Using the later of the two
timestamps puts seven steps in the last window, all paired with reference
frames 73–78. That convention describes progress along the joint path.
It cannot establish reference coverage. We keep the whole-clip distance.

Scoring a pair alone or in a batch gives the same path, lengths and distance
bit for bit on the witness above, and we check them for exact equality. We
compare `step_similarity` with an absolute tolerance of 10⁻⁶ and do not
promise identical bits for it. On CPU with Torch 2.14.1 we did get identical
bits on 60 generated lanes. We did not run that comparison on CUDA.

These labels only locate aligned contributions. Filters overlap, peaks
depend on the whole clip and [NSIM](nsim.md) uses trailing context. For
physical changes in a specific interval we can also measure the mean
squared difference of the original aligned samples there. Scoring each
crop independently changes the model context.

## Can rounding change the path, and does the score move?

Yes. On generated audio it was rare, and most changes barely moved the score.
A few moved it by several percent or more. Two builds can compute slightly different
prefix costs. If the two cheapest successors are close enough, they can choose
different steps. We compare the gap between them with **twice** a bound on the
cost difference, because one cost can rise while the other falls. A larger gap
guarantees the step, assuming each binary64 power is accurate to four units in
the last place on both sides. A smaller one is inconclusive: the step may still
agree.
This is the condition in the verifier's
[stability theorem](https://github.com/turian/verifyzimtohrli/blob/v0.9.5/VerifyZimtohrli.lean#L1426-L1438),
which models costs as whole numbers, assumes one bound for the grid and leaves
that bound to us. We apply it step by step, with the largest bound among the
three successors.

We scored 162 generated two-second pairs on CPU. They combine six kinds of
sound with nine changes such as noise, delay, filtering and dropouts. We then
recomputed their features with a small numerical change and compared the 35,655
steps. For the proven column we measure how far each feature frame moved and
carry that through the recurrence. For the last column we use the largest cost
difference we observed on that pair.

| What we changed | Paths changed | Pairs we cannot guarantee, proven bound | Same, observed difference |
| --- | ---: | ---: | ---: |
| Nothing. We allow only for rounding in the costs | not applicable | 3 | 3 |
| One rotation cosine, by one binary32 step | 0 | 66 | 6 |
| Sine and cosine computed in binary32 (15 coefficients) | 0 | 92 | 10 |
| Every feature, randomly by up to 2⁻²³ of its value | 3 | 40 | 15 |
| The same, up to 2⁻¹⁶ | 4 | 145 | 95 |
| The same, up to 2⁻¹² | 22 | 162 | 143 |

- **If two devices compute the same features,** we can guarantee every path
  except on three pairs. There the dropouts fell in digital silence, so both
  waveforms are identical. All 107 open choices are exact ties and either choice
  scores zero.
- **Slightly different features.** The proven bound is too loose to be useful for
  most pairs. It reached 0.75 where the costs differed by at most 0.0014.
  An inconclusive result here mostly describes the bound.
- **The three changes at 2⁻²³** are those same identical pairs. We perturbed
  equal frames independently, which a deterministic scorer does not do.
  The scores stayed at zero.

**Longer clips leave more choices open.** On ten-second versions of the same
162 recipes (174,976 steps) the coefficient changes still changed no path.
With binary32 sine and cosine we could not guarantee 140 pairs with the proven
bound, or 58 with the observed difference. Jitter of 2⁻¹⁶ changed 10 paths and
2⁻¹² changed 49.

### How far does the score move?

On the two-second pairs we forced the second-cheapest step at each pair's five
smallest gaps and then followed the usual rule. The score usually barely moves,
with occasional large exceptions.

| | Median | 90th percentile | Largest |
| --- | ---: | ---: | ---: |
| Absolute change | 0.000012 | 0.000072 | 0.0068 (0.0508 to 0.0440) |
| Relative change | 0.3% | 9% | 7.5 times, from a score near zero |

On the ten-second pairs the median was 0.000002 and the largest change 0.00097.
Forcing every inconclusive step, one at a time, gave a largest change of 0.0069
(0.0381 to 0.0450).

Two earlier builds changed a path on real numerical differences. On
[an offset pulse train](https://github.com/turian/verifyzimtohrli/issues/199)
an old A100 build took one extra step and returned 0.000492 instead of 0.000521.
The gap there was 0.000038, and forcing that step on CPU reproduces the A100
score. On [a pair of sparse impulses](https://github.com/turian/torchzimtohrli/issues/180)
one binary32 step in a spectral peak moved the score from 0.0136 to 0.0096.
We fixed both causes. A tolerance on the score alone would miss a path change
that leaves the score equal, so we compare paths directly.

### How closely do we match Google?

Closely, but not bit for bit. Google's own SSE2 and AVX2 builds round differently,
and so does PyTorch on different CPUs. We compared our CPU scorer with Google's
SSE2 build. We compiled it with Clang (through Zig) and glibc's math functions,
not with the verifier's pinned GCC image. It matched the paths and scores of all
28 pairs recorded from that image.

| Generated pairs | Pairs | Paths changed | Largest score difference |
| --- | ---: | ---: | ---: |
| Ordinary, one second | 576 | 0 | 1.2 × 10⁻⁷ |
| Constructed so that two paths tie | 4,096 | 1 | 0.0008 |

When two paths tie exactly, a last-bit difference can select the other one. The
one path changed with PyTorch's AVX2 and AVX-512 code, and none changed without
vector code. Google's AVX2 build also left the SSE2 path on that pair, and our
AVX2 and AVX-512 scores matched it. With contraction on, Google's AVX2 build
changed 19 paths. We know of no recording that triggers this, but we tested none.
The tied pairs come from `tied_recipe` in
[a separate change](https://github.com/turian/torchzimtohrli/pull/445).

On an unchanged path, the largest CPU difference we know of from Google's SSE2
build is 3.0 × 10⁻⁷, on a
[271-sample pair](https://github.com/turian/verifyzimtohrli/issues/518). From
Google's AVX2 build it is 4.2 × 10⁻⁷, on an ordinary pair. The verifier's [budget notes](https://github.com/turian/verifyzimtohrli/blob/main/docs/budgets.md#frontend-simd-fma-and-glibc-trig-rounding-floor)
list the causes. We have not measured CUDA on the tied pairs, or a Google build
on musl or macOS.

### What this means in use

From these results we expect path changes from rounding to matter little when
averaging many clips. We have not tested that on recorded audio. To compare one
clip exactly across devices or versions, compare the
[returned alignment](api.md#inspecting-the-alignment) along with the score, or
keep the device and version fixed. Both real examples above use sparse or
periodic impulses.

The path-change rates in the first table describe generated audio on one CPU
build. We did not run a GPU or Google's scorer for them. In a [separate weekly check](https://github.com/turian/torchzimtohrli/actions/runs/50873204009)
all 99 channel paths matched Google's on generated pairs, although ten of the
scores were not bit-identical. On a Linux devbox we repeat
the measurement with `make decision-margins`, adding
`MARGIN_ARGS=--samples=480000` for the longer clips. The
[regression checks](../tests/test_decision_margins.py) cover ties, equality at
twice the bound, a planted flip and an unchanged score on a changed path.

## Rolling storage

On anti-diagonal $k=i+j$ we need only $k-1$ and $k-2$ for the recurrence.
Once $k$ is ready, all three successors of every position on $k-2$ are
known. We advance the lanes at those positions. A diagonal move increases
$i+j$ by two, so that lane waits one iteration. The loop bounds depend
only on shape. We never read a lane's position back to Python. We mask the
unused path suffix in [NSIM](nsim.md) and preserve the continuous features
for backward through the gathered coordinates.

In eager PyTorch, with $L$ lanes, $M$ reference rows, $N$ estimate rows and $D$ bins,
we evaluate all $(M-1)(N-1)$ interior cells per lane. Three binary64
diagonals need $24LM$ bytes. Our largest widened difference tensor needs
at most $8LD\min(M,N)$ bytes. The padded coordinates need at most
$16L(M+N-1)$ bytes. These bounds exclude input storage, other arithmetic
temporaries, allocator overhead and the rest of the scorer.

## CUDA inference

For [fused scoring](api.md#automatic-execution) with equal lengths and
128 bins, one kernel fills a binary64 grid of local costs from the float32
frames, one thread per cell. One CUDA block per lane then
computes the prefixes and walks forward, keeping three diagonals in
34,728 bytes of shared memory per block. We disable multiply-add contraction
so the discounted product rounds before the addition. We retain the same
tie order and stop at the first edge. These rules assume finite costs. The
kernel takes the smaller cost with `fmin`, which ignores a NaN operand,
while the rolling PyTorch walk takes it with `torch.minimum`, which keeps
it. A NaN cost could therefore send the two walks along different paths.

For $F$ frames we limit each walk grid to $L_c F^2 \leq 64 \times 681^2$
cells before allocation. When a legal batch of $L$ lanes exceeds that
per-launch budget but a single lane still fits, we split the lanes into
the fewest balanced chunks of at most $L_c$ lanes that satisfy the same
cap, release each grid before the next chunk, and concatenate the paths
and lengths. The kernel fills each grid from the float32 frames, without another copy of them. We keep
the eager route for singleton grids, larger single-lane grids, inputs
above 28 lanes beyond 681 frames, gradients that do not use the
[CUDA gradient kernels](filterbank.md#cuda-backward), and other layouts.
For example, at 1,030 or 1,447 frames we split 28 lanes into two 14-lane
CUDA walks. The 681- and 1,447-frame limits are the
[input limits](../README.md#inputs-and-limits) of 384,000 and 816,000 samples,
at one frame per 564 samples rounded up.

## Checking the walk

We compare the rolling implementation with a full row-major scalar grid in
`uv run --locked pytest tests/test_alignment.py`. For small diagnostic
inputs, `_alignment.alignment_trace(a, b)` retains the local and cumulative
grids, paths, valid lengths and ordered successor costs. We inspect the
first different successor and the gap between the two cheapest choices.
A zero gap marks a tie. NaN marks an unused local border or a position
without successors in this trace.

We first calculate the local costs independently from the frames. We then
replay the rolling implementation’s exact local costs in the row-major
recurrence. This second comparison isolates the walk from rounding in the
feature reduction. We require identical prefix costs, ordered successor
triples, margins and coordinates for this replay. We include singleton
grids and repeated frames in both orientations of a rectangular grid.

One binary32 step can change the selected axis. With $a=(0,0,4)$ and
$b=(0,3,1)$, the two axial costs tie at $(1,1)$ and we choose $(2,1)$.
Replacing the last estimate by $1-2^{-24}$ makes $(1,2)$ cheaper by
about $3.85\times10^{-8}$. As a planted mistake, we deliberately round the
interior prefix costs to binary32 before walking. That restores the tie, and
our transition check rejects the changed successor at $(1,1)$.

We compare the walk kernel with eager Torch, and time both, on a staged CUDA
worker from the checkout. `--batch` takes 16 or 32 stereo pairs.

```sh
uv run --locked --offline --no-sync python -m benchmarks.cuda_walk --batch 16
```

A missing device, or an environment that cannot compile the kernel, prints
`BLOCKED` and exits 2.

With `tests/test_cuda_walk.py` we compare every CUDA prefix on supplied
costs, then check the path on supplied frames. We shift one reversal
index to break an axial tie, check that the next coordinate changes in
only one lane and restore the original path. Torch reduction order and
power evaluation may differ from Highway's runtime SIMD dispatch. The small
scalar checks cannot establish native path agreement, a speedup or a
measured memory ceiling. Those require the [reference traces](https://github.com/turian/verifyzimtohrli/issues/7),
[CPU corpus](https://github.com/turian/torchzimtohrli/issues/21) and
[device measurements](https://github.com/turian/torchzimtohrli/issues/11).
