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

For example, take one-bin frames $a=(0,0,8)$ and $b=(0,0,0)$, already
scaled. From $(1,1)$ we choose $(1,2)$ at zero cost and stop. Tracing back
from $(2,2)$ includes the unmatched 8. This [independent alignment
probe](https://github.com/turian/verifyzimtohrli/issues/7) distinguishes
two routes even when an application only returns one number. We do not
assume these supplied frames arise from waveforms.

## Does every time window have an aligned step?

No. During inference a pair can have a valid distance and no aligned steps
in its last reference window. For a question about reference time, we keep
that clock for every pair. We report the count with each window and mark
an empty window as missing. A zero distance would imply a comparison.

Here we divide one second into 16 equal windows. We label frame `i` by
sample `564 * i` on its own clock. A step can repeat one index. We count
every valid step once and exclude padding. This development example uses
the private `_diagnose` helper on a mono batch. The public
[`zimtohrli_details`](api.md) result has no alignment fields.

```python
import math
import torch
from torchzimtohrli._api import _diagnose

@torch.no_grad()
def support(reference, degraded):
    # [batch, samples] at 48 kHz, with equal lengths
    d = _diagnose(reference[:, None, :], degraded[:, None, :])
    steps = torch.arange(d.paths.size(1), device=d.paths.device)
    valid = steps[None, :] < d.lengths[:, None]
    lanes = torch.arange(d.paths.size(0), device=d.paths.device)
    last = d.paths[lanes, d.lengths - 1]

    def counts(frame):
        window = frame * 564 * 16 // reference.size(-1)
        return torch.stack([(valid & (window == i)).sum(1) for i in range(16)], 1)

    return d.lengths, last, counts(d.paths[..., 0]), counts(d.paths[..., 1])

t = torch.arange(48_000, dtype=torch.float64) / 48_000
x = (0.5 * torch.sin(2 * math.pi * (300*t + 3200*t*t))).float()
y = torch.nn.functional.pad(x[:-4096], (4096, 0))
ref, deg = torch.stack([x, x, y]), torch.stack([x, y, x])
lengths, last, ref_counts, deg_counts = support(ref, deg)
missing = ref_counts == 0
print(lengths.tolist())         # [86, 92, 92]
print(last.tolist())            # [[85, 85], [78, 85], [85, 78]]
print(ref_counts[:, -1].tolist())  # [6, 0, 7]
print(deg_counts[:, -1].tolist())  # [6, 7, 0]
```

The final window begins at sample 45,000 and contains frame labels 80–85.
With the delay, the walk ends at (78, 85). Using the later of the two
timestamps puts seven steps in the last window, all paired with reference
frames 73–78. That convention describes progress along the joint path.
It cannot establish reference coverage. We keep the whole-clip distance.

These labels only locate aligned contributions. Filters overlap, peaks
depend on the whole clip and [NSIM](nsim.md) uses trailing context. For
physical changes in a specific interval we can also measure the mean
squared difference of the original aligned samples there. Scoring each
crop independently changes the model context.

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
128 bins, we reverse the active estimate frames once. We fill a binary64
grid of local costs one diagonal at a time. One CUDA block per lane then
computes the prefixes and walks forward, keeping three diagonals in
34,728 bytes of shared memory per block. We disable multiply-add contraction
so the discounted product rounds before the addition. We retain the same
tie order and stop at the first edge.

For $F$ frames we limit each walk grid to $L_c F^2 \leq 64 \times 681^2$
cells before allocation. When a legal batch of $L$ lanes exceeds that
per-launch budget but a single lane still fits, we split the lanes into
the fewest balanced chunks of at most $L_c$ lanes that satisfy the same
cap, release each grid before the next chunk, and concatenate the paths
and lengths. The reversed copy uses $4L_c(F-1)D$ bytes per chunk. We keep
the eager route for singleton grids, larger single-lane grids, inputs
above 28 lanes beyond 681 frames, gradient tracking and other layouts.
For example, at 1,030 or 1,447 frames we split 28 lanes into two 14-lane
CUDA walks.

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

With `tests/test_cuda_walk.py` we compare every CUDA prefix on supplied
costs, then check the path on supplied frames. We shift one reversal
index to break an axial tie, check that the next coordinate changes in
only one lane and restore the original path. Torch reduction order and
power evaluation may differ from Highway's runtime SIMD dispatch. The small
scalar checks cannot establish native path agreement, a speedup or a
measured memory ceiling. Those require the [reference traces](https://github.com/turian/verifyzimtohrli/issues/7),
[CPU corpus](https://github.com/turian/torchzimtohrli/issues/21) and
[device measurements](https://github.com/turian/torchzimtohrli/issues/11).
