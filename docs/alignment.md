# Which frames enter the similarity calculation?

We follow the [pinned frame cost](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L103-L141)
and [prefix recurrence and walk](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L545-L622).
Each lane is one pair of channels. For scaled frames $a_i$ and $b_j$,
we subtract in binary32, widen to binary64, square and sum over bins.
We raise that sum to $p$, the binary32 rounding of 0.32264042946823823.
We call this local cost $d_{ij}$.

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

## Rolling storage

On anti-diagonal $k=i+j$ we need only $k-1$ and $k-2$ for the recurrence.
Once $k$ is ready, all three successors of every position on $k-2$ are
known. We advance the lanes at those positions. A diagonal move increases
$i+j$ by two, so that lane waits one iteration. The loop bounds depend
only on shape. We never read a lane's position back to Python. We mask the
unused path suffix in [NSIM](nsim.md) and preserve the continuous features
for backward through the gathered coordinates.

With $L$ lanes, $M$ reference rows, $N$ estimate rows and $D$ bins,
we evaluate all $(M-1)(N-1)$ interior cells per lane. Three binary64
diagonals need $24LM$ bytes. Our largest widened difference tensor needs
at most $8LD\min(M,N)$ bytes. The padded coordinates need at most
$16L(M+N-1)$ bytes. These bounds exclude input storage, other arithmetic
temporaries, allocator overhead and the rest of the scorer.

## Checking the walk

We compare the rolling implementation with a full row-major scalar grid in
`uv run --locked pytest tests/test_alignment.py`. For small diagnostic
inputs, `_alignment.alignment_trace(a, b)` retains the local and cumulative
grids, paths, valid lengths and ordered successor costs. We inspect the
first different successor and the gap between the two cheapest choices.
A zero gap marks a tie. NaN marks an unused local border or a position
without successors in this trace.

We restrict this prototype to those two layouts. Torch reduction order and
power evaluation may differ from Highway's runtime SIMD dispatch. The small
scalar checks cannot establish native path agreement, a speedup or a
measured memory ceiling. Those require the [reference traces](https://github.com/turian/verifyzimtohrli/issues/7),
[CPU corpus](https://github.com/turian/torchzimtohrli/issues/21) and
[device measurements](https://github.com/turian/torchzimtohrli/issues/11).
