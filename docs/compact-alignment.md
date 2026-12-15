# How much prefix storage does the forward walk need?

We compare two development implementations of the
[Google walk](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L545-L622).
Both receive the same binary64 local costs. We fill one complete prefix
grid and walk it from the origin. In the second implementation we reuse
diagonal $k-2$ as soon as we have read its predecessors. We can then
advance every lane at $i+j=k-2$ using diagonals $k-1$ and $k$. When both
axes have at least two frames, this saves one prefix buffer relative to
the [waveform scorer](alignment.md).

For $L$ lanes on an $M$ by $N$ grid we retain $8LMN$ input bytes in both
runs. The full prefix grid costs $8LMN$ bytes. When both axes have at least
two frames we allocate $16L\min(M,N)$ bytes for both compact diagonals and reserve
$M+N-1$ coordinate pairs per lane in either implementation. If either axis
has one frame, the origin already lies on the stopping edge. We reserve
just one pair and skip both compact buffers.

On each anti-diagonal $i+j=k$, either coordinate uniquely identifies a
cell. We index by column when the grid is taller than it is wide. In this
case advancing the reference keeps the same slot and advancing the
estimate increments it. We retain the original tie priority. Simply
transposing the inputs and reversing the output coordinates would give
the estimate priority on an axial tie.

We store both diagonals in one allocation. For two lanes on a $31$ by
$2$ grid this takes 64 bytes, compared with 992 bytes for row indexing.
We check the largest binary64 backing allocation visible to Torch on CPU
outside the input storage, with the audit grid disabled. In a separate
run we compare every prefix with the production trace. The largest
individual allocation does not measure total peak memory.

With $P$ reserved pairs per lane, the coordinates and lengths together
take $8L(2P+1)$ bytes. We compare the backing storage of each returned
tensor with the [production walk](../src/torchzimtohrli/_alignment.py)
in both orientations. For example, a single lane on a $1$ by $681$ grid
needs 24 bytes. A one-pair view into a longer allocation still retains
the entire buffer, so we check its bytes as well as its shape and values.
We report the observed total as `path_and_length_bytes` outside timing.
These counts exclude temporary vectors and allocator overhead. We disable
autograd for the discrete walk. We measure no backward graph or waveform
processing here.

On a worker with the dependencies staged we run the following commands.

```sh
uv run --locked --offline --no-sync python -m pytest -q tests/test_compact_alignment.py
uv run --locked --offline --no-sync python -m benchmarks.compact_alignment --device cpu --lanes 14 --rows 681 --cols 681 --repeats 3
```

We bound the [prototype](https://github.com/turian/torchzimtohrli/issues/17)
to these two layouts. We can repeat with one lane, 64 frames per axis or
an authorized CUDA worker using `--device cuda`. We time resident inputs
through path extraction, synchronize CUDA before and after each call, and
check every result outside timing. The CUDA peak measures extra allocated
bytes above the resident baseline, including warmup. We require exact
agreement with a scalar replay on the small test grids. We leave the
scoring code and performance claims unchanged.

## A change of edge with the same path length

We use [one-bin frame sequences](../tests/test_compact_alignment.py)
$(0,1,1,0)$ and $(0,1,2)$. At $(2,1)$ the right successor costs the
diagonal discount $q$, the down successor costs $1$ and the diagonal
costs more than $1$. The walk ends at $(2,2)$. Setting $q=1$ ties the
two axial costs, so the walk ends at $(3,1)$ instead. Both paths have
four points. We check the ordered coordinates alongside an axial tie and
a shorter three-way tie in the same batch. We restore the discount and
compare reordered and duplicated lanes with the production walk.
