# How much prefix storage does the forward walk need?

We compare two development implementations of the
[Google walk](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L545-L622).
Both receive the same binary64 local costs. We fill one complete prefix
grid and walk it from the origin. In the second implementation we reuse
diagonal $k-2$ as soon as we have read its predecessors. We can then
advance every lane at $i+j=k-2$ using diagonals $k-1$ and $k$. This saves
one prefix buffer relative to the [waveform scorer](alignment.md).

For $L$ lanes on an $M$ by $N$ grid we retain $8LMN$ input bytes in both
runs. Prefix storage costs $8LMN$ bytes for the full grid and $16LM$ for
the two buffers. Coordinates and lengths add $8L(2(M+N-1)+1)$ bytes.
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
agreement with a scalar replay on the small test grids. We check that
removing the discount changes a successor. We leave the scoring code and
performance claims unchanged.
