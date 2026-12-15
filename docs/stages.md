# Which parts of the forward call take time?

We run the [synthetic workload](benchmark.md) through the installed functional
API once, then replay its operations in order on the same inputs. We require
every warmup and measured replay to reproduce every public channel distance
exactly. On an authorized worker with a pinned CUDA installation we run

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
uv run --locked --offline --no-sync python -I benchmarks/stages.py \
    --case checkpoint --batch 14 --channels 2 --device cuda --warmup 0 --repeats 1
```

We use `--device cpu` for CPU and increase `--repeats` for dispersion.
The default latency case exercises only one frame. We need the checkpoint
case to observe the alignment walk.

For a long run we add `--progress` to see the active stage and its provisional
elapsed seconds on standard error. We write these messages outside the timers.
Standard output contains one JSON record. Only a complete, checked run reports
`slowest_stage_by_median`. We break ties in execution order and exclude warmups.
We treat zero, negative or nonfinite elapsed time in any replay as a failed
measurement (`FAIL`, exit 1). An unavailable device blocks the run
(`BLOCKED`, exit 2). Neither outcome yields a stage ranking.

We time the input transfer, validation, lane concatenation, FIR and resonator
drive, filterbank, perceptual map and split, pair scaling, alignment, NSIM,
distance fold and return transfer. Alignment includes the local costs,
rolling matrix and path walk. NSIM includes the gather. The fold computes
one minus similarity, checks finiteness and restores the public shape.
We keep channels separate. CPU transfers can be no-ops.

We synchronize CUDA at both edges of each wall timer. We check stage dtype,
device and finiteness outside the timers. We report the extra peak allocated
CUDA bytes above each stage’s entry value, including temporary tensors.
CPU memory remains unmeasured here. The checks and barriers perturb execution,
so we use [separate measurements](measurement.md) for whole-call timing.
We make no claim about numerical agreement with Google, backward or speedup.

[Back to the development guide](omnibus.md)
