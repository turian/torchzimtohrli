# Which parts of the forward call take time?

We run the [synthetic workload](benchmark.md) through the installed functional
API once, then replay its stages in order on the same inputs. The replay runs eager PyTorch, and on a CPU
the same C loops as the public call. We require
every warmup and measured replay to reproduce every public channel distance
exactly. On an authorized worker with a pinned CUDA installation we run

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
uv run --locked --offline --no-sync python -I benchmarks/stages.py \
    --case checkpoint --batch 14 --channels 2 --device cuda --warmup 0 --repeats 1
```

On CUDA the public control and the replay run different code. The public
call uses `backend="auto"` under inference mode. From 4,096 samples on a
supported installation it selects the fused front-end kernels, and it may
use the compiled alignment walk. The replay always runs the eager PyTorch
front end and alignment. Its `drive`, `filterbank` and `alignment` times
therefore do not describe the public call. The exact distance agreement
we require compares the two results, not their speed. We have not run the
checkpoint case on a GPU to check this agreement there.

We use `--device cpu` for CPU and increase `--repeats` for dispersion.
The default latency case exercises only one frame. We need the checkpoint
case to observe the alignment walk.

For a long run we add `--progress` to see the active stage and its provisional
elapsed seconds on standard error. We write these messages outside the timers.
Standard output contains one `stages-v1` JSON record. We keep new fields
additive so a reader can ignore unfamiliar fields. We treat a field absent
from an older record as unobserved.

| Field | What we record |
| --- | --- |
| `observation_origin` | We mark the overall timing and each timed stage `diagnostic_replay`. |
| `public_control_origin` | We mark `channel_distances` as `executed_public_call` only after the public control returns and passes validation. |
| `progress` | Whether we requested provisional messages on standard error. |
| `input_pcm_agreement` | `EXACT` when the host PCM matches both ordered hashes per pair before scoring and after the public call, each warmup and every measured replay. |
| `public_channel_agreement` | `EXACT` when every replay matches every channel distance from the public control. |
| `slowest_stage_by_median` | The largest median wall time among stages, excluding warmups. We break ties in execution order. |

We check the generated PCM shape, contiguous binary32 layout, sample range
and hashes outside the timers. Invalid or changed control inputs, changed
channel distances and zero, negative or nonfinite intervals fail the run
(`FAIL`, exit 1). An unavailable device or unsupported workload blocks it
(`BLOCKED`, exit 2). We report agreement and a ranking only on success.

We time the input transfer, validation, lane concatenation, FIR and resonator
drive, filterbank, perceptual map and split, pair scaling, alignment, NSIM,
distance fold and return transfer. Alignment includes the local costs,
rolling matrix and path walk. NSIM includes the gather. The fold computes
one minus similarity, checks finiteness and restores the public shape.
We keep channels separate. CPU transfers can be no-ops.

The three source digests cover different files. `stages_sha256` hashes
`benchmarks/stages.py`. `harness_sha256` hashes `benchmarks/measure.py`, which
supplies the inputs and the public control. `scorer_sha256` hashes the names
and contents of the top-level Python files of the installed `torchzimtohrli`
package, including `_cuda_fused.py` with its CUDA kernel source. None of the
three covers Torch's compiled libraries or identifies the wheel, so we need
the wheel digest as well. In a `benchmarks/measure.py` record,
`harness_sha256` covers that one file.

We synchronize CUDA at both edges of each wall timer. We check stage dtype,
device and finiteness outside the timers. We report the extra peak allocated
CUDA bytes above each stage’s entry value, including temporary tensors.
CPU memory remains unmeasured here. The checks and barriers perturb execution,
so we use [separate measurements](measurement.md) for whole-call timing.
We use the [recurrence diagnostic](recurrence.md) to inspect filterbank
drift on an excerpt of a supplied pair. We make no claim about numerical
agreement with Google, backward or speedup.

[Back to the development guide](omnibus.md)
