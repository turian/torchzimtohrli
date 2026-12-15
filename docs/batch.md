# Eight-second batch regression

We check the [14-pair workload](https://github.com/turian/torchzimtohrli/issues/7)
through three public calls. We keep this forward regression separate from
[throughput measurement](benchmark.md) and independent CPU and CUDA qualification.

## Run on an approved worker

We run the short stereo control in ordinary CPU CI. It uses 1,044 samples,
one complete analysis block and the same 480-sample tail as the full input.
We select the two full cases explicitly on a worker with the dependencies
already staged.

```sh
TORCHZIMTOHRLI_FULL_BATCH=cpu uv run --locked --offline python -m pytest -q -s tests/test_batch.py::test_checkpoint_batch
```

For a separately authorized CUDA worker, we preserve its installed project,
pytest and CUDA-enabled Torch with `--no-sync`. The Linux lock selects CPU
Torch during a normal sync.

```sh
TORCHZIMTOHRLI_FULL_BATCH=cuda uv run --locked --offline --no-sync python -m pytest -q -s tests/test_batch.py::test_checkpoint_batch
```

An unset selector skips both full cases. An invalid selector fails. A
requested CUDA run without an available GPU reports `BLOCKED` and exits
unsuccessfully. We require two passing cases for each requested device.

## What can fail?

We construct signed, strided float32 views of shape `[14, C, 384000]`
at 48 kHz, with one or two channels. We repeat a waveform with different
estimate gains and offset the second channel. We compare the following
[public calls](api.md) on the same device.

1. We collect every channel from `distance_batch` with no reduction. We
   check a silent identity, an asymmetric stereo pair and the tail control.
   In pair 13, channel 0, only the final 448 estimate samples are active.
   The 32 quiet samples at the start of the last partial block keep the
   burst beyond the preceding block's 31-sample FIR lookahead. Dropping
   that block would make the pair indistinguishable from silent pair 0.
2. We rotate all pairs by one position, pass the predictions first to
   `zimtohrli`, undo the rotation and compare every channel to its original
   position. A mismatch index identifies the original pair and channel.
3. We replay pair 13 alone through `distance`. We check that every input
   word survived the three calls.

We require finite scores on the requested device. Within one device we
use the [short batch tests'](../tests/test_batch.py) absolute tolerance of
3 × 10⁻⁷ and zero relative tolerance. This checks the association of
outputs with inputs. A matching score can conceal a changed path. The
[CUDA checks](../tests/test_cuda.py) and [independent corpus comparison](https://github.com/turian/torchzimtohrli/issues/22)
have separate responsibilities.

## Read the result

Each full case prints a line beginning with `CHECKPOINT_BATCH ` followed
by JSON. We record the device, shape, Torch build, check stage, verdict,
channel distances and maximum absolute differences as they become available.
The process peak resident set includes the test harness, input copies and
earlier cases in the same process. For independent host peaks we run
`'tests/test_batch.py::test_checkpoint_batch[mono]'` and
`'tests/test_batch.py::test_checkpoint_batch[stereo]'` in separate commands.
We synchronize CUDA and reset allocator peak counters before constructing
each input. The allocated and reserved byte counts include test tensors.
Reserved memory may include cached blocks. These measurements describe
the regression process and do not establish a production memory limit.
