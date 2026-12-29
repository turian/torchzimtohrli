# Interpreting a benchmark record

A `MEASURED` record means we completed this workload and repeated its channel
distances. [CUDA agreement](https://github.com/turian/torchzimtohrli/issues/22)
and [production speed](https://github.com/turian/torchzimtohrli/issues/11)
require separate evidence. The sections below say which code, settings and
CUDA environment produced a record and what its timers covered.

We run the [benchmark harness](benchmark.md) once per profile, device and
transfer scope. The same command emits both the observations and the settings
we need to interpret them. We match the recipe, ordered input hashes, shape,
thread budget and transfer scope before comparing timings.

## Which code and settings ran?

We hash `benchmarks/measure.py` as `harness_sha256`. The digest covers that
file alone, not the modules it imports, `compare_timings.py` or the other
runners. In Torch runs we record
the imported Torch version, its Git revision, the SHA-256 of
`torch.__config__.show()`, and the installed scorer version. To reproduce
`scorer_sha256` we visit the installed package’s top-level Python files in
filename order. For each file we append its UTF-8 filename, a zero byte
and the 32-byte SHA-256 of its contents to a running SHA-256. This binds
the current Python sources. We still need the archive digest to identify
a particular wheel. On a CPU `cpu_loops` lists the sample loops that ran:
`c` for the compiled ones, `torch` for those in PyTorch.

We record the actual output dtype, default dtype, inference mode,
ambient autocast and its configured dtype. The scorer disables autocast
during arithmetic. We read the [FP32 precision settings](https://docs.pytorch.org/docs/2.14/notes/cuda.html)
and deterministic algorithm and warning flags without changing them.
If a separately staged build lacks a precision setting, we record `null`.
We still require the supported pinned build for device qualification.
A setting describes permitted behavior. Seeing a CUDA matrix precision
mode does not establish that the scorer invoked a matrix kernel.

## Which CUDA environment ran?

We report the GPU model and compute capability. We keep three version
observations separate.

| Field | What we read |
| --- | --- |
| `torch_cuda_build` | The CUDA version used to build Torch. We retain it even when a CUDA request is blocked. The existing `cuda` field repeats it on CUDA runs. |
| `cuda_runtime_version` | On Linux we query [cudaRuntimeGetVersion](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART____VERSION.html) through the loaded Torch extension. The integer is 1000 times the major version plus 10 times the minor version. |
| `nvidia_driver` | We request only the driver release from [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/). We accept one consistent numeric release across the returned rows. |

We also record cuDNN version, precision, benchmarking and determinism.
Driver and runtime probes follow timing. A missing symbol or unavailable
driver query leaves the corresponding version `null`. We treat it as
unmeasured. We never substitute a build version for a missing observation.
A requested but unavailable CUDA device returns `BLOCKED` and exit 2.

## What did the timers and memory counters cover?

We use `time.perf_counter` and synchronize CUDA before and after each
timed call. In host scope the call includes the return transfer. In
resident scope we retrieve results after timing. We keep setup, first
call and repeated samples separate. The `staging_seconds` timer includes input
creation and hashing. The `setup_seconds` timer includes imports, hashing
the installed sources and Torch build settings, input preparation and the
initial device synchronization. None of these hashes enter the call timings.

We reset the [PyTorch allocator peaks](https://docs.pytorch.org/docs/2.14/cuda.html#memory-management)
before moving the inputs to CUDA. We report allocated and reserved
baselines and absolute peaks for the series, including the first call
and warmups. The post-run device free and total bytes describe the
whole device at one instant. They cannot determine our peak usage.

Parent peak RSS covers the process lifetime. On Linux parallel native
runs we also report the largest terminated child’s peak RSS. These peaks
can occur at different times. We never add them. Where available, the
cgroup peak includes file cache and other processes across its lifetime.
