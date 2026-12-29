# Public API and runtime contracts

`zimtohrli(preds, target, fs=48_000)` returns `float32` dissimilarity scores on
the input device, where lower means perceptually closer. It and
`Zimtohrli(fs=48_000)(preds, target)` follow the PyTorch/TorchMetrics
**`(preds, target)`** convention. They take the predicted/degraded audio first
and the clean reference second (`higher_is_better=False`). For DSP workflows
that prefer explicit reference and degraded roles, we expose the strictly
keyword-only diagnostic helper
`zimtohrli_details(*, reference, degraded, fs=48_000, channel_dim=None, channel_reduction="mean", backend="auto", return_alignment=False)`.
It rejects positional arguments with `TypeError` and by default returns a typed
`ZimtohrliDetails(distance, mos, channel_distances, sample_rate)` named tuple.
These scores summarize whole pairs. Even with equal input lengths, alignment
can stop before one side reaches its last frame. We [check time-window
support](alignment.md#does-every-time-window-have-an-aligned-step) separately
and mark a window with no aligned steps as missing. We request the
[alignment](#inspecting-the-alignment) in the same scoring pass.
We also expose `zimtohrli_to_mos(distance)` for Google's approximate 1–5 MOS
curve from pinned `cpp/zimt/mos.h` (`bca3c9cd`).

We no longer export the legacy reference-first helpers `distance` and
`distance_batch` from top-level `torchzimtohrli`. They remain in internal
`torchzimtohrli._api` for repository tests and verification harnesses, without
a SemVer stability guarantee. See
the [0.9.3 to 0.9.4 migration table](../COMPATIBILITY.md#upgrading-from-093-to-094)
for the new argument order and channel reductions.

The functional API (`zimtohrli`, `zimtohrli_details`, `ZimtohrliDetails`, and
`zimtohrli_to_mos`) requires only PyTorch. `Zimtohrli` is imported lazily and
requires the optional `metrics` extra (`pip install "torchzimtohrli[metrics]"`).
Accessing `Zimtohrli` without `torchmetrics` installed raises
`ModuleNotFoundError` naming `torchzimtohrli[metrics]`.

```python
import torch
from torchzimtohrli import zimtohrli, zimtohrli_details, zimtohrli_to_mos

reference = torch.linspace(-0.75, 0.75, 96)
degraded = reference.roll(13) * 0.5
score = zimtohrli(degraded, reference, fs=48_000)
details = zimtohrli_details(reference=reference, degraded=degraded, fs=48_000)
assert score.shape == () and torch.equal(details.distance, score)
assert torch.equal(details.mos, zimtohrli_to_mos(score))

pairs_ref = torch.stack((reference, degraded))[:, None, :]
pairs_deg = pairs_ref.flip(0)
channels = zimtohrli(pairs_deg, pairs_ref, fs=48_000)
pooled = zimtohrli(pairs_deg, pairs_ref, fs=48_000, channel_dim=-2, channel_reduction="rms")
assert channels.shape == (2, 1) and pooled.shape == (2,)
```

## Inspecting the alignment

From 0.9.6, we accept `return_alignment=True` and return
`(details, alignment)`. Release 0.9.5 raises `TypeError` for this option.
We have not yet included the option or its result types in the interface we
plan to keep stable in 1.x. We do not export `ZimtohrliAlignment` or
`AlignmentWindows` from the top-level `torchzimtohrli` package. We receive them
as return values. The ordinary scores use the same alignment and reduction. The extra tensors
are detached and stay on the input device. For a channel score shape of
`[..., C]` we keep `C=1` even for mono. The padded path capacity `P` can
vary with input length. `valid_steps` and `last_frames` are properties, so
they do not appear when we unpack the tuple.

| Field | Shape | Meaning |
| --- | --- | --- |
| `lengths` | `[..., C]` | Number of valid steps including repeats |
| `paths` | `[..., C, P, 2]` | Ordered zero-based (reference, degraded) frame indices, padded with `(-1, -1)` |
| `valid_steps` | `[..., C, P]` | True only for the first `lengths` steps |
| `last_frames` | `[..., C, 2]` | Last valid pair of indices |
| `step_similarity` | `[..., C, P]` | Unclamped float64 mean of the 128 NSIM products per step, padded with NaN |
| `sample_count`, `hop_samples` | integers | Input samples per channel and the 564-sample spacing between frame labels |

We choose an explicit clock in `alignment.windows(count, clock=...)`.
We use `"reference"` or `"degraded"` for a given signal and `"later"` only
for joint progress, which assigns each step to the larger index.
We split the full duration into `count` equal half-open intervals, with
one to `sample_count` windows. Frame `i` belongs to interval
`(i * hop_samples * count) // sample_count`.

All window fields have shape `[..., C, count]`. We count repeated
assignments in `step_counts` and distinct frame labels in `visited_frames`.
We compare the latter with `total_frames` for partial coverage.
`total_frames` depends only on the sample count and `count`, so every row is a
view of the same `count` values, and writing to one row writes to all. We clone it before
writing. Each row sums to the number of frame labels.
`has_steps` means at least one step contributed. A window can have
no frame label at all when we choose very fine intervals.

`mean_similarity` averages the step similarities in each window. Empty
windows have NaN. To reproduce the per-channel reduction, weight nonempty
windows by step count, narrow the mean to float32, clamp it to [0, 1]
and subtract it from one. Regrouping additions can change rounding.
Use `details` for the original score and for channel pooling. A window
summary retains context from elsewhere in the clip. We have no calibration
for local perceptual quality.

## Automatic execution

We call `zimtohrli(preds, target)` on either device. The keyword-only
`backend="auto"` selects the forward CUDA kernels for complete waveforms
of at least 4,096 samples when the device, NVRTC bindings and PyTorch
loader support them. The stateful metric and reference-first helpers
share this selection. For ordinary reverse mode we select the forward
kernels and [two gradient kernels](filterbank.md#cuda-backward) from 256
samples. Both cases also take the [window sum kernel](nsim.md).
On CUDA we use ordinary PyTorch for smaller clips, for explicit
chunking, inside saved-tensor hooks and transforms, and for forward-mode
derivatives.

On a CPU, `backend="auto"` runs the two loops over the samples in
[compiled C](../src/torchzimtohrli/_cpu_loops.c) when nothing records a gradient. The wheel holds a small file each for Linux on
x86-64 and ARM, macOS on ARM and Windows on x86-64. The scores have the same bits as with
`backend="torch"`, which keeps the PyTorch loops. We also keep them for gradients, for tensor
subclasses, inside transforms and modes, and on other systems. `torch.set_default_device` counts as a mode. PyTorch
rounds `addcmul` once on some processors and twice on others, so we compare our C code with it once per
process and use the version that agrees. If neither does, we keep the PyTorch loops.
We never move a waveform to the CPU to select an implementation.

Inside six transforms, `torch.func.grad`, `vjp`, `jvp`, `jacrev`, `jacfwd` and `hessian`, ordinary
PyTorch also scores plain tensors that do not depend on the differentiated
variable. These transforms wrap every tensor created inside them, and a wrapper has
no memory for a kernel to read. On a T4 such a score of 48,000 samples took 12 s,
against 23 ms for a single call outside, where repeated calls took 12 to 14 ms. So
compute a constant score before the transform. Up to 0.9.7 these calls raised "Cannot
access data pointer of Tensor that doesn't have storage" from 4,096 samples.
`torch.func.vmap` alone wraps no plain tensors, so constant scores inside it still use
the kernels.

Inside `torch.func.functionalize`, alone or combined with these transforms, `zimtohrli`,
`zimtohrli_details`, `distance`, `distance_batch` and the metric give plain waveforms the same
score and gradient as outside it, on CPU and CUDA and at the same speed. Waveforms that a
transform wraps there, for example because the functionalized function takes them as arguments,
raise `RuntimeError` before we score, and waveforms that `vmap` maps raise its usual `ValueError`.
A backward pass inside it raises `RuntimeError` where we use the gradient kernels, on CUDA from
256 samples, and works elsewhere, including with `backend="torch"`. Up to 0.9.7,
CUDA scores of plain tensors from 4,096 samples
[ended all CUDA work in the process](https://github.com/turian/torchzimtohrli/issues/571),
and most other calls raised an unrelated PyTorch error.

A tensor subclass that keeps its data in other tensors has no address for a kernel. `"auto"` then uses
ordinary PyTorch, and `"cuda_fused"` raises before any kernel starts. Every kernel launch makes this check.

For a controlled comparison, `zimtohrli`, `zimtohrli_details`, and `Zimtohrli` accept
keyword-only `backend="auto"`, `backend="torch"` or `backend="cuda_fused"`.
`Zimtohrli(..., backend=...)` validates the choice eagerly. `"cuda_fused"`
requires CUDA. It rejects active gradient tracking and calls inside those six
transforms, unless `functionalize` is also active and the waveforms are plain. We use the CUDA bindings shipped with the tested
Linux `x86_64` PyTorch 2.14.1+cu130 environment and its private module loader.
We compile the three front-end kernels together and the
[alignment walk](alignment.md) separately, each on first use per device.
The first gradient call also compiles the two gradient kernels.
With a default install on Linux x86-64, the kernels need PyTorch 2.10.0 or later and Python below 3.15. Otherwise scores and gradients use the slower PyTorch operations without a warning.
All three modules target device SASS (CUBIN, `--gpu-architecture=sm_XY` via `nvrtcGetCUBIN`),
so a host driver older than the bundled NVRTC within the same CUDA major
release needs no PTX JIT step.

Before any module load, we compare `cuDriverGetVersion` against
`nvrtcVersion` and inspect `nvrtcGetSupportedArchs`. `backend="auto"` falls
back with a warning in four cases.

- The host driver is incompatible. This covers an older CUDA major release for
  SASS/CUBIN, an older major.minor release on PTX fallback, or an unreadable
  driver version.
- NVRTC does not support the GPU architecture (`sm_XY`).
- A non-OOM NVRTC compilation or module load failure occurs, for either the
  front-end, gradient, alignment walk or window sum kernels.
- The device, driver or NVRTC query itself fails, or NVRTC returns a malformed
  version.

In each case `backend="auto"` caches the first failure per normalized device, emits a
single `UserWarning` with the reason, and falls back cleanly to the eager
`"torch"` CUDA path. The warning names the driver version, NVRTC version and
architecture where we could read them. After a query failure it gives the
query's error instead. A failure that occurs once also stays cached until the
process restarts. Explicit
`backend="cuda_fused"` and direct private calls always raise a `RuntimeError`.
Set `TORCHZIMTOHRLI_STRICT_CUDA_FUSED=1` to make `backend="auto"` fail closed
with a `RuntimeError` instead of falling back, for example in CI or
verification. This covers gradients that would use the kernels as well as scores. Transient NVRTC/CUDA out-of-memory errors and runtime execution
errors always propagate without warning or cache poisoning.

We launch on the current stream. CUDA
graph capture (`torch.cuda.graph` and `torch.cuda.make_graphed_callables`) is
unsupported on every backend because scoring synchronizes with the host during
validation. Every public scoring entry point (`zimtohrli`, `zimtohrli_details`,
and `Zimtohrli`, along with the internal `_api.distance`, `_api.distance_batch`,
and `cuda_fused` entry
points) checks `torch.cuda.is_current_stream_capturing()` on the input device
and raises a `RuntimeError` instructing the caller to run eagerly outside
graph capture.

Scoring under `torch.jit.trace` raises a `RuntimeError`. A trace records tensor
operations only, so the recorded program would skip the input range and
finiteness checks.

We compile the model and leave the scorer as it is:

```python
model = torch.compile(model)
loss = zimtohrli(model(noisy), clean).mean()
loss.backward()
```

Every public scoring entry point (`zimtohrli`, `zimtohrli_details`,
`Zimtohrli.forward`, and the internal update and compute
helpers invoked through `Zimtohrli._wrap_update` and `Zimtohrli._wrap_compute`,
as well as internal `_api.distance` and `_api.distance_batch`)
is also decorated with `@torch.compiler.disable`. So are our custom backward
functions and the metric's `reset`, `merge_state`, `sync`, `unsync`, `state_dict`
and copying (`copy.deepcopy` and `clone`). Under
`torch.compile(..., fullgraph=False)` (the default), outer model and loss
operations compile around a clean graph break while torchzimtohrli executes
eagerly with bitwise forward and backward parity, also in a compiled training
step that calls `backward()`. A compiled model may round its own output
differently from the eager model, and our score then differs too. With `fullgraph=True`,
compiled user code that calls a scoring entry point raises
`torch._dynamo.exc.Unsupported`, naming the disabled boundary. So does code that
copies a metric or calls `state_dict()` on one, or on a model that holds one, and
so does strict `torch.export`: do that outside the compiled or exported code. Compiling an
entry point itself, as in `torch.compile(zimtohrli, fullgraph=True)`, leaves
nothing to trace: PyTorch 2.13 and later raise `RuntimeError` ("found no
compiled frames"), 2.7 to 2.12 run it eagerly without an error, and releases
before 2.7 raise `torch._dynamo.exc.Unsupported`.
With `mode="reduce-overhead"` on CUDA, PyTorch reuses the memory of a compiled
function's outputs, so we call `.clone()` on any output we keep for a later step.
`zimtohrli_to_mos` is plain tensor arithmetic and does compile. Its check for
negative or non-finite distances then does not run.
We never unroll recurrences or contract floating-point operations, and no
global precision or determinism setting changes. See the
[measurements and checks](streaming.md#automatic-cuda-forward-scoring).

**Before PyTorch 2.12, we refuse a compiled Jacobian.** There, `torch.compile`
around a `torch.func.jacrev` or `torch.func.vjp` call that reaches our score
raises `RuntimeError`. PyTorch could return zeros from such a call without an
error, as in `torch.compile(torch.func.jacrev(lambda a: 1 - zimtohrli(a, target)))`. Use
PyTorch 2.12 or later, or take the gradient of a scalar loss with
`loss.backward()` or `torch.func.grad`. We do not refuse those, or
`torch.func.hessian`. Otherwise keep the whole derivative out of `torch.compile`:
the `jacrev` or `vjp` call, and also the function that `vjp` returns.

- **What we measured.** On CPU with `backend="aot_eager"`, PyTorch 2.4.0 to 2.11.0
  returned zeros without our check, and 2.12.0 did not. The default compiler backend also
  returned zeros on 2.5.0, 2.5.1 and 2.6.0, the only releases where we tried it. We have
  not measured CUDA.
- **Cause.** The fault is in PyTorch. Our score runs outside the compiled graph,
  and PyTorch then compiles the second half of `jacrev` on its own, without the
  history it needs. A graph break in any other code has the same effect.
- **We also refuse calls that could be right,** such as `jacrev` of the score
  alone. While our score runs, we cannot see what follows it.
- **After the error,** call `torch._dynamo.reset()` before you compile another
  `jacrev` or `vjp` in that process. Until then PyTorch can return zeros for it,
  even if it does not use torchzimtohrli.
- **What we cannot catch.** If `torch.func.vjp` runs uncompiled but the function
  it returns runs inside `torch.compile`, the gradient can still be zero without
  an error. Our score has already run, so we cannot raise. This includes
  `torch.compiler.disable` on the `torch.func.vjp` call alone, inside a compiled
  function. Disable one function that makes both calls instead.
- torchzimtohrli 0.9.5 and earlier raise no error.

## Shapes and units

We require matching dense `torch.float32` tensors on one CPU or CUDA device.
Each signal contains finite samples in [−1, 1] at 48 kHz. We accept strided
views, including repeated references. We preserve the input values, channel
order and connection to autograd. We leave decoding and any resampling to
the caller.

| Call | Shape of both arguments | `channel_dim=None` | `channel_dim=-2` (`"mean"` or `"rms"`) |
| --- | --- | --- | --- |
| `zimtohrli(preds, target)` | `[T]` | scalar | `ValueError` (no channel axis) |
| `zimtohrli(preds, target)` | `[C, T]` | `[C]` | scalar |
| `zimtohrli(preds, target)` | `[B, C, T]` | `[B, C]` | `[B]` |
| `zimtohrli_details(reference=..., degraded=...)` | `[B, C, T]` | `distance` `[B, C]`, `channel_distances` `[B, C, 1]` | `distance` `[B]`, `channel_distances` `[B, C]` |

Each axis must be nonempty and, when `channel_dim` is set, the selected axis
must precede time and have size 1 or 2. All dissimilarity and MOS tensors are
`float32` on the input device. `fs=48_000`, `channel_dim=None`,
`channel_reduction="mean"`, and `backend="auto"` are defaults.

We compute the [raw perceptual dissimilarity](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L659-L670)
as `1 - NSIM` on each channel. Google’s API names it `Zimtohrli::Distance`,
although it is not a mathematical metric. Smaller values indicate greater
similarity under this scorer. Perceptual models do not generally require symmetry or the triangle
inequality, and our repository witnesses demonstrate concrete numerical
failures of both axioms (for example, from reference-first axial tie-breaking
in alignment), so callers should not assume metric-axiom guarantees. The channel fold
is a wrapper policy. For channel dissimilarities 0.3 and 0.4 we get a mean of
0.35 and an RMS of about 0.35355. An unnormalized L2 norm would give 0.5. We
keep the
[publication interpretation and executable profiles](https://github.com/turian/verifyzimtohrli/issues/15)
separate. We have yet to qualify the candidate against the two native
builds. The raw number has no MOS calibration here.

We apply no internal SPL gain scaling. As in Google’s `Pyohrli` library,
`full_scale_sine_db = 78.3` in Google’s C++ header is unused inside
`LoudnessDb`. Google’s standalone `compare.cc` CLI instead defaults to
80 dB playback-level normalization. `LoudnessDb` adds a fixed
band-specific noise floor before the logarithm, so scores remain level-sensitive
even after pair energy rescaling. We avoid trailing zero-padding to match
batch lengths because it can change frame energies and alignment, and long
shared silent tails can dilute dissimilarity.

We process silence and sub-frame signals through the same stages as longer
signals. With one sample the [rotators](filterbank.md) inject the drive
after computing that sample's energy. Every one-sample signal therefore
produces the same energy frame. For longer signals the last sample can
affect earlier [FIR windows](resonator.md). We apply neither an identity
shortcut nor a separate silence score. The [pinned Google distance method](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L659-L669)
returns `1.0` if either side has zero frames, even if both are empty.
We raise `ValueError` for any empty axis so missing audio cannot enter
the metric average. A rejected update leaves the sum and count unchanged.

## Errors and development limits

We raise `TypeError` for a non-tensor argument, unsupported tensor layout
or dtype, a non-integer `fs`, or a non-string `channel_reduction` / `backend`.
`zimtohrli`, `zimtohrli_details`, and `Zimtohrli` raise `RuntimeError` for
mismatched shapes and `ValueError` for an empty axis, unsupported `fs`,
invalid `channel_dim` / `channel_reduction`, invalid device, out-of-range or
non-finite sample value, request size, or `torch.func.vmap` call.
The metric also raises `RuntimeError` if it is on a different device from
the input pair. We check the reference samples before the estimate samples. A
nonfinite channel result raises `FloatingPointError`. The helpers neither
clip the inputs nor substitute a score for invalid data.

We use provisional limits for both implementations. We allow up to
384,000 samples per channel (eight seconds) and 64 channel pairs per call
(`B*C`, counting a single pair as `B=1`). For up to 28 channel pairs we
accept up to 816,000 samples each (17 seconds). This accommodates the
full [ODAQ trials](benchmark.md) without increasing the maximum number
of input samples. Longer clips increase the cost of alignment. We
retain eight seconds for throughput measurements. When gradients are enabled and
either input requires a reverse-mode gradient (`requires_grad`), or when either
input carries a forward-mode AD tangent (`torch.func.jvp`, `torch.func.jacfwd`,
`torch.autograd.forward_ad`) in any grad mode (including under `torch.no_grad()`
and `torch.inference_mode()`), we additionally limit `B*C*T`.
Ordinary first-order reverse mode through the [CPU adjoint](filterbank.md#cpu-backward)
or the [CUDA gradient kernels](filterbank.md#cuda-backward) allows 960,000, ten
seconds of one stereo pair. So does a CPU checkpoint that uses the adjoint (see below).
Every derivative that PyTorch records operation by
operation allows 16,384: `torch.func`, forward mode, other saved-tensor hooks,
`create_graph=True`, `backend="torch"` on CUDA, batched cotangents on CUDA, and
CUDA without the kernels. We refuse these before scoring, except that
`create_graph=True` and batched cotangents are unknown until backward and raise there.
We also miss an outer derivative when an inner transform scores a new tensor, as in
`torch.func.grad(lambda y: y * zimtohrli(x * 0.5, target))(one)`, where `x` requires a
gradient. Its gradient is right, but on a T4 it took 12 s and 49 MiB for 16,385 samples,
and 35 s and 145 MiB for 48,000.
For reverse-mode evaluation we can use `torch.no_grad()` or
`torch.inference_mode()` with the functional API. Forward-mode tangents must be
detached or unwrapped before scoring longer inputs. The metric call
`metric(preds, target)` enables gradients during validation even inside
`torch.no_grad()` or `torch.inference_mode()`, so every layout obeys the same
gradient budget. We use `metric(preds.detach(), target.detach())` or
`metric.update(...)` when we want to score longer inputs that carry
reverse-mode gradients (detaching tangents for forward mode as well).
We reject a larger request before reshaping or combining the signals. Averaging
independent crop distances would change the filters, maxima, alignment and windows.

We support single-call `torch.func` transforms (`grad`, `vjp`, `jacrev`,
`jacfwd`, `hessian`, `jvp`) as well as `torch.autograd.forward_ad`. We reject
`torch.func.vmap` over primal inputs (including `vmap(grad(...))`) with a
`ValueError` because sample validation and alignment routes are data-dependent. Because batch and
channel lanes are independent to the bit, we compute per-example gradients in
one backward pass through `zimtohrli(preds, target).sum()` (or
`zimtohrli(preds, target, channel_dim=-2).sum()`).

On PyTorch 2.12 and later, a non-reentrant `torch.utils.checkpoint.checkpoint` on
CPU uses the [CPU adjoint](filterbank.md#cpu-backward) for checkpointed scores.
Inside our two filters the checkpoint then saves one tensor per score instead of
several for every sample. [We explain](filterbank.md#checkpoints) how both of its
passes stay on the same path.

If a waveform changes between the two passes, for example through a random draw
with `preserve_rng_state=False` or a parameter update before backward, the
gradient belongs to the recomputed waveform, as with any PyTorch operation. It
then does not match the returned score.

These calls use the slower recorded graph:

- selective checkpoints;
- checkpoints with `determinism_check="none"`, because PyTorch then does not compare what
  the two passes save;
- a checkpoint inside another checkpoint, inside `torch.autograd.graph.save_on_cpu`
  or other saved-tensor hooks, or whose forward pass runs under forward mode or a
  `torch.func` transform;
- scores directly under saved-tensor hooks;
- every checkpoint before PyTorch 2.12;
- every CUDA checkpoint, which therefore does not use the faster
  [CUDA gradient kernels](filterbank.md#cuda-backward).

We keep the recorded graph there because PyTorch itself can return a wrong gradient when
hooks surround a checkpoint and [forward mode runs over its backward
pass](#mixed-precision-collections-and-distributed-training). A different graph would change which of those cases
raise an error.

The `B*C*T <= 16,384` cap on recorded derivatives bounds only **primal input elements** for a
single first-order forward or reverse pass. Dense transforms (`jacrev`,
`jacfwd`, `hessian`) can cost much more. For `N = B*C*T` primal variables,
`torch.func.jacfwd` uses `vmap` over the basis tangents, holding all `N`
tangents live at once while the primal input stays fixed. A dense
`float32` Hessian of a scalar loss requires
`4 * N^2` bytes for the output matrix alone—`16,384^2 * 4 = 1,073,741,824`
bytes (`1 GiB`) at the cap, before intermediate filterbank activations and
double-backward saved state. For directional first- or second-order curvature
queries at larger `N`, use matrix-free `torch.func.jvp` (or
`torch.autograd.forward_ad`) and Hessian-vector products (HVPs). They avoid
materializing dense `jacrev`/`jacfwd`/`hessian` tensors.

The following storage estimates explain the limits. We write `L=B*C`
and use `F` allocated frames per waveform.

- The combined input and the drive each contain `2*L*T` float32 values.
  At the forward limits each uses 187.5 MiB. The two unscaled spectra
  together use `2*L*F*128*4` bytes, about 42.6 MiB at 681 frames.
- The rolling walk computes at most one diagonal of `L*F*128` binary64
  differences at once. The fused CUDA walk instead fills its grid in one
  kernel from the float32 frames. It stores `8*L_c*F*F` bytes of local costs
  per launch up to 226.45 MiB. For up to 28 lanes above this cap, we
  split the lanes into bounded balanced chunks of `L_c` lanes and release
  each grid before the next chunk. We keep the rolling PyTorch walk for
  inputs above 28 lanes beyond 681 frames, for gradients that do not use
  the [CUDA gradient kernels](filterbank.md#cuda-backward) and for other
  layouts. A padded path can reserve `2*F-1`
  positions per lane. Each float32 [NSIM](nsim.md) field at this capacity
  occupies about 42.5 MiB at the forward limits.
- Reverse mode can save operands for every sample even with chunked
  evaluation. A single saved float32 field across both inputs and all
  128 bands would use `2*L*T*128*4` bytes, or 16 MiB at 16,384 samples.
  The recorded graph retains multiple fields and operation metadata. See the
  [measured memory](streaming.md#backward-on-long-clips).

These figures exclude additional temporaries, allocator overhead and other
processes. Peak memory, throughput and device-specific numerical agreement
remain [unmeasured for the release](https://github.com/turian/torchzimtohrli/issues/13).

## Recovering the running mean

`compute()` returns the running mean of `Zimtohrli`. We count a batch only
after scoring succeeds.

Each call to
`metric.update(preds, target)`, `metric(preds, target)`,
`metric.merge_state(...)` or `metric.reset()` is all-or-nothing. If it raises, including
through a `KeyboardInterrupt`, it either takes full effect or restores the
previous local sum, waveform count, successful update count and cached results
in a single dictionary update, then restores PyTorch's grad mode
(`torch.is_grad_enabled()`) before propagating the exception. An interrupt that arrives
after the state is committed still raises, with the batch already counted.
A caller inside `torch.inference_mode()` keeps that mode until its own block
ends, and an interrupt does not leave the thread in it afterwards.
A second interrupt that arrives on entry to the restoration handler before
that assignment runs can skip restoration altogether. In the worst case,
during `forward`, this leaves the metric in TorchMetrics' temporary empty
batch state (`total == 0`) or with the previous grad mode unrestored.

`load_state_dict` validates and losslessly promotes any supplied
`sum_distance` to `torch.float64` (finite and non-negative) and `total` to
`torch.int64` (non-negative, with `sum_distance == 0` whenever `total == 0`)
before mutating state. It also refuses, with `ValueError`, a sum above 1 per
example. We clamp the similarity to [0, 1], so no distance exceeds 1 and no
updates or merges reach such a sum. We allow 0.4% above it, because one save
rounded to `bfloat16` can add almost that much. We also check the metric's own totals when a
parent loads a checkpoint without them, so a metric already above this limit stops that load. Up to 0.9.7 we accepted any
finite sum, and `compute()` could then return a mean above 1. A `torch.Tensor` subclass keeps its type: the loaded
state is a promoted copy of that subclass, with `assign=False` as with
`assign=True`. We leave it in place because removing the type would break
subclasses that hold their data outside the base tensor. It rejects invalid dtypes, layouts, shapes, values,
inconsistent zero-count sums, sums above 1 per example, or cross-`meta` transfers (`assign=False`)
atomically, leaving prior state and `_computed` untouched. Direct
`metric.load_state_dict(..., strict=True)` calls also roll back atomically on
unexpected or missing keys, preserving prior totals and cached results. When
`Zimtohrli` is loaded as a submodule through an outer `nn.Module.load_state_dict(..., strict=True)`,
invalid `Zimtohrli` entries still fail atomically before mutating the metric.
Atomicity holds per metric, not per `load_state_dict` call: another metric under
the same parent can load while this one is rejected.
PyTorch provides no cross-submodule rollback if `Zimtohrli`'s own entries
are valid and the parent call later raises `RuntimeError` for a parent or
sibling unexpected/missing key. Persistent metrics report absent state keys
as missing. If the parent supplies only one of `sum_distance` and `total` and
the resulting pair is valid, that field can already be loaded when the parent
reports the other missing key. With `assign=False`
loaded tensors are copied onto the metric's current device. `assign=True`
adopts the incoming device (including `meta` materialization) and rejects
partial loads that would split `sum_distance` and `total` across devices. We
can correct the input and continue when the device and process remain usable.
Accumulation in `update`, `forward`, and `merge_state` checks `int64` count
addition and `float64` sum finiteness before committing and raises
`OverflowError` atomically on overflow. `update` rejects a negative or non-finite
batch sum (including `NaN`) with `ValueError`. Cross-rank reductions in `sync()`
and synchronized `compute()` also raise `OverflowError` on count or sum overflow
and restore the local state.

While a metric is synced, `update()`, `forward()`, `merge_state()` and
`load_state_dict()` raise an error, because `unsync()` restores the earlier
local totals and would drop the change. With `sync_on_compute=False`,
`compute()` returns the global mean for as long as the metric is synced, and
the local mean again after `unsync()` or `sync_context()`. This differs from
TorchMetrics' own metrics such as `MeanMetric`. They can return a mean cached
before the sync, end the sync when `compute()` returns, and accept an
`update()` that is then lost.

A new forward call returns its batch mean with its
own gradient path attached and stores a detached view of it in `_forward_cache`, which shares the returned
tensor's storage.
Dropping the returned tensor therefore releases the batch's autograd graph and
saved tensors, and `copy.deepcopy(metric)` and `metric.clone()` succeed after a
differentiable forward call. We never backpropagate through earlier batches,
and we keep persistent metric state detached from reverse-mode graphs,
forward-mode tangents and `torch.inference_mode()`.

`copy.deepcopy(metric)`, `metric.clone()` and `metric.state_dict()` also give the
right totals inside a `torch.func` transform, alone or through a parent module or
`MetricCollection`. Up to 0.9.7, such a copy made inside `torch.func.functionalize`
held arbitrary totals, usually without an error, because PyTorch's own tensor copy
does there. Indexing a `MetricCollection` that groups equal metrics, or calling its `items()` or
`values()`,
[copies their totals in TorchMetrics](https://github.com/Lightning-AI/torchmetrics/blob/v1.9.0/src/torchmetrics/collections.py#L338-L356),
which we cannot correct, so do that outside the transform.

Some rare metric subclasses still see a difference inside a transform. If `__reduce_ex__` returns a
new state instead of editing ours, a copy made inside `functionalize` raises `RuntimeError`. Copy
such a metric outside the transform. Up to 0.9.7, that copy held arbitrary totals, without an error,
and so did a copy of a subclass whose `__getstate__` returns a pair of dicts, which is now right.
Tensors that such a subclass adds itself can stay tied to `grad` or `jvp`. We cannot refuse the copy
if the new state also leaves out `_defaults` or makes it a plain dict. That copy still holds
arbitrary totals.

Two other differences leave the totals right. A subclass with its own `__setstate__`
receives a dict type of ours from `copy.copy`, with the same items in the same order. And if a subclass
edits the state from our `__reduce_ex__` in place, `copy.deepcopy` keeps the edits but copies item by
item. If that state is a dict type with its own `__deepcopy__`, `__copy__`, `clear` or attributes, the
copy can then differ from one made outside.

`merge_state` applies the same scalar, layout, finiteness, non-negativity,
1-per-example and `total == 0 => sum_distance == 0` state contract as `load_state_dict`
while requiring canonical `torch.float64` `sum_distance` and `torch.int64`
`total` tensors. It copies incoming scalar totals onto the receiving metric's
device without mutating the source metric or dictionary, rejects non-tensor
scalars and non-canonical dtypes with `TypeError`, rejects functorch-wrapped,
forward-AD dual, grad-tracking, or cross-device `meta` tensors with
`RuntimeError`, and rejects `int64`/`float64` accumulation overflow with
`OverflowError`, leaving the receiver unchanged.

Automatic synchronization can fail separately during `metric.compute()`
or a forward call with `dist_sync_on_step=True`. We restore the local
metric state and propagate the exception. Our [recovery checks](../tests/test_metric.py)
use a single participant whose synchronization callback raises on the
second field. They establish no recovery guarantee for other ranks, an
interrupted collective, a failed device or manual `sync()` calls. After
a real collective failure we need a working process group and a consistent
checkpoint across ranks before resuming.

## Mixed precision, collections and distributed training

`Zimtohrli` accumulates `sum_distance` in `torch.float64` and counts waveforms
in `torch.int64` `total`, whatever the global default dtype, while `compute()`
and `forward()` return `torch.float32` means on the metric's device. Direct or parent module casts (`.half()`, `.bfloat16()`,
`.float()`, `.double()`, `.type(...)`, `.to(dtype=...)`, combined
`.to(device=..., dtype=...)`, `set_dtype(...)`) and `load_state_dict(...)`
preserve `float64` `sum_distance`, `int64` `total` and `float32` cached
results while honoring device moves. `set_dtype(...)` therefore departs from
TorchMetrics, where it changes the state dtype. This prevents `float16` overflow past 65,504, `float32`
under-resolution of small updates on large sums and loss of exact integer counts
past `2**24`. Direct
`.half()`, `.float()`, `.double()` and `.type(...)` calls return at once in
TorchMetrics and never reach our protection. Direct `.bfloat16()`, parent casts,
`.to(dtype=...)` and `set_dtype(...)` do. When a cast would change the dtype of
`sum_distance` and also move it, `non_blocking=True` has no effect on that
tensor. PyTorch first makes a converted copy, which we discard, and we then
move the `float64` value with a blocking copy. Waveform inputs still must be dense `torch.float32` tensors. Under
`torch.amp.autocast`, we pass `.float()` predictions and targets, and the metric
retains `float64` accumulation, `float32` results and finite gradients.

We can group `Zimtohrli` inside `torchmetrics.MetricCollection` (for example
`MetricCollection({"zimtohrli": Zimtohrli()})`) for `forward`, `update`,
`compute`, `reset` and `clone`. Casts applied to the collection preserve the
same `float64` and `int64` state dtypes. `Zimtohrli` instances with different
settings, such as `channel_dim` or `channel_reduction`, keep separate totals
in one collection. Only instances with the same settings share updates under
TorchMetrics' default `compute_groups=True`. Instances that differ only in
`compute_with_cache` or `dist_sync_fn` still share updates, and each returns the
right result. Through 0.9.5, metrics whose states
matched on the first batch (for example, mono `[B, 1, T]` audio) were merged
whatever their settings, so those versions need `compute_groups=False`. A
collection that one of them pickled after its first batch stays merged after
loading, so we build a new collection instead.

In distributed training we keep `Zimtohrli` outside
`torch.nn.parallel.DistributedDataParallel` (DDP) as a separate per-rank metric
on each rank's device. DDP defaults to `broadcast_buffers=True`, which
broadcasts registered PyTorch buffers from rank 0 on every forward pass and
would overwrite rank-local buffer state on modules that store running totals in
buffers. Calling a metric inside a DDP-wrapped `forward` can also couple metric
updates to DDP hooks or activation checkpointing. `Zimtohrli` holds its
accumulators in TorchMetrics state, and `named_buffers()` is empty. Even so,
keeping the metric outside DDP lets each rank
update locally on its own batch and lets TorchMetrics reduce `sum_distance` and
`total` across ranks with `dist_reduce_fx="sum"` at `compute()` (or on each step
with `dist_sync_on_step=True`). Because both the sum and waveform count are
summed independently before dividing, the synchronized mean matches the
concatenated single-rank reference even when per-rank batch sizes differ.
While distributed synchronization is active (`sync_on_compute=True` with an
initialized process group), every `compute()` is a collective. We call it
on all ranks every time. It bypasses local `_computed` caching so
every rank enters the collective even when only a subset of ranks called
`update()` since the previous `compute()` without `reset()`. We do not keep the
global mean either, so a `compute()` after synchronization ends returns the local
mean. Releases up to 0.9.10 can still return the global mean there. Single-process
`compute()` caching remains intact.

With `dist_sync_on_step=True`, every `forward()` call synchronizes too, so every
rank must make the same `forward()` and `compute()` calls in the same order. Before
each synchronization the ranks compare how many `forward()` calls they have made
and whether each is inside one. If `forward()` rejects a batch on one rank and that
rank carries on, to another `forward()` or to `compute()`, every rank raises
`RuntimeError` at the next synchronization. The metric refuses every later one,
and `reset()` does not clear this, so continuing needs a newly constructed metric.
The comparison has limits. It cannot see a batch that a rank skips
before calling `forward()`: step means can then be wrong without an error until the
counts differ at a later synchronization. It does not run with a custom
`dist_sync_fn`. A rank that stops calling the metric still leaves the others waiting
until the process group times out. We therefore check inputs before `forward()` and
agree across ranks to skip a step, or let the error stop the whole run. During
evaluation with the default `dist_sync_on_step=False`, a rank may skip
a batch: only `compute()` synchronizes, and it averages the waveforms that were
accumulated.

In DDP training outside `join()`, every rank must run backward at every step in
either mode. If one rank skips a step, DDP combines gradients from different steps,
and no error appears until a rank runs out of matching steps. A rank without clips
can run backward on `model(x[:0]).sum()` when the model accepts an empty batch. That
adds zero to the average.

The value that `forward()` returns with `dist_sync_on_step=True` is the mean over
all ranks, but its gradient covers only this rank's waveforms. DDP then averages
those gradients, so using the value as the loss gives `1 / world_size` of the
full-batch gradient. Multiplying it by `world_size` restores the full-batch
gradient, for equal and unequal shards alike. This differs from the weight for a
local batch mean, `world_size * local_count / global_count`. Every rank needs at
least one clip for the step-synchronized loss, because `zimtohrli()` rejects an empty
batch.

When training with a local batch mean and DDP's default gradient averaging,
we multiply the loss by `world_size * local_count / global_count` before
backward so each waveform carries equal weight even on unequal shards.

When `Zimtohrli` runs inside `torch.utils.checkpoint.checkpoint` (with either
`use_reentrant=True` or `use_reentrant=False`, including with
`early_stop=False` or when later operations save the metric output for
backward), backward recomputation re-invokes the checkpointed region inside an
active autograd graph task. We detect that backward graph task through
`torch._C._current_graph_task_id() != -1`, compute the batch output and its
autograd graph unchanged during `forward`, and restore the metric's persistent
state (`sum_distance`, `total`, `update_count`, cached outputs and flags)
before returning. Direct `update` calls inside a backward graph task return
without accumulating. Each waveform is therefore counted once while preserving
the uncheckpointed batch mean and gradients. PyTorch exposes no public
checkpoint-recomputation predicate, so we rely on this private check. It also
affects calls made from backward hooks. Any
`Zimtohrli` call executed inside a tensor or module backward hook or a custom
`torch.autograd.Function.backward` also sees an active graph task and skips
persistent state updates (`forward` still returns the batch mean, while
`update` is a no-op).

Selective activation checkpointing (`context_fn`) hands saved results to
operations by their order. While it is active, we run a direct `update`,
`compute()` outside `forward` and the copies of the running totals outside
dispatch modes, so the policy does not see them. Your own `TorchDispatchMode`
does not see them either during that time. The
scorer in `forward` stays visible to the policy and modifies some of its own
tensors in place. A policy that saves those raises an error in backward.

A `compute()` inside a checkpointed region reads the totals again on
recomputation. We do not change the metric between the forward and backward pass
if the gradient depends on that value.

This guard covers only counting a batch. `merge_state`, `reset` and
`load_state_dict` calls inside a checkpointed function run again during
recomputation, so we call them outside it. Reading a saved tensor outside
backward, for example `loss.grad_fn._saved_self`, also recomputes the region.
The check does not catch that case, and the metric counts the batch again.

Do not apply `torch.func.jvp` or `torch.func.jacfwd` to the backward pass of a
non-reentrant checkpoint. PyTorch can then return a wrong gradient without an
error, with all checkpoint options at their defaults and whether or not the
region calls our scores. Two known triggers are a checkpoint nested inside
another, and a gradient penalty inside the region that differentiates at a
detached point. Other regions may trigger it too. Upgrading does not avoid this:
we reproduced wrong values from 2.5 to 2.16. Neither `determinism_check` nor
`set_checkpoint_early_stop(False)` guards against every case. Our [CPU checkpoints](filterbank.md#checkpoints) do not
change this: both examples return the same wrong values with the adjoint as with the recorded
graph. We raise a `CheckpointError` where we see that the two passes of such a checkpoint
differentiate a score differently, or that the recomputation runs an extra score, and backward
still needs its tensors. We [cannot see every such region](filterbank.md#checkpoints). Plain backward gave
the right gradient in every case we tried. So did
`torch.autograd.forward_ad.dual_level` around the backward pass, with the
gradient taken by `torch.autograd.grad`; do not use `.backward()` there. One case can still be
silently wrong: the region reads a tensor that gained its tangent after the forward pass. We cannot
refuse every such call, because a score cannot tell whether forward mode will
follow, and an affected checkpoint need not call torchzimtohrli.
[`tests/test_runtime_compat.py`](../tests/test_runtime_compat.py) pins one
example of each trigger.

Our [mixed-precision and distributed checks](../tests/test_metric_distributed.py)
exercise parent and direct casts past 65,504 and `2**24`, combined device/dtype
moves, CPU `bfloat16` autocast, `MetricCollection`, `reset()` followed by an
active nonidentity stereo batch, and two-rank CPU `gloo` synchronization with
unequal per-rank batch sizes for both `dist_sync_on_step=False` and
`dist_sync_on_step=True` (plus two-rank CUDA `nccl` uneven-workload and
repeated-compute tests guarded on `>= 2` CUDA GPUs). Single-GPU CPU/CUDA
`merge_state` is exercised in [our CUDA stress battery](../tests/test_cuda_stress.py).
Cross-GPU device/stream isolation, cross-GPU `merge_state`, and two-rank real
`nccl` DDP synchronization (equal and unequal batches, empty ranks,
`LOCAL_RANK=1` without `set_device(1)`, mixed-precision casts, and `reset()` +
recompute) are covered in [our multi-GPU isolation suite](../tests/test_cuda_multigpu.py)
and [our multi-GPU audit suite](../tests/test_cuda_multigpu_audit.py), and were
measured on `2× NVIDIA L4` (`PyTorch 2.14.1+cu130`, `CUDA 13.0`, `NCCL 2.30.7`).
We recorded the [isolation suite](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7826215269)
and [audit suite](https://github.com/turian/torchzimtohrli/issues/319#issuecomment-7826216146)
in separate receipts for [the multi-GPU changes](https://github.com/turian/torchzimtohrli/pull/321).
GitHub-hosted CPU PR CI skips CUDA and `nccl` tests, and multi-node or
more-than-two-GPU `nccl` topologies remain unmeasured.

## Locating a batch disagreement

We flatten the batch and channel axes in that order. Each lane keeps its
own filter state, [pair scaling](perceptual.md) and ordered path. We hold
the discrete route fixed during backward and gather connected features.
A local derivative on that route gives no guarantee across route changes.

For development we can call `torchzimtohrli._api._diagnose` on two
`[B,C,T]` tensors. We inspect the reference lanes followed by the estimate
lanes in `drive` and `energy`. For lane `i = b*C + c` we compare
`reference[i]`, `estimate[i]`, `scaled_reference[i]`, `scaled_estimate[i]`,
`paths[i, :lengths[i]]`, `similarity[i]` and `distances[b,c]` in order.
The optional `chunk_size` changes how we feed both recurrences. We flush
only once. Ordinary calls return only the requested distance tensor.

We exercise [validation](../tests/test_inputs.py), the
[installed helpers](../tests/test_api.py) and
[batch independence](../tests/test_batch.py) offline. The supplied
six-frame witness uses six valid path positions in one lane and seven in
the other. We check that reusing the first lane's path changes the second
similarity. These checks do not establish native corpus agreement.
