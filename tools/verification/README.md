# Installed-wheel observations

A few observers live one level up in `tools/`, among them
[the metric state observer](../observe_metric_state.py), so a verifier that uses one
pins that file too.

These scripts record what an installed wheel actually did during a
verification run. We keep them outside the wheel and source distribution.
[verifyzimtohrli](https://github.com/turian/verifyzimtohrli) pins this directory
by commit separately from the wheel under test. The verifier supplies the
inputs and checks the observations against its own expectations.

`observe_sum_order.py` returns the fused and rolling CUDA paths on frames
that the verifier supplies, to compare the
[order of additions](https://github.com/turian/torchzimtohrli/issues/491) with
Google's.

We check the installed files and wheel identity in `verify_wheel.py` before
loading the scorer. We record device use in `odaq_device.py` and return paths,
lengths and prefix costs in `observe_walk.py`. The separate `observe_ranks.py`
process runs SciPy on numeric vectors in the development environment.
It receives neither trial identifiers nor expected correlations.

`observe_cpu_loops.py` scores waveforms with the installed C loops and with the PyTorch loops. It
counts the calls of each C function and returns the digest of every frame energy.

For [live autograd replay](https://github.com/turian/verifyzimtohrli/issues/411)
we pass the verifier's recipe on stdin to [the observer](../autograd_edges.py)
through `verify_wheel.py` in an isolated interpreter. We record each binary64
value and its exact bits. The wheel digest comes from the installation check.
We call the installed alignment trace, masked square root, trailing sum,
rescaling factors and public MOS mapping. We reconstruct the scalar intensity,
structure and clamp expressions on supplied operands. Our root probes use
binary64, so the product `4e-40` is normal there. We test the final clamp
separately on exact binary32 words. The raw and smoothed
DTW costs are analytical references. Only the detached case runs the
alignment trace. We keep tolerances and acceptance in verifyzimtohrli.

With `ZIMT_OBSERVE_CALLS=1` the study launcher also writes a private
`<predictions>.calls.json` file in forward-call order. Each entry records
the sample rate, dtype, a SHA-256 digest for each stereo input in each role
(channel-major little-endian binary32), and the returned distance pairs.
We keep these observations on the study worker and disable them for timing.

We use `observe_score_laws.py` with `verify_wheel.py` to record the CPU path,
operator input dtypes, trailing sums and ordered mono scores for a supplied JSON
recipe. Each score matrix uses references as rows and predictions as columns.
We also return one scalar call and a permuted batch for each matrix. The recipe
supplies one alignment lane, and we reject any other number. We record the `exp`
and `sqrt` input dtypes by calling those two helpers directly, so a public
scorer that skipped one would need its own observation. We keep
the witnesses, wheel edits and verdicts in [verifyzimtohrli](https://github.com/turian/verifyzimtohrli/issues/399).

We use `observe_walk_paths.py` with `verify_wheel.py` to record the ordered
CPU paths for supplied matrices of frames and bands, which may have different
lengths. For supplied waveforms we call the public scorer and record the scaled
features that it passes to alignment and the path that it gets back. We also
return the alignment costs of repeated frames, which should all be equal.
The verifier computes the expected paths itself.

We use `observe_metric_sync_reset.py` with `verify_wheel.py` to record the means
that `Zimtohrli` returns around a manual `sync()`, its totals after an
interrupted `reset()` or `unsync()`, and what `update()`, `merge_state()` and
`load_state_dict()` do while the metric is synced.

We use `observe_metric_dist_sync.py` with `verify_wheel.py` to start two `gloo`
ranks and record what `forward()` and `compute()` return under
`dist_sync_on_step=True` after one rank rejects a batch and carries on, beside
each pair's own distance.

We use `observe_compiled_jacobian.py` with `verify_wheel.py` to record what a
compiled `torch.func.jacrev` returns for a function of the score, and for `a**2`
before and after it. PyTorch before 2.12 can return zeros without an error, so
there it reports the error that our scorer raises instead.

We use `observe_metric_transforms.py` with `verify_wheel.py` to record whether
`Zimtohrli` state written inside `torch.func.grad` or `jvp` still holds
transform wrappers, and whether the metric can then be copied and pickled.

We use `observe_jit_trace.py` with `verify_wheel.py` to record what eager calls
and `torch.jit.trace` programs return for the valid and invalid estimates that
the recipe describes, or what tracing itself raises.

## Listening trials in parts

`odaq_split.py` scores the private listening trials on CPU in several processes and joins the
results into the files that one process writes. We describe it in
[the listening study](../../docs/odaq.md#score-in-parts-that-run-side-by-side). For each part, the
launcher reads the batches from `ZIMT_ODAQ_BATCHES` and writes a receipt with the schema
`installed-odaq-part-v1`, which names them. A reader of `installed-odaq-v1` refuses that receipt.

## Real audio that may be shared

We use `observe_fsd50k.py` to record Torch and pinned Google on the
[CC0 and CC BY clips](https://github.com/turian/verifyzimtohrli/issues/6) named
by a manifest from the verifier. It reads a source checkout, not an installed
wheel, so it qualifies no release. It fetches the audio itself, derives the
estimates stated in its header and prints scores, gradient comparisons and
input digests. [The launcher](../modal_fsd50k.py) runs it on one Modal L4 with
a 900 s limit. All 32 clips need two runs.

```sh
uv run --script tools/modal_fsd50k.py --commit "$COMMIT" --manifest subset.json --run \
  -- --start 0 --count 16 --eager 2
uv run --script tools/modal_fsd50k.py --commit "$COMMIT" --manifest subset.json --run \
  -- --start 16 --count 16
```

## Replay controls from inputs alone

We use `observe_controls.py` and `observe_resonator.py` with `verify_wheel.py`
to replay the verifier's synthetic controls. The process receives only inputs.
The verifier keeps the native answers, the comparison and the verdict outside it.

For the public scores we supply a JSON recipe with `calls`, a list of pair names
for each call, and `batched`, plus a directory with one waveform file per name.
We return the shapes, the SHA-256 digest of every scored lane, the distances and
the environment. For the resonator we supply `waveforms` and the split `widths`
and return both FIRs, both states and the drive. In a separate run we supply
`drives`, `widths` and alternate last samples as `tails`, and return the whole
and split frame energies and the carry before the last sample.

## Score pairs with pinned Google

We use `observe_google_scores.py` to score supplied mono pairs with the Google
build that [verifyzimtohrli](https://github.com/turian/verifyzimtohrli/issues/399)
prepares. We pass the build directory, the pair directory and the pair names.
We return the path and SHA-256 digest of both loaded Google modules and one
score per pair, without clipping. We refuse nonfinite samples. The verifier
checks the digests against its build and compares the scores.

## Observe a public gradient

We use `observe_gradient.py` with `verify_wheel.py` to record what the installed
wheel returns for waveforms chosen by [the verifier](https://github.com/turian/verifyzimtohrli/issues/195).
The JSON recipe on stdin holds `cases`, each with `reference_bits` and a list
of `estimate_bits`, all as binary32 words. We differentiate the public score at
the first estimate, then score every estimate in a fresh public call.

We return the samplewise gradient, input digests, distances, the alignment and
scale decisions, and the smallest normalized margin. The distance, gradient,
path and scaled inputs come from the public call. We recompute the maxima,
scale, `nonlinear` bytes and margin in a diagnostic replay, after requiring its
score, path and scaled inputs to match that call exactly. The `nonlinear` bytes list
zero reference variances, zero estimate variances and structure values below
the floor, each by aligned step and band. The last byte is 0, 1 or 2 when the
score before clamping is below, inside or above [0, 1]. We load
`../probe_gradients.py`, so the verifier must pin both files. We compute no
slope, tolerance or verdict here. We measure CPU only.

The recipe may also hold `batches`, each with `reference_bits` and `estimate_bits`
as `[B][C][T]` words. We return one public batched call's scores, the gradient of
each score over the whole batch, and each lane's score and gradient alone. These
come from plain public calls, without decision evidence.

## Observe the front-end gradient

We use `observe_front_end_gradient.py` with `verify_wheel.py` to record the waveform
gradient of the filter drive and the frame energies. The JSON recipe on stdin holds
`cases`, each with a `waveform` and one weight per drive sample and per frame and band.
The CUDA front end takes lanes in pairs, so on CUDA we send each case beside its reversal
in time and report the gradient of the case's lane.
We differentiate the weighted sum once in ordinary reverse mode and once under a
non-reentrant checkpoint, and list the graph nodes of each run. An optional argument
such as `cuda:0` selects a GPU. The checkpoint stands alone, with no other hook around
it. The node names show whether it used the recorded graph, as up to 0.9.7, or the
hand-written pass. On CPU we also return the `torch.func.jvp` of each gradient in a factor
on its weights, with `create_graph=True`, or the name of the error. A last CPU checkpoint
takes the same gradient at a leaf that its own region makes. We read that gradient through
`torch.func.jvp` over the backward pass. We also checkpoint one public score followed by the
sines of one or two ramps, with and without an extra score in the recomputation, and return the
ramps' gradient or the name of the error. The verifier derives
the expected gradients itself.

## Observe the CUDA gradient kernels

We use `observe_gpu_gradient.py` to record whether the two gradient kernels ran on a GPU,
and what they returned. We copy it with `observe_front_end_gradient.py` and `gpu_loader.py`
from one pinned commit to a directory outside both checkouts.

```console
python -I observe_gpu_gradient.py "$WHEEL" < recipe.json > gradient.json
```

The recipe is the one above. We compare the installed modules with the wheel, record the
bytes and format of each loaded binary, and count the kernels that finish in each case.
We return the gradients of both lanes that the kernels receive: the case and its reversal
in time. A graph node's name is not enough: its backward pass can fall back to recorded
operations. The verifier judges the counts and the gradients.

## Observe repeated CUDA gradients

We use `observe_repeated_gradient.py` to record whether identical default gradient calls
return identical bits on a GPU. We copy it with `gpu_loader.py` from one pinned commit to a
directory outside both checkouts. The verifier supplies one pair on stdin.

```console
python -I observe_repeated_gradient.py "$WHEEL" < decay.f32 > repeat.json
```

We differentiate the public score 16 times. For each call we return a digest of both
gradients, the kernels that finished, and the most often that the call's own alignment
path visits one frame on each side. The verifier decides whether the bits repeat.

We use `observe_transformed_gradient.py` in the same way, with the same pair, to record what scores of plain
tensors give inside `torch.func` transforms, and whether an inner transform keeps the
gradient of the score outside it. The case inside `functionalize` runs last, because it can end the CUDA context.

```console
python -I observe_transformed_gradient.py "$WHEEL" < decay.f32 > transform.json
```

## Observe the memory that the CUDA adjoint hands its kernels

We use `observe_negated_cotangent.py` with `verify_wheel.py` to check
[negated cotangents](https://github.com/turian/torchzimtohrli/issues/459). PyTorch can
mark a tensor as negated without changing its memory, and a kernel reads the memory.
The JSON recipe on stdin holds `cases`, each with `lanes`, `samples`, `negated` and
the `drive` and `energy` cotangents. We replace the compiled kernels with stand-ins
on CPU and return the memory that each cotangent's kernel would read. No kernel
arithmetic runs, so this says nothing about the gradient that a GPU computes.

## Observe the CUDA loader

We install the exact wheel and its metrics dependencies in a clean environment
with CUDA bindings and NumPy. We copy the independent observer from its pinned
revision and run it outside both checkouts in a fresh process.

```console
python -I gpu_loader.py "$WHEEL" > gpu-loader.json
```

We compare every installed Python module to the supplied wheel, record the
binary bytes' SHA-256 and format at the actual PyTorch module loader, and count
calls through its returned kernel handles. We synchronize the selected device
after each call before emitting any observations. The frontend count uses the
final bank kernel. We retain separate FIR and resonator counts and trace the
eager drive function to distinguish fallback during automatic dispatch.
The driver version reports the CUDA API level from `cuDriverGetVersion`.
It does not identify an NVIDIA driver package build.

In the [CPU installation test](test_gpu_loader_install.py) we remove one
installed module, replace it with changed bytes and restore the original.
The GPU observer checks the Python inventory. The separate
[wheel check](verify_wheel.py) validates the archive’s `RECORD` and compares
its package entries with the installed files and their recorded digests,
including `py.typed` and `gpu-capabilities.json`. It permits installer-specific
metadata outside the package, such as `direct_url.json`.

We score three deterministic pairs and record each metric replica before
merging a single lane with two lanes. We use device 1 under ambient device 0
when available. A single GPU run cannot demonstrate cross-device restoration.
The observer reports no verdict. [The independent reader](https://github.com/turian/verifyzimtohrli/issues/274)
checks this separate probe of the wheel alongside the private study evidence.

## Quiet bands on each GPU

We run [the sweep observer](observe_gpu_sweep.py) in a fresh process with
the exact wheel installed, including the metrics extra. We supply the six
mono signals from verifyzimtohrli as consecutive little-endian float32
vectors of 48,000 samples.

```sh
python -I tools/verification/observe_gpu_sweep.py "$WHEEL" < quiet.f32 > "$SKU.json"
```

To run it outside a checkout, we copy `gpu_loader.py` into the same directory
as `observe_gpu_sweep.py`, which finds it there. The environment also needs
NumPy and the CUDA bindings.

We run the [loader probe](gpu_loader.py) first. In the same process we
record the public distances for each pair alone and in reversed batch
order on CPU, eager CUDA, automatic CUDA and explicit fused CUDA. We keep
the channel axis in the batch record. The loader counts refer to its own
probe. They show which kernels ran on the loader's inputs, and do not show
which kernels ran on the quiet inputs. We use [the independent reader](https://github.com/turian/verifyzimtohrli/blob/main/docs/gpu-sweep.md)
for the waveform digest, device checks and comparison with Google.

`observe_nsim_bad_lane.py` records the mapped first, second and third derivatives of the
internal `nsim` on a batch with one bad lane, from supplied operands.

`observe_metric_copies.py` copies two unusual `Zimtohrli` subclasses inside `torch.func`
transforms. It reports each copy's totals or error, and whether a total stayed tied to the
transform. The companion verifier's `metric-copies-claims` states what a right copy is.

`observe_shared_bugs.py` tries the mistakes that the sibling package
[torch2fmodel](https://github.com/turian/torch2fmodel) once made. It exports or checkpoints the
first score of a fresh process, takes second and third derivatives in several orders of modes,
takes Hessians at edge values, gives the metric sums that no scores can produce, and uses the
metric inside `torch.func.functionalize`. It reports numbers and no verdict.
