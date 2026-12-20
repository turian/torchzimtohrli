# Installed-wheel observations

These scripts record what an installed wheel actually did during a
verification run. We keep them outside the wheel and source distribution.
[verifyzimtohrli](https://github.com/turian/verifyzimtohrli) pins this directory
by commit separately from the wheel under test. The verifier supplies the
inputs and checks the observations against its own expectations.

We check the installed files and wheel identity in `verify_wheel.py` before
loading the scorer. We record device use in `odaq_device.py` and return paths,
lengths and prefix costs in `observe_walk.py`. The separate `observe_ranks.py`
process runs SciPy on numeric vectors in the development environment.
It receives neither trial identifiers nor expected correlations.

With `ZIMT_OBSERVE_CALLS=1` the study launcher also writes a private
`<predictions>.calls.json` file in forward-call order. Each entry records
the sample rate, dtype, a SHA-256 digest for each stereo input in each role
(channel-major little-endian binary32), and the returned distance pairs.
We keep these observations on the study worker and disable them for timing.

We use `observe_score_laws.py` with `verify_wheel.py` to record the CPU path,
operator input dtypes, trailing sums and ordered mono scores for a supplied JSON
recipe. Each score matrix uses references as rows and predictions as columns.
We also return one scalar call and a permuted batch for each matrix. We keep
the witnesses, wheel edits and verdicts in [verifyzimtohrli](https://github.com/turian/verifyzimtohrli/issues/399).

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

We score three deterministic pairs and record each metric replica before
merging a single lane with two lanes. We use device 1 under ambient device 0
when available. A single GPU run cannot demonstrate cross-device restoration.
The observer reports no verdict. [The independent reader](https://github.com/turian/verifyzimtohrli/issues/274)
checks this separate probe of the wheel alongside the private study evidence.
