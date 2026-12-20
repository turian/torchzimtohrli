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
