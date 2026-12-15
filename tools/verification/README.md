# Installed-wheel observations

We keep these tools outside the wheel and source distribution.
[VerifyZimtohrli](https://github.com/turian/verifyzimtohrli) pins this directory
by commit separately from the wheel under test. The verifier supplies the
inputs and checks the observations against its own expectations.

We check the installed files and wheel identity in `verify_wheel.py` before
loading the scorer. We record device use in `odaq_device.py` and return paths,
lengths and prefix costs in `observe_walk.py`. The separate `observe_ranks.py`
process runs SciPy on numeric vectors in the development environment.
It receives neither trial identifiers nor expected correlations.
