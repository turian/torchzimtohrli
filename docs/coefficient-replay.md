# Which coefficients change the first two frames?

We replay the [two-frame device observation](https://github.com/turian/torchzimtohrli/issues/22#issuecomment-7727599518)
with one drive tensor and several sets of [filterbank coefficients](../src/torchzimtohrli/_filterbank.py).
All substitutions are confined to the [diagnostic](../tests/test_coefficient_replay.py).

## Reproduce the comparison

We run the CPU controls with `uv run --locked python -m pytest -q tests/test_coefficient_replay.py`.
We reverse the order of either the rotation pair or the window pair on one
side. Providing the original words for the corrupted group must recover the
CPU baseline. Replacing an unrelated group must preserve the discrepancy.

For the checkpoint replay we use an environment already staged on the
chosen worker. On an authorized CUDA worker we run

```sh
OMP_NUM_THREADS=2 TORCHZIMTOHRLI_COEFFICIENTS=cuda \
  uv run --locked --offline --no-sync python -m pytest -q -s tests/test_coefficient_replay.py
```

Setting the selector to `cpu` runs the same two-frame comparison locally
on the CPU worker. Omitting it skips the checkpoint replay. A requested
but unavailable CUDA device gives `BLOCKED` and a failing test.

We generate the [14 stereo pairs](../tests/test_batch.py) at 384,000 samples
per channel. We take the first 1,159 samples of each reference lane followed
by each estimate lane. We keep 1,128 drive samples after 31 samples of FIR
lookahead. We check each copy by its binary32 words and start every trial
from the initial filter state. We substitute the rotation pair, the window
pair, decay and gain, then all six tensors. Finally we rerun the original
device coefficients and require exact recovery on that device.

## Read the record

We emit one `COEFFICIENT_REPLAY` JSON record. The left operand is CPU and
the right is the selected device, except in `restoration`, where both are
on the selected device. We reconstruct the elementary function inputs in
`terms` and inspect the actual tensors in `coefficients`. Each coefficient
change lists the zero-based index and the two hexadecimal binary32 words.
Frame positions use lane, frame, band order. We record first differences,
counts, maximum absolute residuals and SHA-256 of row-major little-endian
binary32 values, distinguishing the two signs of zero.

`MEASURED` means the controls ran. We permit residual differences even
with every coefficient shared. This experiment supplies no release budget,
native reference agreement or whole-recording parity claim.
