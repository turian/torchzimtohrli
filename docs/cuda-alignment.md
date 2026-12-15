# Can a device change the path without changing its endpoint?

We extend the [alignment precision example](alignment.md) to four frames.
One of 128 bins carries the values below. We set all other bins to zero.
The inputs are supplied, scaled frames, so the check isolates the
[rolling walk](https://github.com/turian/torchzimtohrli/issues/5).

| Reference | Estimate | Expected ordered pairs |
| --- | --- | --- |
| `0 0 0 0` | `0 0 0 0` | `00 11 22 33` |
| `0 0 4 0` | `0 3 1 1` | `00 11 21 22 32` |
| `0 0 4 0` | `0 3 (1 − 2⁻²⁴) 1` | `00 11 12 22 32` |

We write `ij` for the pair of frame indices $(i,j)$. The last two walks
differ only at their third point. At $(1,1)$ the second case has an axial
tie. In the third, advancing the estimate alone costs about
$3.85\times10^{-8}$ less. We round the interior prefix costs to binary32
as a negative control. The tie returns, and the checker must report the
wrong successor at step 1 even though the length and final pair agree.

We run `uv run --locked python -m pytest -q -rs tests/test_cuda_alignment.py`
for the CPU control. In a staged CUDA environment we use
`uv run --locked --no-sync python -m pytest -q -rs tests/test_cuda_alignment.py::test_cuda_alignment_controls`.
We require an executed CUDA test for a device observation. A skip leaves
that observation unmeasured.

We check the ordinary walk and its diagnostic replay on strided inputs
with repeated and permuted lanes, then run the near tie alone. We inspect
the output device and count scalar reads inside the walks. After the calls
we copy the results back for an independent row-major replay and require
exact ordered paths and lengths. These checks cover supplied frames only.
The [CUDA qualification](https://github.com/turian/torchzimtohrli/issues/22)
also requires the complete waveform corpus and a named hardware record.
