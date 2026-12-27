"""Operand validation and zero-scalar-read contract checks for _nsim.nsim()."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from torchzimtohrli import _nsim
from torchzimtohrli._nsim import nsim, validate_nsim_operands


class _ScalarReadCounter(TorchDispatchMode):
    """Count device-to-host scalar reads. Other test modules import it from here."""

    def __init__(self) -> None:
        super().__init__()
        self.scalar_reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.scalar_reads += 1
        return func(*args, **(kwargs or {}))


def _valid_operands(device="cpu"):
    a = torch.arange(2 * 4 * 5, dtype=torch.float32, device=device).reshape(2, 4, 5)
    b = (a + 1.0) * 0.5
    paths = torch.tensor(
        [
            [[0, 0], [1, 1], [2, 2], [3, 3]],
            [[0, 0], [1, 0], [2, 1], [3, 2]],
        ],
        dtype=torch.long,
        device=device,
    )
    lengths = torch.tensor([4, 3], dtype=torch.long, device=device)
    return a, b, paths, lengths


def test_nsim_metadata_validation_rejects_bad_types_ranks_shapes_and_dtypes():
    a, b, paths, lengths = _valid_operands()

    # Non-tensor operand.
    with pytest.raises(TypeError, match="torch.Tensor"):
        nsim(a.tolist(), b, paths, lengths)  # type: ignore[arg-type]

    # Window validation including bool rejection.
    for kw in (
        {"step_window": -1},
        {"channel_window": -1},
        {"step_window": True},
        {"channel_window": False},
    ):
        with pytest.raises(ValueError, match="step_window and channel_window"):
            validate_nsim_operands(a, b, paths, lengths, **kw)
        with pytest.raises(ValueError, match="step_window and channel_window"):
            nsim(a, b, paths, lengths, **kw)

    # Wrong ranks.
    with pytest.raises(ValueError, match="3D"):
        nsim(a[0], b, paths, lengths)
    with pytest.raises(ValueError, match="3D"):
        nsim(a, b[0], paths, lengths)
    with pytest.raises(ValueError, match=r"paths must have shape \[lanes, steps, 2\]"):
        nsim(a, b, paths[0], lengths)
    with pytest.raises(ValueError, match="1D"):
        nsim(a, b, paths, lengths[:, None])

    # paths.shape[-1] != 2.
    for bad_width in (1, 3):
        bad_paths = torch.zeros((2, 4, bad_width), dtype=torch.long)
        with pytest.raises(ValueError, match=r"paths must have shape \[lanes, steps, 2\]"):
            validate_nsim_operands(a, b, bad_paths, lengths, check_bounds=False)
        with pytest.raises(ValueError, match=r"paths must have shape \[lanes, steps, 2\]"):
            nsim(a, b, bad_paths, lengths)

    # Mismatched lane counts.
    with pytest.raises(ValueError, match="matching lane counts"):
        nsim(a[:1], b, paths, lengths)
    with pytest.raises(ValueError, match="matching lane counts"):
        nsim(a, b[:1], paths, lengths)
    with pytest.raises(ValueError, match="matching lane counts"):
        nsim(a, b, paths[:1], lengths)
    with pytest.raises(ValueError, match="matching lane counts"):
        nsim(a, b, paths, lengths[:1])

    # Mismatched feature bins.
    with pytest.raises(ValueError, match="matching feature bins"):
        nsim(a, b[:, :, :4], paths, lengths)

    # Invalid dtypes for reference, estimate, paths, and lengths.
    with pytest.raises(TypeError, match="floating-point"):
        nsim(a.to(torch.int64), b, paths, lengths)
    with pytest.raises(TypeError, match="floating-point"):
        nsim(a, b.to(torch.int32), paths, lengths)
    with pytest.raises(TypeError, match="matching dtypes"):
        nsim(a, b.double(), paths, lengths)
    for bad_path_dtype in (torch.int32, torch.float32, torch.bool):
        with pytest.raises(TypeError, match="paths must have dtype torch.int64"):
            nsim(a, b, paths.to(bad_path_dtype), lengths)
    for bad_len_dtype in (torch.int32, torch.float32, torch.bool):
        with pytest.raises(TypeError, match="lengths must have dtype torch.int64"):
            nsim(a, b, paths, lengths.to(bad_len_dtype))

    # Metadata-only validation uses zero scalar reads.
    with _ScalarReadCounter() as counter:
        validate_nsim_operands(a, b, paths, lengths, check_bounds=False)
    assert counter.scalar_reads == 0


def test_nsim_coordinate_bounds_validation_and_padded_sentinels():
    a, b, paths, lengths = _valid_operands()
    # Lane 1 has length 3, so step 3 is padded and may carry out-of-range sentinels.
    padded_paths = paths.clone()
    padded_paths[1, 3] = torch.tensor([-999, 999], dtype=torch.long)
    validate_nsim_operands(a, b, padded_paths, lengths, check_bounds=True)
    baseline = nsim(a, b, padded_paths, lengths, validate_operands=True)
    assert torch.equal(baseline, nsim(a, b, paths, lengths))

    # Every out-of-bounds active coordinate must raise ValueError before gather.
    bad_coords = [
        (0, 0, [-1, 0]),
        (0, 3, [4, 0]),
        (1, 2, [0, -1]),
        (1, 2, [0, 4]),
    ]
    for lane, step, coord in bad_coords:
        broken = paths.clone()
        broken[lane, step] = torch.tensor(coord, dtype=torch.long)
        with pytest.raises(ValueError, match=r"active path coordinates"):
            validate_nsim_operands(a, b, broken, lengths, check_bounds=True)
        with pytest.raises(ValueError, match=r"active path coordinates"):
            nsim(a, b, broken, lengths, validate_operands=True)
        with pytest.raises(ValueError, match=r"active path coordinates"):
            nsim(a, b, broken, lengths)

    # Empty frame axis with positive length is rejected; with zero length returns 0.
    empty_a = a[:, :0, :]
    with pytest.raises(ValueError, match=r"active path coordinates"):
        nsim(empty_a, b, paths, lengths, validate_operands=True)
    zero_out = nsim(empty_a, b, paths, torch.zeros_like(lengths), validate_operands=True)
    assert torch.equal(zero_out, torch.zeros(2, dtype=torch.float32))


def test_nsim_bounds_check_planted_negative_control_rejects_before_gather():
    # Planted negative control: raw Tensor.gather raises RuntimeError on out-of-bounds
    # indices rather than clean ValueError; nsim must reject with ValueError before gather.
    a, b, paths, lengths = _valid_operands()
    broken = paths.clone()
    broken[0, 1, 0] = 99
    with pytest.raises(RuntimeError):
        a.gather(1, broken[..., :1].expand(-1, -1, a.size(2)))
    with pytest.raises(ValueError, match=r"active path coordinates"):
        nsim(a, b, broken, lengths, validate_operands=True)


def test_nsim_vmap_masks_out_of_bounds_coords_with_zero_scalar_reads():
    a, b, paths, lengths = _valid_operands()
    a_v = a.unsqueeze(1)
    b_v = b.unsqueeze(1)
    p_v = paths.unsqueeze(1)
    l_v = lengths.unsqueeze(1)

    # The first mapped call imports Dynamo, which reads a scalar of its own on PyTorch 2.6 and 2.7.
    torch.func.vmap(nsim)(a_v, b_v, p_v, l_v)
    with _ScalarReadCounter() as counter:
        clean = torch.func.vmap(nsim)(a_v, b_v, p_v, l_v)
    assert counter.scalar_reads == 0
    expected = torch.stack([nsim(a_v[i], b_v[i], p_v[i], l_v[i]) for i in range(2)])
    assert torch.equal(clean, expected)

    bad_p = p_v.clone()
    bad_p[0, 0, 1, 0] = 99
    with _ScalarReadCounter() as counter:
        masked = torch.func.vmap(nsim)(a_v, b_v, bad_p, l_v)
    assert counter.scalar_reads == 0
    assert torch.isnan(masked[0]).all()
    assert torch.equal(masked[1], expected[1])

    with pytest.raises(RuntimeError, match="validate_operands=True"):
        torch.func.vmap(lambda x, y, p, l: nsim(x, y, p, l, validate_operands=True))(
            a_v, b_v, p_v, l_v
        )


def test_nsim_vmap_under_grad_masks_out_of_range_lengths():
    a, b, paths, lengths = _valid_operands()
    a_v, b_v, p_v, l_v = (x.unsqueeze(1) for x in (a, b, paths, lengths))
    grad = torch.func.grad(lambda x, y, p, n: nsim(x, y, p, n).sum())

    expected = torch.stack([grad(a_v[i], b_v[i], p_v[i], l_v[i]) for i in range(2)])
    assert expected.any()
    assert torch.equal(torch.func.vmap(grad)(a_v, b_v, p_v, l_v), expected)


@pytest.mark.parametrize("fault", ["length", "path"])
def test_nsim_mapped_gradient_of_a_bad_lane_is_nan_not_zero(fault):
    # The second pair of lanes shares one batch with a bad lane. A zero gradient
    # for the bad lane would be silent: torch.func.grad returns no value to check.
    a, b, paths, lengths = _valid_operands()
    a_v, b_v, p_v, l_v = (x.unsqueeze(1).clone() for x in (a, b, paths, lengths))
    total = lambda x, y, p, n: nsim(x, y, p, n).sum()
    grad = torch.func.grad(total, argnums=(0, 1))
    expected = [grad(a_v[i], b_v[i], p_v[i], l_v[i]) for i in range(2)]
    if fault == "length":
        l_v[0] = 99
    else:
        p_v[0, 0, 1, 0] = 99

    for transform in (grad, torch.func.jacrev(total, argnums=(0, 1))):
        got = torch.func.vmap(transform)(a_v, b_v, p_v, l_v)
        for operand in range(2):
            assert torch.isnan(got[operand][0]).all()
            assert torch.equal(got[operand][1], expected[1][operand])
    forward = torch.func.vmap(torch.func.jacfwd(nsim))(a_v, b_v, p_v, l_v)
    assert torch.isnan(forward[0]).all() and torch.isfinite(forward[1]).all()


@pytest.mark.parametrize("fault", ["length", "path"])
def test_nsim_compiles_as_one_graph_and_marks_a_bad_lane(fault):
    a, b, paths, lengths = _valid_operands()
    expected = nsim(a, b, paths, lengths)
    reference = a.clone().requires_grad_()
    (expected_grad,) = torch.autograd.grad(nsim(reference, b, paths, lengths).sum(), reference)

    torch._dynamo.reset()
    # Dynamo cannot trace a custom Function with setup_context before PyTorch 2.6.
    one_graph = torch.__version__ >= "2.6"
    compiled = torch.compile(nsim, backend="aot_eager", fullgraph=one_graph)
    assert torch.equal(compiled(a, b, paths, lengths), expected)

    if fault == "length":
        lengths[0] = 99
    else:
        paths[0, 1, 0] = 99
    similarity = compiled(a, b, paths, lengths)
    assert torch.isnan(similarity[0]) and torch.equal(similarity[1], expected[1])
    # _TrailingSum has a custom jvp, which Dynamo cannot trace with gradients on,
    # so the compiled backward runs without fullgraph.
    similarity = torch.compile(nsim, backend="aot_eager")(reference, b, paths, lengths)
    assert torch.isnan(similarity[0]) and torch.equal(similarity[1], expected[1])
    (grad,) = torch.autograd.grad(similarity.sum(), reference)
    assert torch.isnan(grad[0]).all()
    assert torch.equal(grad[1], expected_grad[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_nsim_keeps_zero_scalar_reads_and_supports_diagnostic_validation():
    device = torch.device("cuda", torch.cuda.current_device())
    a, b, paths, lengths = _valid_operands(device=device)
    bad_paths = paths.clone()
    bad_paths[0, 2, 1] = 99

    # Production path (validate_operands=False): zero scalar reads even on bad active coords.
    with _ScalarReadCounter() as counter:
        valid_out = nsim(a, b, paths, lengths)
        bad_out = nsim(a, b, bad_paths, lengths)
    assert counter.scalar_reads == 0
    assert torch.isfinite(valid_out).all()
    assert torch.isnan(bad_out[0]) and torch.equal(bad_out[1], valid_out[1])

    # Diagnostic path (validate_operands=True): rejects invalid active coords cleanly.
    with pytest.raises(ValueError, match=r"active path coordinates"):
        nsim(a, b, bad_paths, lengths, validate_operands=True)
    with pytest.raises(ValueError, match=r"active path coordinates"):
        validate_nsim_operands(a, b, bad_paths, lengths, check_bounds=True)

    # Metadata checks still reject invalid shapes/dtypes on CUDA with zero scalar reads.
    with _ScalarReadCounter() as counter:
        with pytest.raises(ValueError, match=r"paths must have shape \[lanes, steps, 2\]"):
            nsim(a, b, paths[..., :1], lengths)
    assert counter.scalar_reads == 0


@pytest.mark.parametrize("fault", ["length", "path"])
def test_nsim_mapped_second_derivative_of_a_bad_lane_is_nan_not_zero(fault):
    # A NaN times a sum of the operands has a NaN gradient and a zero Hessian,
    # which a caller of torch.func.hessian would read as a real curvature.
    a, b, paths, lengths = _valid_operands()
    a_v, b_v, p_v, l_v = (x.unsqueeze(1).clone() for x in (a, b, paths, lengths))
    total = lambda x, y, p, n: nsim(x, y, p, n).sum()
    forward = torch.func.hessian(total, argnums=(0, 1))
    reverse = torch.func.jacrev(torch.func.jacrev(total, argnums=(0, 1)), argnums=(0, 1))
    expected = torch.func.vmap(forward)(a_v, b_v, p_v, l_v)
    if fault == "length":
        l_v[0] = 99
    else:
        p_v[0, 0, 1, 0] = 99

    for transform in (forward, reverse):
        got = torch.func.vmap(transform)(a_v, b_v, p_v, l_v)
        for row, expected_row in zip(got, expected):
            for block, expected_block in zip(row, expected_row):
                assert torch.isnan(block[0]).all()
                torch.testing.assert_close(block[1], expected_block[1])


def test_nsim_mapped_third_derivative_of_a_bad_lane_is_nan_not_zero():
    a = torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)
    paths = torch.tensor([[[0, 0], [1, 1]]]).repeat(2, 1, 1, 1)
    lengths = torch.tensor([[99], [2]])
    total = lambda x, p, n: nsim(x, (x.detach() + 1) * 0.5, p, n).sum()
    third = torch.func.jacfwd(torch.func.hessian(total))
    got = torch.func.vmap(third)(a, paths, lengths)
    assert torch.isnan(got[0]).all() and torch.isfinite(got[1]).all()
