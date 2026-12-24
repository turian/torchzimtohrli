"""Execution-context contracts: @torch.compiler.disable and Zimtohrli dtype-cast hardening."""

from __future__ import annotations

import importlib.util
import statistics
import subprocess
import sys
import warnings

import pytest
import torch
import torch.nn as nn

from torchzimtohrli import zimtohrli, zimtohrli_details
from torchzimtohrli._api import distance, distance_batch

_HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
_REQUIRES_METRICS = pytest.mark.skipif(
    not _HAS_TORCHMETRICS, reason="requires torchzimtohrli[metrics]"
)
_REQUIRES_COMPILE = pytest.mark.skipif(
    sys.version_info >= (3, 15),
    reason="torch.compile is not supported on Python 3.15+",
)


def _sample_pair(length: int = 16, *, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    ref = torch.linspace(-0.75, 0.75, length, device=device, dtype=torch.float32)
    est = (ref.roll(5) * 0.65).contiguous()
    return est, ref


def _run_compile_subprocess(code: str) -> str:
    """Execute torch.compile checks in an isolated subprocess so Dynamo weakref caches
    never perturb sys.settrace-based interrupt tests in the main pytest process."""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (
        f"compile contract subprocess failed (rc={proc.returncode})\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return proc.stdout


_IMPORT_SPEED_AND_LAZY_DYNAMO_SCRIPT = r"""
import importlib.util
import sys
import time
import warnings

import torch

assert "torch._dynamo" not in sys.modules, "expected torch._dynamo absent after import torch"
filters_before = list(warnings.filters)

t0 = time.perf_counter()
import torchzimtohrli
elapsed_ms = (time.perf_counter() - t0) * 1000.0

assert "torch._dynamo" not in sys.modules, "import torchzimtohrli eagerly loaded torch._dynamo"
assert list(warnings.filters) == filters_before, "import torchzimtohrli mutated warnings.filters"

ref = torch.linspace(-0.75, 0.75, 16, dtype=torch.float32)
est = (ref.roll(5) * 0.65).contiguous()

_ = torchzimtohrli.zimtohrli(est, ref)
_ = torchzimtohrli.zimtohrli_details(reference=ref, degraded=est)
_ = torchzimtohrli.zimtohrli_to_mos(torch.tensor(0.01))
from torchzimtohrli._api import distance, distance_batch
_ = distance(ref, est)
_ = distance_batch(ref[None, None, :], est[None, None, :])
assert "torch._dynamo" not in sys.modules, "eager functional calls loaded torch._dynamo"
assert list(warnings.filters) == filters_before, "eager functional calls mutated warnings.filters"

if importlib.util.find_spec("torchmetrics") is not None:
    import torchmetrics  # noqa: F401

    filters_after_tm = list(warnings.filters)
    metric = torchzimtohrli.Zimtohrli()
    _ = metric(est, ref)
    metric.update(est, ref)
    _ = metric.compute()
    assert "torch._dynamo" not in sys.modules, "eager Zimtohrli calls loaded torch._dynamo"
    assert list(warnings.filters) == filters_after_tm, "eager Zimtohrli calls mutated warnings.filters"

if sys.version_info < (3, 15):
    import torch._dynamo  # noqa: F401

    filters_after_dynamo = list(warnings.filters)
    _ = torchzimtohrli.zimtohrli(est, ref)
    assert list(warnings.filters) == filters_after_dynamo, (
        "calling zimtohrli after torch._dynamo import mutated warnings.filters"
    )
print(f"{elapsed_ms:.6f}")
"""


_FUNCTIONAL_COMPILE_SCRIPT = r"""
import inspect
import sys
import torch
from torchzimtohrli import zimtohrli, zimtohrli_details, zimtohrli_to_mos
from torchzimtohrli._api import _COMPILE_DISABLE_REASON, distance, distance_batch

_HAS_DISABLE_REASON = "reason" in inspect.signature(torch.compiler.disable).parameters

assert "torch._dynamo" not in sys.modules, "torch._dynamo loaded before torch.compile"

ref = torch.linspace(-0.75, 0.75, 16, dtype=torch.float32)
est = (ref.roll(5) * 0.65).contiguous()

# Warm eager call before any compile must not load torch._dynamo.
_ = zimtohrli(est, ref)
assert "torch._dynamo" not in sys.modules

def outer_pre(x):
    return torch.tanh(x * 0.9 + 0.05) * 0.95

def run_zimtohrli(x, target):
    return zimtohrli(outer_pre(x), target) * 2.5 + 0.125

def run_zimtohrli_details(x, target):
    return zimtohrli_details(reference=target, degraded=outer_pre(x)).distance * 2.5 + 0.125

def run_distance(x, target):
    return distance(target, outer_pre(x)) * 2.5 + 0.125

def run_distance_batch(x, target):
    return distance_batch(target, outer_pre(x)).sum() * 2.5 + 0.125

# 1. aot_eager forward + backward bitwise parity with eager
for name, fn, x_base, r_base in [
    ("zimtohrli", run_zimtohrli, est, ref),
    ("zimtohrli_details", run_zimtohrli_details, est, ref),
    ("distance", run_distance, est, ref),
    ("distance_batch", run_distance_batch, est[None, None, :], ref[None, None, :]),
]:
    x_e = x_base.detach().clone().requires_grad_(True)
    y_e = fn(x_e, r_base)
    (g_e,) = torch.autograd.grad(y_e, x_e)

    compiled = torch.compile(fn, backend="aot_eager")
    x_c = x_base.detach().clone().requires_grad_(True)
    y_c = compiled(x_c, r_base)
    (g_c,) = torch.autograd.grad(y_c, x_c)

    assert torch.equal(y_e, y_c), f"{name}: compiled forward drifted from eager"
    assert torch.equal(g_e, g_c), f"{name}: compiled backward drifted from eager"
    assert torch.isfinite(y_c).all() and torch.isfinite(g_c).all()

# 1b. Exactly one clean graph break and zero extra compiled frames across reset()
for _ in range(2):
    torch.compiler.reset()
    exp = torch._dynamo.explain(run_zimtohrli)(est, ref)
    assert exp.graph_count == 2 and exp.graph_break_count == 1, (
        f"expected 2 graphs and 1 graph break, got {exp.graph_count} / {exp.graph_break_count}"
    )

# 1c. zimtohrli_to_mos compiles under aot_eager (including fullgraph=True) with
#     bitwise forward + backward parity with eager, short-circuiting _is_vmap_tensor
#     because torch.compiler.is_compiling() is checked first.
mos_in = torch.tensor([0.0, 0.005, 0.01, 0.05, 0.1, 1.0, 100.0], dtype=torch.float32)
d_e = mos_in.detach().clone().requires_grad_(True)
m_e = zimtohrli_to_mos(d_e)
(gm_e,) = torch.autograd.grad(m_e.sum(), d_e)

compiled_mos = torch.compile(zimtohrli_to_mos, backend="aot_eager", fullgraph=True)
d_c = mos_in.detach().clone().requires_grad_(True)
m_c = compiled_mos(d_c)
(gm_c,) = torch.autograd.grad(m_c.sum(), d_c)

assert torch.equal(m_e, m_c), "zimtohrli_to_mos: compiled forward drifted from eager"
assert torch.equal(gm_e, gm_c), "zimtohrli_to_mos: compiled backward drifted from eager"
assert torch.isfinite(m_c).all() and torch.isfinite(gm_c).all()

# 2. Planted negative control: unguarded traceable helper compiles cleanly under fullgraph=True
def unguarded_control(x, target):
    return (torch.tanh(x * 0.9) - target).square().mean()

ctrl_compiled = torch.compile(unguarded_control, backend="aot_eager", fullgraph=True)
assert torch.equal(ctrl_compiled(est, ref), unguarded_control(est, ref))

# 3. fullgraph=True rejects every disabled functional entry point naming that entry point
for name, expected_fn, fn in [
    ("zimtohrli", "zimtohrli", lambda x, r: zimtohrli(torch.tanh(x * 0.9), r)),
    ("zimtohrli_details", "zimtohrli_details", lambda x, r: zimtohrli_details(reference=r, degraded=torch.tanh(x * 0.9)).distance),
    ("distance", "distance", lambda x, r: distance(r, torch.tanh(x * 0.9))),
    ("distance_batch", "distance_batch", lambda x, r: distance_batch(r[None, None, :], torch.tanh(x * 0.9)[None, None, :])),
]:
    compiled_fg = torch.compile(fn, backend="aot_eager", fullgraph=True)
    try:
        compiled_fg(est, ref)
    except torch._dynamo.exc.Unsupported as exc:
        msg = str(exc)
        has_disable = "torch.compiler.disable" in msg or "torch._dynamo.disable" in msg
        has_reason = (not _HAS_DISABLE_REASON) or (_COMPILE_DISABLE_REASON in msg)
        assert (
            has_disable
            and has_reason
            and f"<function {expected_fn} at" in msg
        ), f"{name}: expected torch.compiler.disable graph-break naming {expected_fn}, got {exc!r}"
    else:
        raise AssertionError(f"{name}: expected torch._dynamo.exc.Unsupported under fullgraph=True")
"""


_METRIC_COMPILE_SCRIPT = r"""
import inspect
import sys
import torch
from torchzimtohrli import Zimtohrli
from torchzimtohrli._api import _COMPILE_DISABLE_REASON

_HAS_DISABLE_REASON = "reason" in inspect.signature(torch.compiler.disable).parameters

assert "torch._dynamo" not in sys.modules, "torch._dynamo loaded before torch.compile"

ref = torch.linspace(-0.75, 0.75, 16, dtype=torch.float32)
est = (ref.roll(5) * 0.65).contiguous()

def outer_pre(x):
    return torch.tanh(x * 0.9 + 0.05) * 0.95

# 1. Forward + backward bitwise parity with eager
m_eager = Zimtohrli()
m_comp = Zimtohrli()

def step_eager(x, target):
    return m_eager(outer_pre(x), target) * 2.0 + 0.25

def step_comp(x, target):
    return m_comp(outer_pre(x), target) * 2.0 + 0.25

x_e = est.detach().clone().requires_grad_(True)
y_e = step_eager(x_e, ref)
(g_e,) = torch.autograd.grad(y_e, x_e)
assert "torch._dynamo" not in sys.modules, "eager Zimtohrli step loaded torch._dynamo"

x_c = est.detach().clone().requires_grad_(True)
y_c = torch.compile(step_comp, backend="aot_eager")(x_c, ref)
(g_c,) = torch.autograd.grad(y_c, x_c)

assert torch.equal(y_e, y_c)
assert torch.equal(g_e, g_c)
assert torch.equal(m_eager.sum_distance, m_comp.sum_distance)
assert torch.equal(m_eager.total, m_comp.total)

# 2. Compiled update + compute matches eager bitwise
m_u_eager = Zimtohrli()
m_u_comp = Zimtohrli()

def update_and_compute_eager(x, target):
    m_u_eager.update(outer_pre(x), target)
    return m_u_eager.compute() * 3.0

def update_and_compute_comp(x, target):
    m_u_comp.update(outer_pre(x), target)
    return m_u_comp.compute() * 3.0

res_e = update_and_compute_eager(est, ref)
res_c = torch.compile(update_and_compute_comp, backend="aot_eager")(est, ref)
assert torch.equal(res_e, res_c)
assert torch.equal(m_u_eager.sum_distance, m_u_comp.sum_distance)
assert torch.equal(m_u_eager.total, m_u_comp.total)

# 3. fullgraph=True rejects forward, update, and compute naming each boundary
m_fg = Zimtohrli()
m_fg.update(est, ref)
for label, expected_fn, fn in [
    ("forward", "Zimtohrli.forward", lambda x, r: m_fg(outer_pre(x), r)),
    ("update", "_run_wrapped_update", lambda x, r: (m_fg.update(outer_pre(x), r), x.sum())[1]),
    ("compute", "_run_wrapped_compute", lambda x, r: m_fg.compute() + x.sum()),
]:
    compiled_fg = torch.compile(fn, backend="aot_eager", fullgraph=True)
    try:
        compiled_fg(est, ref)
    except torch._dynamo.exc.Unsupported as exc:
        msg = str(exc)
        has_disable = "torch.compiler.disable" in msg or "torch._dynamo.disable" in msg
        has_reason = (not _HAS_DISABLE_REASON) or (_COMPILE_DISABLE_REASON in msg)
        assert (
            has_disable
            and has_reason
            and f"<function {expected_fn} at" in msg
        ), f"Zimtohrli.{label}: expected graph-break naming {expected_fn}, got {exc!r}"
    else:
        raise AssertionError(f"Zimtohrli.{label}: expected Unsupported under fullgraph=True")
"""


@pytest.mark.skipif(sys.version_info >= (3, 14), reason="torch.jit.trace is not supported on Python 3.14+")
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_jit_trace_is_refused(device):
    # A trace skips the input checks, and it does not record the CUDA kernels.
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    samples = 1692 if device == "cpu" else 8192
    generator = torch.Generator().manual_seed(0)
    reference, degraded, other = (0.1 * torch.randn(3, samples, generator=generator)).to(device)
    for entry in (zimtohrli, lambda p, t: distance(t, p)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                traced = torch.jit.trace(entry, (degraded, reference), check_trace=False)
            except RuntimeError as error:
                assert "does not support torch.jit.trace" in str(error)
                continue
            observed = [traced(p, reference).item() for p in (degraded, other)]
            expected = [entry(p, reference).item() for p in (degraded, other)]
        with pytest.raises(ValueError):
            entry(10 * other, reference)
        pytest.fail(
            f"traced without error: eager {expected}, traced {observed}, "
            f"traced on out-of-range samples {traced(10 * other, reference).item()}"
        )


def test_import_and_eager_calls_do_not_load_dynamo_or_mutate_warnings():
    """Importing torchzimtohrli and eager scoring stay fast (3-run median < 100 ms) without loading torch._dynamo."""
    samples_ms = [
        float(_run_compile_subprocess(_IMPORT_SPEED_AND_LAZY_DYNAMO_SCRIPT).strip())
        for _ in range(3)
    ]
    median_ms = statistics.median(samples_ms)
    assert median_ms < 100.0, (
        f"median warm import torchzimtohrli took {median_ms:.1f} ms across runs {samples_ms} (limit 100 ms)"
    )


def test_public_entries_carry_compiler_disable_marker():
    """Every public scoring entry point carries lazy @torch.compiler.disable metadata (all Pythons)."""
    from torchzimtohrli._api import _COMPILE_DISABLE_REASON

    entries = [zimtohrli, zimtohrli_details, distance, distance_batch]
    if _HAS_TORCHMETRICS:
        from torchzimtohrli import metric as metric_module

        entries.extend(
            [
                metric_module.Zimtohrli.forward,
                metric_module._run_wrapped_update,
                metric_module._run_wrapped_compute,
            ]
        )
    for fn in entries:
        assert getattr(fn, "_torchdynamo_disable", False) is True, f"{fn!r} missing compiler.disable"
        assert getattr(fn, "_torchdynamo_disable_msg", None) == _COMPILE_DISABLE_REASON
        assert getattr(fn, "_torchdynamo_disable_recursive", False) is True
        # torch.compile(fn) would follow this attribute and trace the scorer.
        assert not hasattr(fn, "_torchdynamo_orig_callable")


@_REQUIRES_COMPILE
def test_torch_compile_aot_eager_and_fullgraph_functional_with_planted_control():
    """Outer compiled ops around zimtohrli/distance/distance_batch match eager bitwise and reject fullgraph."""
    _run_compile_subprocess(_FUNCTIONAL_COMPILE_SCRIPT)


_DIRECT_COMPILE_SCRIPT = r"""
import torch
from torchzimtohrli import zimtohrli, zimtohrli_details
from torchzimtohrli._api import distance, distance_batch

ref = torch.linspace(-0.75, 0.75, 16, dtype=torch.float32)
est = (ref.roll(5) * 0.65).contiguous()

graphs = []

def backend(graph_module, example_inputs):
    graphs.append(graph_module)
    return graph_module.forward

# Passing an entry point itself to torch.compile must not trace its internals.
# With dynamic=True the traced scorer also raised a RecursionError.
# With fullgraph=True there is no frame to compile. PyTorch 2.13 refuses that,
# and 2.7 to 2.12 run the function eagerly. Before 2.7, torch.compile cannot skip
# our wrapper's frame, so it rejects the disabled function the wrapper calls.
version = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])
refuses = version >= (2, 13)
rejects = version < (2, 7)

for dynamic in (False, True):
    for name, fn, args, kwargs in [
        ("zimtohrli", zimtohrli, (est, ref), {}),
        ("zimtohrli_details", zimtohrli_details, (), {"reference": ref, "degraded": est}),
        ("distance", distance, (ref, est), {}),
        ("distance_batch", distance_batch, (ref[None, None], est[None, None]), {}),
    ]:
        torch._dynamo.reset()
        out = torch.compile(fn, backend=backend, dynamic=dynamic)(*args, **kwargs)
        want = fn(*args, **kwargs)
        if name == "zimtohrli_details":
            out, want = out.distance, want.distance
        assert torch.equal(out, want), name
        assert not graphs, f"{name}: torch.compile traced {len(graphs)} graphs inside the scorer"

        torch._dynamo.reset()
        whole = torch.compile(fn, backend=backend, dynamic=dynamic, fullgraph=True)
        try:
            out = whole(*args, **kwargs)
        except RuntimeError as exc:
            if rejects:
                assert isinstance(exc, torch._dynamo.exc.Unsupported), f"{name}: {exc!r}"
                # distance and distance_batch are reported under their own names.
                assert f"<function {name} at" in str(exc), f"{name}: {exc!r}"
            else:
                assert refuses and "found no compiled frames" in str(exc), f"{name}: {exc!r}"
        else:
            assert not (refuses or rejects), f"{name}: expected RuntimeError from fullgraph=True"
            if name == "zimtohrli_details":
                out = out.distance
            assert torch.equal(out, want), name
        assert not graphs, f"{name}: fullgraph=True traced {len(graphs)} graphs inside the scorer"
"""


@_REQUIRES_COMPILE
def test_compiling_an_entry_point_itself_traces_nothing():
    _run_compile_subprocess(_DIRECT_COMPILE_SCRIPT)


def test_compiler_disable_preserves_torch_func_and_forward_ad():
    """Decorating public entry points with @torch.compiler.disable keeps torch.func and forward AD intact."""
    est, ref = _sample_pair(16)
    grad_fn = torch.func.grad(lambda x: zimtohrli(x, ref))
    g = grad_fn(est)
    assert g.shape == est.shape and torch.isfinite(g).all() and g.abs().max() > 0

    tangent = torch.ones_like(est)
    with torch.autograd.forward_ad.dual_level():
        dual_est = torch.autograd.forward_ad.make_dual(est, tangent)
        dual_out = zimtohrli(dual_est, ref)
        jvp_val = torch.autograd.forward_ad.unpack_dual(dual_out).tangent
    assert jvp_val is not None and torch.isfinite(jvp_val).all()
    torch.testing.assert_close(jvp_val, (g * tangent).sum(), rtol=1e-4, atol=1e-6)


@_REQUIRES_COMPILE
@_REQUIRES_METRICS
def test_torch_compile_aot_eager_metric_forward_update_compute_and_fullgraph():
    """Zimtohrli forward, update, and compute break cleanly under torch.compile and reject fullgraph."""
    _run_compile_subprocess(_METRIC_COMPILE_SCRIPT)


@_REQUIRES_METRICS
def test_zimtohrli_dtype_casts_before_and_after_update_with_planted_unguarded_control():
    """Zimtohrli preserves float64 sum_distance and int64 total across casts; unguarded Metric fails."""
    from torchmetrics import Metric

    from torchzimtohrli import Zimtohrli

    # Planted negative control: an unguarded torchmetrics.Metric subclass with float64 sum and
    # int64 total silently loses float64 precision under Lightning bf16-true (.to(dtype=bfloat16))
    # and loses both dtypes under .set_dtype(torch.bfloat16).
    class _UnguardedMetric(Metric):
        def __init__(self) -> None:
            super().__init__()
            self.add_state("sum_distance", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum")
            self.add_state("total", default=torch.tensor(0, dtype=torch.int64), dist_reduce_fx="sum")

        def update(self, val: torch.Tensor) -> None:
            self.sum_distance = self.sum_distance + val.double()
            self.total = self.total + 1

        def compute(self) -> torch.Tensor:
            return (self.sum_distance / self.total).float()

    class _LightningLikeModule(nn.Module):
        def __init__(self, metric: Metric) -> None:
            super().__init__()
            self.layer = nn.Linear(4, 4)
            self.metric = metric

    unguarded_parent = _LightningLikeModule(_UnguardedMetric())
    unguarded_parent.to(dtype=torch.bfloat16)
    assert unguarded_parent.metric.sum_distance.dtype == torch.bfloat16, (
        "planted negative control must demonstrate unguarded Metric downcasting under .to(dtype=bfloat16)"
    )
    unguarded_set = _UnguardedMetric()
    unguarded_set.set_dtype(torch.bfloat16)
    assert unguarded_set.sum_distance.dtype == torch.bfloat16
    assert unguarded_set.total.dtype == torch.bfloat16

    # Guarded Zimtohrli: test every cast before update AND after update/compute, direct & via parent.
    est, ref = _sample_pair(16)
    expected_single = zimtohrli(est, ref).double().item()
    bf16_template = torch.empty(1, dtype=torch.bfloat16)

    cast_ops = [
        ("half", lambda m: m.half()),
        ("bfloat16", lambda m: m.bfloat16()),
        ("float", lambda m: m.float()),
        ("double", lambda m: m.double()),
        ("to_bf16_kw", lambda m: m.to(dtype=torch.bfloat16)),
        ("to_f16_kw", lambda m: m.to(dtype=torch.float16)),
        ("to_f32_kw", lambda m: m.to(dtype=torch.float32)),
        ("to_bf16_pos", lambda m: m.to(torch.bfloat16)),
        ("to_tensor_bf16", lambda m: m.to(bf16_template)),
        ("to_cpu_bf16", lambda m: m.to(device="cpu", dtype=torch.bfloat16)),
        ("type_bf16", lambda m: m.type(torch.bfloat16)),
    ]

    for via_parent in (False, True):
        metric = Zimtohrli()
        target_mod: nn.Module = _LightningLikeModule(metric) if via_parent else metric

        # Apply every cast BEFORE any update
        for label, cast in cast_ops:
            cast(target_mod)
            assert metric.sum_distance.dtype == torch.float64, (via_parent, label, "before update")
            assert metric.total.dtype == torch.int64, (via_parent, label, "before update")
            assert metric.dtype == torch.float64, (via_parent, label, "before update _dtype")
            assert metric._defaults["sum_distance"].dtype == torch.float64
            assert metric._defaults["total"].dtype == torch.int64

        # Update, compute, then apply every cast AFTER update/compute
        metric.update(est, ref)
        before_mean = metric.compute()
        assert before_mean.dtype == torch.float32
        for label, cast in cast_ops:
            cast(target_mod)
            assert metric.sum_distance.dtype == torch.float64, (via_parent, label, "after update")
            assert metric.total.dtype == torch.int64, (via_parent, label, "after update")
            assert metric.dtype == torch.float64, (via_parent, label, "after update _dtype")
            assert metric._defaults["sum_distance"].dtype == torch.float64
            assert metric._defaults["total"].dtype == torch.int64
            assert torch.equal(metric.compute(), before_mean)

        # Parent layer itself DID cast under bfloat16 (proving the parent cast ran)
        if via_parent:
            target_mod.to(dtype=torch.bfloat16)
            assert target_mod.layer.weight.dtype == torch.bfloat16
            assert metric.sum_distance.dtype == torch.float64
            assert metric.total.dtype == torch.int64

        # Second update still accumulates accurately in float64/int64
        metric.update(est, ref)
        assert metric.total.item() == 2
        torch.testing.assert_close(
            metric.sum_distance,
            torch.tensor(2.0 * expected_single, dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )

    # Device moves remain honored (CPU -> meta with simultaneous dtype cast)
    metric_move = Zimtohrli()
    metric_move.to(device="meta", dtype=torch.bfloat16)
    assert metric_move.device == torch.device("meta")
    assert metric_move.sum_distance.device == torch.device("meta")
    assert metric_move.total.device == torch.device("meta")
    assert metric_move.sum_distance.dtype == torch.float64
    assert metric_move.total.dtype == torch.int64

    # Direct set_dtype also preserves float64/int64
    metric_sd = Zimtohrli()
    metric_sd.update(est, ref)
    metric_sd.set_dtype(torch.bfloat16)
    assert metric_sd.sum_distance.dtype == torch.float64
    assert metric_sd.total.dtype == torch.int64
    assert metric_sd.compute().dtype == torch.float32
