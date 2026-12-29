"""CPU-runnable regression guards and planted controls for CUDA audit and gradient probes."""

from __future__ import annotations

import ast
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
import shlex
import sys
import tomllib
from types import SimpleNamespace

import pytest
import torch

import test_constants_parity
import test_cuda_stress
from test_constants_parity import bitwise_diff
from tools import cuda_audit, modal_cuda, probe_gradients
from torchzimtohrli import _api, _cuda_fused, zimtohrli

REPO_ROOT = Path(__file__).resolve().parents[1]
CUDA_AUDIT_PATH = REPO_ROOT / "tools" / "cuda_audit.py"
NONFINITE_SCALARS = (float("nan"), float("inf"), float("-inf"))


def _scan_json_dumps_allow_nan_false(source: str, filename: str = "<string>") -> list[tuple[int, str]]:
    """Require an explicit false flag on dump(s), even with unpacked keywords."""
    tree = ast.parse(source, filename=filename)
    modules = {"json"}
    functions = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(n.asname or n.name for n in node.names if n.name == "json")
        if isinstance(node, ast.ImportFrom) and node.module == "json":
            functions.update(n.asname or n.name for n in node.names if n.name in {"dump", "dumps"})
    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_json_dumps = (
            isinstance(func, ast.Attribute)
            and func.attr in {"dump", "dumps"}
            and isinstance(func.value, ast.Name)
            and func.value.id in modules
        ) or (isinstance(func, ast.Name) and func.id in functions)
        if not is_json_dumps:
            continue
        allow_nan_kw = next((kw for kw in node.keywords if kw.arg == "allow_nan"), None)
        if allow_nan_kw is None or not (
            isinstance(allow_nan_kw.value, ast.Constant) and allow_nan_kw.value.value is False
        ):
            violations.append(
                (node.lineno, f"{filename}:{node.lineno}: JSON writers must pass allow_nan=False")
            )
    return violations


def test_cuda_audit_json_serialization_rejects_nonfinite_and_static_lint():
    """Every JSON emission in tools/cuda_audit.py enforces allow_nan=False."""
    for path in (CUDA_AUDIT_PATH, REPO_ROOT / "tools/probe_gradients.py", REPO_ROOT / "tests/test_cuda_stress.py"):
        assert _scan_json_dumps_allow_nan_false(path.read_text(), str(path.relative_to(REPO_ROOT))) == []

    # Planted negative control: bare json.dumps or allow_nan=True must fail the static check.
    bad_source = (
        "import json\n"
        "def f(x):\n"
        "    return json.dumps(x), json.dumps(x, allow_nan=True)\n"
    )
    violations = _scan_json_dumps_allow_nan_false(bad_source, "planted_json_dumps.py")
    assert len(violations) == 2
    aliases = """import json as j
from json import dumps, dump as write
j.dump(x, stream)
j.dumps(x, **options)
dumps(x, **{"allow_nan": True})
write(x, stream, allow_nan=policy)
write(x, stream, allow_nan=False, **options)
"""
    assert [line for line, _ in _scan_json_dumps_allow_nan_false(aliases)] == [3, 4, 5, 6]
    with pytest.raises(ValueError):
        test_cuda_stress._emit("planted", value=float("nan"))

    # Valid finite payload serializes cleanly.
    encoded = cuda_audit.serialize_audit_json({"ok": True, "max_abs_diff": 0.0, "cases": 2})
    assert json.loads(encoded) == {"ok": True, "max_abs_diff": 0.0, "cases": 2}

    # Planted NaN and +/-inf payloads must be rejected at top level and nested.
    for bad in NONFINITE_SCALARS:
        with pytest.raises(ValueError):
            cuda_audit.serialize_audit_json({"value": bad})
        with pytest.raises(ValueError):
            cuda_audit.serialize_audit_json({"nested": [{"diff": bad}]})


PASSES = "def test_passes():\n    pass\n"


@pytest.mark.parametrize("mismatches,body,ok", [
    ([], PASSES, True),
    (["planted"], PASSES, False),
    ([], PASSES + "def test_fails():\n    assert False\n", False),
    ([], PASSES + "import pytest\n@pytest.mark.skip\ndef test_skips():\n    pass\n", False),
    ([], "", False),
], ids=["passes", "mismatch", "failure", "skip", "no test"])
def test_the_constants_section_passes_only_if_every_test_runs(tmp_path, monkeypatch, mismatches, body, ok):
    """Run the section's own pytest command on a planted test file."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_constants_parity.py").write_text(body)
    monkeypatch.setattr(cuda_audit, "__file__", str(tmp_path / "tools/cuda_audit.py"))
    monkeypatch.setattr(test_constants_parity, "compare_device_constants", lambda *_: (["constant"], mismatches))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    recorded = []
    cuda_audit._suite_sections(lambda *section: recorded.append(section))
    ((name, passed, detail),) = recorded
    assert (name, passed) == ("constants_parity", ok), detail
    assert detail["mismatches"] == mismatches and detail["total_constants"] == 1


@pytest.mark.parametrize("failed", [None, "suites", "gpu"])
def test_the_worker_runs_every_section_and_fails_if_one_fails(monkeypatch, capsys, failed):
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setattr(cuda_audit, "_print_environment", lambda args: print("environment", args))
    monkeypatch.setattr(cuda_audit, "_suite_sections", lambda record: record("suites", failed != "suites", {}))
    monkeypatch.setattr(cuda_audit, "_gpu_sections", lambda args, record: record("gpu", failed != "gpu", {}))
    assert cuda_audit._worker_run(None) == int(failed is not None)
    first, *_, last = capsys.readouterr().out.splitlines()
    assert first == "environment None"
    summary = json.loads(last.removeprefix("CUDA_AUDIT_SUMMARY "))
    assert summary["ok"] is (failed is None)
    assert summary["sections"] == {name: name != failed for name in ("suites", "gpu")}


def test_the_environment_needs_a_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="BLOCKED: CUDA device unavailable"):
        cuda_audit._print_environment(None)


def test_no_gpu_section_has_disappeared():
    # These sections need a GPU, so here we only read which ones the source records.
    source = ast.parse(CUDA_AUDIT_PATH.read_text())
    (sections,) = (node for node in source.body if getattr(node, "name", None) == "_gpu_sections")

    def recorded(statements):
        return [ast.literal_eval(node.value.args[0]) for node in statements
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and ast.unparse(node.value.func) == "record"]

    # A definite call stands in the function itself, not under a condition.
    assert recorded(sections.body) == [
        "planted_sanitizer_controls", "sanitizer_workloads", "planted_kernel_controls", "fused_vs_unfused_cuda",
        "cpu_vs_cuda_differential", "non_contiguous_views", "heterogeneous_8lane_isolation", "backward_finiteness"]
    (optional,) = (node for node in sections.body if isinstance(node, ast.If) and recorded(node.body))
    assert ast.unparse(optional.test) == "not args.skip_cpp" and recorded(optional.body) == ["google_cpp_crosscheck"]
    # An early return would skip the later sections.
    assert not [node.lineno for node in ast.walk(sections) if isinstance(node, ast.Return)]


def test_update_finite_max_rejects_nan_and_infinities():
    """Explicitly reject nonfinite values instead of Python max(0.0, nan) == 0.0."""
    assert cuda_audit.update_finite_max(None, 0.0) == 0.0
    assert cuda_audit.update_finite_max(0.0, 1e-7) == 1e-7
    assert cuda_audit.update_finite_max(1e-7, 5e-8) == 1e-7
    assert cuda_audit.update_finite_max(1e-7, None) == 1e-7

    # Demonstrate Python's built-in max(0.0, nan) silently swallows NaN while our guard raises.
    assert max(0.0, float("nan")) == 0.0
    for bad in NONFINITE_SCALARS:
        with pytest.raises(ValueError, match="nonfinite residual"):
            cuda_audit.update_finite_max(0.0, bad)
        with pytest.raises(ValueError, match="must be finite"):
            cuda_audit.update_finite_max(bad, 0.0)


@pytest.mark.parametrize("bad", NONFINITE_SCALARS)
@pytest.mark.parametrize("field", ("google_cpp", "cuda_fused", "cpu_f32", "both_cpp_and_fused"))
def test_cpp_crosscheck_rejects_planted_nonfinite_operands(bad, field):
    """Planted NaN/+inf/-inf in any C++ cross-check operand must fail and stay strict-JSON safe."""
    passing_row = cuda_audit.evaluate_cpp_crosscheck_case(
        "clean_case",
        samples=63,
        sha="0000000000000000",
        cuda_fused=0.25,
        google_cpp=0.25,
        cpu_f32=0.25,
    )
    kwargs = {"cuda_fused": 0.25, "google_cpp": 0.25, "cpu_f32": 0.25}
    if field == "both_cpp_and_fused":
        kwargs["cuda_fused"] = bad
        kwargs["google_cpp"] = bad
        expected_fields = {"cuda_fused", "google_cpp"}
    else:
        kwargs[field] = bad
        expected_fields = {field}

    bad_row = cuda_audit.evaluate_cpp_crosscheck_case(
        "planted_bad_case",
        samples=65,
        sha="1111111111111111",
        **kwargs,
    )
    assert bad_row["finite"] is False
    assert expected_fields.issubset(set(bad_row["nonfinite_fields"]))

    # Include a passing 0.0-diff row first so max(0.0, nan) would have produced a false pass.
    summary = cuda_audit.aggregate_cpp_crosscheck([passing_row, bad_row], max_abs_tol=1e-6)
    assert summary["ok"] is False
    assert summary["nonfinite_count"] == 1
    assert summary["nonfinite_cases"][0]["case"] == "planted_bad_case"
    assert expected_fields.issubset(set(summary["nonfinite_cases"][0]["fields"]))
    # Strict RFC 8259 JSON serialization succeeds with no raw NaN/Infinity tokens.
    parsed = json.loads(cuda_audit.serialize_audit_json(summary))
    assert parsed["ok"] is False


def test_cpp_crosscheck_clean_threshold_overflow_and_raw_nan_guards():
    """Verify clean pass, tolerance breach, overflow residual, empty refusal, and raw NaN rows."""
    clean = [
        cuda_audit.evaluate_cpp_crosscheck_case(
            "case_a", samples=63, sha="aaaa", cuda_fused=0.25, google_cpp=0.25 + 5e-7, cpu_f32=0.25
        ),
        cuda_audit.evaluate_cpp_crosscheck_case(
            "case_b", samples=48000, sha="bbbb", cuda_fused=0.5, google_cpp=0.5
        ),
    ]
    ok_summary = cuda_audit.aggregate_cpp_crosscheck(clean, max_abs_tol=1e-6)
    assert ok_summary["ok"] is True
    assert ok_summary["nonfinite_count"] == 0
    assert ok_summary["max_abs_diff"] == pytest.approx(5e-7, rel=1e-5, abs=0.0)
    assert json.loads(cuda_audit.serialize_audit_json(ok_summary))["ok"] is True

    # Finite tolerance breach must fail cleanly.
    over_tol = [
        cuda_audit.evaluate_cpp_crosscheck_case(
            "over", samples=63, sha="cccc", cuda_fused=0.25, google_cpp=0.25 + 2e-6
        )
    ]
    over_summary = cuda_audit.aggregate_cpp_crosscheck(over_tol, max_abs_tol=1e-6)
    assert over_summary["ok"] is False and over_summary["nonfinite_count"] == 0

    # Finite operands whose difference overflows float64 to +inf must fail as nonfinite.
    overflow_row = cuda_audit.evaluate_cpp_crosscheck_case(
        "overflow", samples=63, sha="dddd", cuda_fused=1e308, google_cpp=-1e308
    )
    overflow_summary = cuda_audit.aggregate_cpp_crosscheck([overflow_row], max_abs_tol=1e-6)
    assert overflow_summary["ok"] is False and overflow_summary["nonfinite_count"] == 1
    assert json.loads(cuda_audit.serialize_audit_json(overflow_summary))["ok"] is False

    # Empty row list must never pass vacuously.
    assert cuda_audit.aggregate_cpp_crosscheck([], max_abs_tol=1e-6)["ok"] is False

    # Raw NaN injected directly into aggregate_cpp_crosscheck must also be rejected.
    raw_nan_summary = cuda_audit.aggregate_cpp_crosscheck(
        [{"case": "raw_nan", "abs_diff": float("nan"), "finite": True}], max_abs_tol=1e-6
    )
    assert raw_nan_summary["ok"] is False and raw_nan_summary["nonfinite_count"] == 1


@pytest.mark.parametrize("bad", NONFINITE_SCALARS)
@pytest.mark.parametrize("field", ("d_gpu", "ga_gpu", "gb_gpu", "d_cpu", "ga_cpu", "gb_cpu"))
def test_backward_finiteness_rejects_planted_nonfinite_gpu_and_cpu_tensors(bad, field):
    """Planted NaN/+inf/-inf in any GPU or CPU forward/gradient tensor must fail."""
    clean_entry = cuda_audit.evaluate_backward_case(
        "clean_bwd",
        d_gpu=torch.tensor(0.2, dtype=torch.float32),
        ga_gpu=torch.tensor([0.1, -0.2], dtype=torch.float32),
        gb_gpu=torch.tensor([-0.1, 0.3], dtype=torch.float32),
        d_cpu=torch.tensor(0.2, dtype=torch.float32),
        ga_cpu=torch.tensor([0.1, -0.2], dtype=torch.float32),
        gb_cpu=torch.tensor([-0.1, 0.3], dtype=torch.float32),
    )
    tensors = {
        "d_gpu": torch.tensor(0.2, dtype=torch.float32),
        "ga_gpu": torch.tensor([0.1, -0.2], dtype=torch.float32),
        "gb_gpu": torch.tensor([-0.1, 0.3], dtype=torch.float32),
        "d_cpu": torch.tensor(0.2, dtype=torch.float32),
        "ga_cpu": torch.tensor([0.1, -0.2], dtype=torch.float32),
        "gb_cpu": torch.tensor([-0.1, 0.3], dtype=torch.float32),
    }
    if tensors[field].ndim == 0:
        tensors[field] = torch.tensor(bad, dtype=torch.float32)
    else:
        tensors[field] = tensors[field].clone()
        tensors[field][1] = bad

    bad_entry = cuda_audit.evaluate_backward_case("planted_bwd_bad", **tensors)
    assert bad_entry["finite"] is False
    assert field in bad_entry["nonfinite_fields"]

    # Place a clean case first so max(0.0, nan) would have masked ga_cpu/gb_cpu NaN.
    summary = cuda_audit.aggregate_backward_finiteness(
        [clean_entry, bad_entry],
        reverse_refused=True,
        forward_refused=True,
        grad_abs_tol=1e-4,
    )
    assert summary["ok"] is False
    assert summary["nonfinite_grads"] == 1
    assert summary["nonfinite_cases"][0]["case"] == "planted_bwd_bad"
    assert field in summary["nonfinite_cases"][0]["fields"]
    parsed = json.loads(cuda_audit.serialize_audit_json(summary))
    assert parsed["ok"] is False


def test_backward_finiteness_clean_threshold_overflow_and_refusal_guards():
    """Verify backward aggregation checks refusal flags, tolerance, overflow, and raw NaN."""
    clean_cmp = cuda_audit.evaluate_backward_case(
        "small",
        d_gpu=torch.tensor(0.2, dtype=torch.float32),
        ga_gpu=torch.tensor([0.1, -0.2], dtype=torch.float32),
        gb_gpu=torch.tensor([-0.1, 0.3], dtype=torch.float32),
        d_cpu=torch.tensor(0.2, dtype=torch.float32),
        ga_cpu=torch.tensor([0.1 + 1e-6, -0.2], dtype=torch.float32),
        gb_cpu=torch.tensor([-0.1, 0.3], dtype=torch.float32),
    )
    clean_gpu_only = cuda_audit.evaluate_backward_case(
        "large_gpu_only",
        d_gpu=torch.tensor(0.3, dtype=torch.float32),
        ga_gpu=torch.tensor([0.5], dtype=torch.float32),
        gb_gpu=torch.tensor([-0.5], dtype=torch.float32),
    )
    ok_summary = cuda_audit.aggregate_backward_finiteness(
        [clean_cmp, clean_gpu_only],
        reverse_refused=True,
        forward_refused=True,
        grad_abs_tol=1e-4,
    )
    assert ok_summary["ok"] is True
    assert ok_summary["nonfinite_grads"] == 0
    assert ok_summary["compared_cpu_cases"] == 1
    assert json.loads(cuda_audit.serialize_audit_json(ok_summary))["ok"] is True

    # Missing autograd refusal must fail.
    assert not cuda_audit.aggregate_backward_finiteness(
        [clean_cmp], reverse_refused=False, forward_refused=True
    )["ok"]
    assert not cuda_audit.aggregate_backward_finiteness(
        [clean_cmp], reverse_refused=True, forward_refused=False
    )["ok"]
    assert not cuda_audit.aggregate_backward_finiteness(
        [], reverse_refused=True, forward_refused=True
    )["ok"]

    # Finite float32 residual overflow (3e38 - (-3e38) = inf) must fail as nonfinite.
    overflow_entry = cuda_audit.evaluate_backward_case(
        "overflow_grad",
        d_gpu=torch.tensor(0.2, dtype=torch.float32),
        ga_gpu=torch.tensor([3e38], dtype=torch.float32),
        gb_gpu=torch.tensor([0.0], dtype=torch.float32),
        d_cpu=torch.tensor(0.2, dtype=torch.float32),
        ga_cpu=torch.tensor([-3e38], dtype=torch.float32),
        gb_cpu=torch.tensor([0.0], dtype=torch.float32),
    )
    overflow_summary = cuda_audit.aggregate_backward_finiteness(
        [clean_cmp, overflow_entry], reverse_refused=True, forward_refused=True
    )
    assert overflow_summary["ok"] is False and overflow_summary["nonfinite_grads"] == 1
    assert json.loads(cuda_audit.serialize_audit_json(overflow_summary))["ok"] is False

    # Raw NaN grad_abs_diff injected directly into aggregator must fail.
    raw_nan_summary = cuda_audit.aggregate_backward_finiteness(
        [{"case": "raw", "compared_cpu": True, "finite": True, "grad_abs_diff": float("nan")}],
        reverse_refused=True,
        forward_refused=True,
    )
    assert raw_nan_summary["ok"] is False and raw_nan_summary["nonfinite_grads"] == 1


@pytest.mark.parametrize("bad", NONFINITE_SCALARS)
@pytest.mark.parametrize(
    "field",
    ("cpu_drive", "gpu_drive", "cpu_energy", "gpu_energy", "cpu_distances", "gpu_distances", "both_drive"),
)
def test_cpu_vs_cuda_differential_rejects_planted_nonfinite_tensors(bad, field):
    """Nonfinite drive, energy, or distance tensors (including identical-bit NaN) must fail."""
    def _base_tensors():
        return {
            "cpu_drive": torch.tensor([[0.1, 0.2]], dtype=torch.float32),
            "gpu_drive": torch.tensor([[0.1, 0.2]], dtype=torch.float32),
            "cpu_energy": torch.tensor([[[1.0, 2.0]]], dtype=torch.float32),
            "gpu_energy": torch.tensor([[[1.0, 2.0]]], dtype=torch.float32),
            "cpu_distances": torch.tensor([[0.05]], dtype=torch.float32),
            "gpu_distances": torch.tensor([[0.05]], dtype=torch.float32),
            "cpu_paths": torch.tensor([[[0, 0], [1, 1]]], dtype=torch.long),
            "gpu_paths": torch.tensor([[[0, 0], [1, 1]]], dtype=torch.long),
            "cpu_lengths": torch.tensor([2], dtype=torch.long),
            "gpu_lengths": torch.tensor([2], dtype=torch.long),
        }

    clean_entry = cuda_audit.evaluate_cpu_cuda_differential_case(
        "clean", bitwise_diff_fn=bitwise_diff, **_base_tensors()
    )
    clean_summary = cuda_audit.aggregate_cpu_cuda_differential([clean_entry])
    assert clean_summary["ok"] is True
    assert json.loads(cuda_audit.serialize_audit_json(clean_summary))["ok"] is True

    corrupted = _base_tensors()
    if field == "both_drive":
        corrupted["cpu_drive"][0, 0] = bad
        corrupted["gpu_drive"][0, 0] = bad
    else:
        corrupted[field].reshape(-1)[0] = bad
    bad_entry = cuda_audit.evaluate_cpu_cuda_differential_case(
        "planted_nonfinite", bitwise_diff_fn=bitwise_diff, **corrupted
    )
    summary = cuda_audit.aggregate_cpu_cuda_differential([clean_entry, bad_entry])
    assert summary["ok"] is False
    assert summary["nonfinite_count"] == 1
    assert json.loads(cuda_audit.serialize_audit_json(summary))["ok"] is False


def test_probe_gradients_observes_live_nsim_alignment_and_rejects_mismatch(monkeypatch):
    """probe_gradients must inspect the exact backend and alignment consumed by NSIM."""
    a, x = probe_gradients.waveform_pair(565)
    obs, grad = probe_gradients.gradient_at(a, x)
    assert obs["backend"] == "torch"
    assert obs["live_nsim_verified"] is True
    assert torch.isfinite(grad).all()

    # Direct observe() on a gradient-bearing public call without live instrumentation
    # must still force backend="torch" (never backend="auto") in _api._score.
    seen_backends: list[str | None] = []
    real_score = _api._score

    def record_backend(*args, **kwargs):
        seen_backends.append(kwargs.get("backend"))
        return real_score(*args, **kwargs)

    est = x.detach().clone().requires_grad_()
    score = zimtohrli(est, a)
    with monkeypatch.context() as patch:
        patch.setattr(_api, "_score", record_backend)
        direct_obs = probe_gradients.observe(a, est, score)
    assert seen_backends == ["torch"]
    assert direct_obs["backend"] == "torch"
    assert direct_obs["live_nsim_verified"] is False
    assert direct_obs["branch"] == obs["branch"]

    with torch.no_grad(), monkeypatch.context() as patch:
        estimate = zimtohrli(est, a)
        assert est.requires_grad and not estimate.requires_grad
        patch.setattr(_api, "_score", record_backend)
        probe_gradients.observe(a, est, estimate)
        assert seen_backends[-1] == "auto"

    with pytest.raises(RuntimeError, match="observed public backend .* differs from requested"):
        probe_gradients.observe(a, est, score, backend="torch", live={"backend": "cuda_fused"})
    diagnose = probe_gradients._diagnose_backend

    def wrong_backend(*args, **kwargs):
        trace, _ = diagnose(*args, **kwargs)
        return trace, "cuda_fused"

    with monkeypatch.context() as patch:
        patch.setattr(probe_gradients, "_diagnose_backend", wrong_backend)
        with pytest.raises(RuntimeError, match="diagnostic replay backend .* differs from observed"):
            probe_gradients.gradient_at(a, x)

    # Planted negative control A: if diagnostic replay yields a different alignment path
    # from the live gradient-bearing NSIM call, gradient_at must reject it loudly.
    def mismatched_diagnostic_score(*args, **kwargs):
        distances, trace = real_score(*args, **kwargs)
        if kwargs.get("diagnostics") and trace is not None:
            bad_paths = trace.paths.clone()
            bad_paths[0, 1, 0] = 1 - bad_paths[0, 1, 0]
            trace = replace(trace, paths=bad_paths)
        return distances, trace

    with monkeypatch.context() as patch:
        patch.setattr(_api, "_score", mismatched_diagnostic_score)
        with pytest.raises(RuntimeError, match="live NSIM alignment or scaled inputs differ"):
            probe_gradients.gradient_at(a, x)

    # Planted negative control B: if a gradient-bearing call ever touches cuda_fused.frontend,
    # gradient_at must fail loudly.
    real_zimtohrli = probe_gradients.zimtohrli

    def fused_side_effect(preds, target, *args, **kwargs):
        _cuda_fused.frontend(preds)
        return real_zimtohrli(preds, target, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_cuda_fused, "frontend", lambda pcm: None)
        patch.setattr(probe_gradients, "zimtohrli", fused_side_effect)
        with pytest.raises(RuntimeError, match="unexpectedly executed cuda_fused frontend"):
            probe_gradients.gradient_at(a, x)


def test_cuda_stress_gradient_helper_observes_live_route_and_rejects_fused_launch(monkeypatch):
    """test_cuda_stress._gradient observes the live NSIM route on 'torch' and refuses fused kernels."""
    a, x = probe_gradients.waveform_pair(565)
    value, grad, live_route = test_cuda_stress._gradient(a, x, "cpu")
    assert torch.isfinite(grad).all()
    assert value >= 0.0
    assert live_route == test_cuda_stress._route(a, x, "cpu", backend="torch")

    # Planted negative control: a fused frontend launch during _gradient must fail loudly.
    real_distance = test_cuda_stress.distance

    def distance_with_fused_side_effect(ref, est, *args, **kwargs):
        _cuda_fused.frontend(est)
        return real_distance(ref, est, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_cuda_fused, "frontend", lambda pcm: None)
        patch.setattr(test_cuda_stress, "distance", distance_with_fused_side_effect)
        with pytest.raises(AssertionError, match="fused front-end and walk launches"):
            test_cuda_stress._gradient(a, x, "cpu")


def test_default_gpu_run_accounts_for_every_cuda_test_file():
    """A new CUDA test file must join the default run or be named as outside it."""
    found = {f"tests/{path.name}" for path in (REPO_ROOT / "tests").glob("test_cuda*.py")}
    assert not set(modal_cuda.TESTS) & set(modal_cuda.NOT_DEFAULT)
    assert found == set(modal_cuda.TESTS) | set(modal_cuda.NOT_DEFAULT)


@pytest.mark.parametrize("flags", (["--gpu", "H100"], ["--timeout", "901"], ["--timeout", "0"]))
def test_cuda_audit_refuses_unbounded_spend(flags, monkeypatch):
    monkeypatch.setattr(cuda_audit, "stage", lambda *_: pytest.fail("staged"))
    with pytest.raises(SystemExit) as refusal:
        cuda_audit.main(["--commit", "0" * 40, *flags])
    assert refusal.value.code == 2


@pytest.mark.parametrize("gpu", ("H100", "A100-80GB"))
def test_modal_launcher_refuses_other_gpus(gpu, monkeypatch):
    """Only the release matrix's devices can be rented."""
    monkeypatch.setattr(modal_cuda, "stage", lambda *_: pytest.fail("staged"))
    monkeypatch.setattr("sys.argv", ["modal_cuda.py", "--commit", "0" * 40, "--gpu", gpu])
    with pytest.raises(SystemExit) as refusal:
        modal_cuda.main()
    assert refusal.value.code == 2


def _probe(monkeypatch, gpu, *, devices, fused=True):
    """Run the worker's environment probe against a described machine."""
    import sys
    from types import SimpleNamespace

    import torchzimtohrli

    none = SimpleNamespace(fp32_precision="none")
    fake = SimpleNamespace(
        __version__="fake", version=SimpleNamespace(cuda="13.0"),
        get_float32_matmul_precision=lambda: "highest",
        are_deterministic_algorithms_enabled=lambda: False,
        device=lambda *a: a,
        backends=SimpleNamespace(
            fp32_precision="none",
            cudnn=SimpleNamespace(version=lambda: 0, deterministic=False, benchmark=False,
                                  fp32_precision="none"),
            cuda=SimpleNamespace(matmul=none)),
        cuda=SimpleNamespace(
            is_available=lambda: bool(devices), device_count=lambda: len(devices),
            get_device_name=lambda i: devices[i][0],
            get_device_capability=lambda i: devices[i][1],
            get_device_properties=lambda i: SimpleNamespace(total_memory=devices[i][2] * 2**30)))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(torchzimtohrli, "_cuda_fused", SimpleNamespace(available=lambda _: fused))
    export = modal_cuda.expectation(gpu)
    monkeypatch.setenv("EXPECTED_GPU", shlex.split(export.removesuffix("; "))[1].split("=", 1)[1])
    exec(modal_cuda.ENVIRONMENT, {})


L40S = ("NVIDIA L40S", (8, 9), 45)


@pytest.mark.parametrize("gpu, devices, fused", (
    ("L40S", [], True),
    (None, [], True),
    ("L40S", [L40S], False),
    ("L40S", [("Tesla T4", (7, 5), 15)], True),
    ("L40S", [("NVIDIA L40S", (8, 6), 45)], True),
    ("L40S:2", [L40S], True),
    ("L40S:2", [L40S, ("Tesla T4", (7, 5), 15)], True),
    ("A100-40GB", [("NVIDIA H100 PCIe", (9, 0), 80)], True),
    ("L40S", [("NVIDIA L40S", (8, 9), 24)], True),
    ("A100-40GB", [("NVIDIA A100 80GB PCIe", (8, 0), 40)], True),
))
def test_gpu_run_fails_without_the_requested_device(gpu, devices, fused, monkeypatch):
    with pytest.raises(SystemExit, match="GPU_CHECK FAILED"):
        _probe(monkeypatch, gpu, devices=devices, fused=fused)


@pytest.mark.parametrize("gpu, devices", (
    ("L40S", [L40S]),
    ("L40S:2", [L40S, L40S]),
    ("A100-40GB", [("NVIDIA A100 80GB PCIe", (8, 0), 80)]),
    (None, [L40S]),
))
def test_gpu_run_accepts_the_requested_device(gpu, devices, monkeypatch):
    _probe(monkeypatch, gpu, devices=devices)


@pytest.mark.parametrize("launcher", ("modal_cuda", "cuda_audit"))
def test_launchers_refuse_an_unpublished_commit_before_allocating(launcher, monkeypatch):
    import sys
    import urllib.error
    import urllib.request

    def missing(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", missing)
    monkeypatch.setattr(sys, "path", list(sys.path))
    argv = ["--commit", "0" * 40, "--run"]
    monkeypatch.setattr(sys, "argv", [f"{launcher}.py", *argv])
    module = {"modal_cuda": modal_cuda, "cuda_audit": cuda_audit}[launcher]
    monkeypatch.setattr(module, "stage", lambda *_: pytest.fail("staged"))
    monkeypatch.setattr(module, "modal_run", lambda *_: pytest.fail("allocated"))
    with pytest.raises(SystemExit, match="not downloadable from public GitHub"):
        module.main() if launcher == "modal_cuda" else module.main(argv)


@pytest.mark.parametrize("gpu", ("none", "A100-40GB"))
def test_hugging_face_route_refuses_gpu_instead_of_renting_one(gpu, monkeypatch):
    monkeypatch.setattr(modal_cuda, "require_public_commit", lambda _: None)
    monkeypatch.setattr(modal_cuda.subprocess, "run", lambda *_, **__: pytest.fail("rented"))
    argv = ["modal_cuda.py", "--commit", "0" * 40, "--platform", "hf", "--gpu", gpu, "--run"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as refusal:
        modal_cuda.main()
    assert refusal.value.code == 2


def test_launchers_share_one_image_and_package_list():
    assert cuda_audit.IMAGE is modal_cuda.IMAGE and cuda_audit.stage is modal_cuda.stage
    assert cuda_audit.PACKAGES == (*modal_cuda.PACKAGES, "setuptools==84.2.1")


def test_audit_image_checks_both_cuda_downloads_before_installing():
    steps = [step.strip() for step in cuda_audit._SANITIZER_CMD.split("&&")]
    version = cuda_audit.SANITIZER_VERSION
    for digest, install in (
        (cuda_audit.CUDA_KEYRING_SHA256, "dpkg -i /tmp/cuda-keyring.deb"),
        (cuda_audit.SANITIZER_SHA256, f"apt-get install -y --no-install-recommends ./cuda-sanitizer-13-0_{version}"),
    ):
        assert len(digest) == 64
        check = next(i for i, s in enumerate(steps) if digest in s and s.endswith("sha256sum -c -"))
        assert check < next(i for i, s in enumerate(steps) if s.startswith(install))
    assert f"apt-get download cuda-sanitizer-13-0={version}" in steps


@pytest.mark.parametrize("fails", (False, True))
def test_shared_sandbox_is_bounded_and_always_terminated(fails, capsys):
    events = []

    class Sandbox:
        object_id = "box"

        @staticmethod
        def create(*command, **options):
            events.append((command, options["gpu"], options["cpu"], options["timeout"]))
            return Sandbox()

        def exec(self, *command):
            if fails:
                raise OSError("lost")
            return SimpleNamespace(stdout=["ran\n"], wait=lambda: 3)

        def terminate(self):
            events.append("terminated")

    app = SimpleNamespace(app_id="app", run=nullcontext)
    modal = SimpleNamespace(
        App=lambda name: app, Sandbox=Sandbox, enable_output=nullcontext, __version__="0"
    )

    def run():
        return modal_cuda.run_in_sandbox(
            modal, "name", "image", gpu="L4", cpus=4, seconds=900,
            banner=lambda ids: f"B {ids} modal={modal.__version__} d", command=("sh",),
        )

    if fails:
        with pytest.raises(OSError, match="lost"):
            run()
    else:
        assert run() == 3
        assert capsys.readouterr().out == "B app=app sandbox=box modal=0 d\nran\n"
    assert events == [(("sleep", "900"), "L4", (4, 4), 900), "terminated"]


@pytest.mark.parametrize("flavor, dry_run", (("cpu-basic", True), ("cpu-upgrade", True), ("t4-small", False)))
def test_hugging_face_cpu_flavor_is_a_dry_run(flavor, dry_run, monkeypatch):
    commands = []
    monkeypatch.setattr(modal_cuda, "require_public_commit", lambda _: None)
    monkeypatch.setattr(modal_cuda.subprocess, "run",
                        lambda command, **_: commands.append(command) or SimpleNamespace(returncode=0))
    argv = ["modal_cuda.py", "--commit", "0" * 40, "--platform", "hf", "--flavor", flavor, "--run"]
    monkeypatch.setattr("sys.argv", argv)
    assert modal_cuda.main() == 0
    (command,) = commands
    script = command[command.index("-c") + 1]
    assert ("export TORCHZIMTOHRLI_STRESS_DEVICE=cpu; " in script) == dry_run
    # The worker stops a run that expects a GPU and finds none.
    assert ("export EXPECTED_GPU=" in script) != dry_run

    monkeypatch.setattr("sys.argv", [*argv, "--env", "TORCHZIMTOHRLI_STRESS_DEVICE=cpu"])
    if dry_run:
        assert modal_cuda.main() == 0
    else:
        with pytest.raises(SystemExit) as refusal:
            modal_cuda.main()
        assert refusal.value.code == 2


def test_worker_packages_match_the_lock():
    """The GPU worker installs PACKAGES with pip, so uv.lock cannot pin them for it."""
    with open(REPO_ROOT / "uv.lock", "rb") as stream:
        locked = {}
        for package in tomllib.load(stream)["package"]:
            locked.setdefault(package["name"], set()).add(package["version"])

    def differing(pins):
        return [pin for pin in pins if {pin.partition("==")[2]} != locked.get(pin.partition("==")[0])]

    assert differing(modal_cuda.PACKAGES) == []
    # Negative controls: another version, no version and an unlocked package.
    for bad in ("numpy==2.5.4", "numpy", "not-locked==1.0"):
        assert differing((bad,)) == [bad]
