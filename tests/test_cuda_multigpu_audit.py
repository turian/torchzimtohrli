"""Multi-GPU correctness audit tests: fast CPU AST lint tripwires, boundary guard checks,
and L4:2 campaign tests (P0.1-P0.6) for https://github.com/turian/torchzimtohrli/issues/319.

CPU AST lint tripwires and boundary-guard unit tests always run on PR CI (< 1 s).
Real multi-GPU tests skip cleanly when fewer than 2 distinct CUDA devices are available,
and hard-fail when ``TORCHZIMTOHRLI_MULTIGPU_REQUIRED=1`` is set (campaign mode).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from torchzimtohrli import _alignment, _api, _cuda_fused, _inputs, _nsim, zimtohrli
from torchzimtohrli._api import distance, distance_batch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "torchzimtohrli"
AUDIT_SCRIPT = REPO_ROOT / "tools" / "multigpu_audit.py"
HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None


# ---------------------------------------------------------------------------
# Fast (< 1 s) CPU AST lint tripwires (P0.5)
# ---------------------------------------------------------------------------


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _is_cuda_device_context(item: ast.withitem) -> bool:
    ctx = item.context_expr
    if not isinstance(ctx, ast.Call):
        return False
    name = _dotted_name(ctx.func)
    return name in ("torch.cuda.device", "cuda.device", "_cuda_device_guard") or (
        name is not None and name.endswith("._device_guard")
    )


def _is_cuda_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value == "cuda"


def _has_device_param(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    all_args = [
        *fn.args.posonlyargs,
        *fn.args.args,
        *fn.args.kwonlyargs,
    ]
    for arg in all_args:
        if arg.arg == "device" or "device" in arg.arg:
            return True
        if arg.annotation is not None:
            ann_name = _dotted_name(arg.annotation)
            if ann_name is not None and "device" in ann_name.lower():
                return True
    return False


def _is_cache_decorator(node: ast.AST) -> bool:
    target = node.func if isinstance(node, ast.Call) else node
    name = _dotted_name(target)
    return name in ("lru_cache", "functools.lru_cache", "cache", "functools.cache")


def _unwrap_cache_call(node: ast.AST) -> str | None:
    """Return target function name if node is cache(fn) or lru_cache(...)(fn)."""
    if not isinstance(node, ast.Call):
        return None
    fn_name = _dotted_name(node.func)
    if fn_name in ("cache", "functools.cache", "lru_cache", "functools.lru_cache"):
        if len(node.args) == 1 and isinstance(node.args[0], ast.Name):
            return node.args[0].id
    if isinstance(node.func, ast.Call):
        inner = _dotted_name(node.func.func)
        if inner in ("lru_cache", "functools.lru_cache") and len(node.args) == 1:
            if isinstance(node.args[0], ast.Name):
                return node.args[0].id
    return None


def scan_source_for_multigpu_hazards(source: str, filename: str = "<string>") -> list[tuple[str, int, str]]:
    """Return (rule_id, lineno, message) violations for multi-GPU AST tripwires."""
    tree = ast.parse(source, filename=filename)
    violations: list[tuple[str, int, str]] = []

    fn_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_defs[node.name] = node

    # Track private wrapper caches `name = cache(fn)` where fn takes a device param.
    private_device_caches: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            wrapped = _unwrap_cache_call(node.value)
            if wrapped is not None and wrapped in fn_defs and _has_device_param(fn_defs[wrapped]):
                if not target_name.startswith("_"):
                    violations.append((
                        "unnormalized-device-cache",
                        node.lineno,
                        f"{filename}:{node.lineno}: public cached wrapper {target_name!r} wraps "
                        f"device-taking {wrapped!r} without normalizing torch.device",
                    ))
                else:
                    private_device_caches[target_name] = node.lineno

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self._cuda_device_depth = 0
            self._fn_stack: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._check_fn_decorators(node)
            self._fn_stack.append(node)
            self.generic_visit(node)
            self._fn_stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._check_fn_decorators(node)
            self._fn_stack.append(node)
            self.generic_visit(node)
            self._fn_stack.pop()

        def _check_fn_decorators(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            if _has_device_param(node):
                for dec in node.decorator_list:
                    if _is_cache_decorator(dec):
                        violations.append((
                            "unnormalized-device-cache",
                            node.lineno,
                            f"{filename}:{node.lineno}: @cache/@lru_cache directly decorates "
                            f"device-taking function {node.name!r}; normalize torch.device before caching",
                        ))

        def visit_With(self, node: ast.With) -> None:
            entering = any(_is_cuda_device_context(item) for item in node.items)
            for item in node.items:
                self.visit(item.context_expr)
                if item.optional_vars is not None:
                    self.visit(item.optional_vars)
            if entering:
                self._cuda_device_depth += 1
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                if entering:
                    self._cuda_device_depth -= 1

        def visit_Call(self, node: ast.Call) -> None:
            name = _dotted_name(node.func)

            # Rule 1: Ban bare is_current_stream_capturing() outside with torch.cuda.device(...).
            if name == "is_current_stream_capturing" or (
                name is not None and name.endswith(".is_current_stream_capturing")
            ):
                if self._cuda_device_depth == 0:
                    violations.append((
                        "bare-capture-query",
                        node.lineno,
                        f"{filename}:{node.lineno}: {name}() called outside with torch.cuda.device(...)",
                    ))

            # Rule 2: Ban unindexed "cuda" literals in device construction / allocation / .to().
            if name in ("torch.device", "device"):
                if len(node.args) == 1 and not node.keywords and _is_cuda_literal(node.args[0]):
                    violations.append((
                        "unindexed-cuda-literal",
                        node.lineno,
                        f"{filename}:{node.lineno}: unindexed torch.device('cuda') literal",
                    ))
            if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
                if node.args and _is_cuda_literal(node.args[0]):
                    violations.append((
                        "unindexed-cuda-literal",
                        node.lineno,
                        f"{filename}:{node.lineno}: unindexed .to('cuda') literal",
                    ))
            for kw in node.keywords:
                if kw.arg == "device" and _is_cuda_literal(kw.value):
                    violations.append((
                        "unindexed-cuda-literal",
                        node.lineno,
                        f"{filename}:{node.lineno}: unindexed device='cuda' keyword literal",
                    ))

            # Rule 3: Ban raw set_device / set_stream calls (must use context managers).
            if name is not None and (
                name in ("set_device", "set_stream")
                or name.endswith(".set_device")
                or name.endswith(".set_stream")
            ):
                violations.append((
                    "raw-device-or-stream-setter",
                    node.lineno,
                    f"{filename}:{node.lineno}: raw {name}() call banned; use context manager",
                ))

            # Rule 4b: Calls to private cache(fn) wrapping a device-taking function must normalize first.
            if isinstance(node.func, ast.Name) and node.func.id in private_device_caches:
                enclosing = self._fn_stack[-1] if self._fn_stack else None
                has_norm = False
                if enclosing is not None:
                    for sub in ast.walk(enclosing):
                        if (
                            isinstance(sub, ast.Call)
                            and _dotted_name(sub.func) == "_normalize_device"
                            and getattr(sub, "lineno", 10**9) < node.lineno
                        ):
                            has_norm = True
                            break
                if not has_norm:
                    violations.append((
                        "unnormalized-device-cache",
                        node.lineno,
                        f"{filename}:{node.lineno}: call to device cache {node.func.id!r} "
                        f"without prior _normalize_device()",
                    ))

            self.generic_visit(node)

    _Visitor().visit(tree)
    return violations


def test_src_ast_multigpu_lint_tripwires_pass():
    py_files = sorted(SRC_DIR.glob("*.py"))
    assert py_files, f"Expected package Python files under {SRC_DIR}"
    all_violations: list[tuple[str, int, str]] = []
    for path in py_files:
        all_violations.extend(
            scan_source_for_multigpu_hazards(path.read_text(encoding="utf-8"), str(path.relative_to(REPO_ROOT)))
        )
    assert not all_violations, "Multi-GPU AST lint violations:\n" + "\n".join(v[2] for v in all_violations)


def test_src_ast_multigpu_lint_planted_negative_controls():
    # 1. Bare is_current_stream_capturing() outside with torch.cuda.device(...)
    v1 = scan_source_for_multigpu_hazards(
        "import torch\ndef f():\n    return torch.cuda.is_current_stream_capturing()\n",
        "planted_bare_capture.py",
    )
    assert [r for r, _, _ in v1] == ["bare-capture-query"]

    # Control: guarded inside with torch.cuda.device(dev) passes cleanly
    v1_ok = scan_source_for_multigpu_hazards(
        "import torch\ndef f(dev):\n    with torch.cuda.device(dev):\n        return torch.cuda.is_current_stream_capturing()\n",
        "guarded_capture.py",
    )
    assert v1_ok == []

    # 2. Unindexed "cuda" literals in torch.device, device="cuda", and .to("cuda")
    v2 = scan_source_for_multigpu_hazards(
        "import torch\n"
        "def f(x):\n"
        "    d = torch.device('cuda')\n"
        "    a = torch.zeros(4, device='cuda')\n"
        "    return x.to('cuda'), d, a\n",
        "planted_unindexed_cuda.py",
    )
    assert [r for r, _, _ in v2] == ["unindexed-cuda-literal"] * 3

    # Control: device.type == "cuda" and torch.device("cuda", 1) pass cleanly
    v2_ok = scan_source_for_multigpu_hazards(
        "import torch\ndef f(d):\n    return d.type == 'cuda', torch.device('cuda', 1)\n",
        "indexed_cuda.py",
    )
    assert v2_ok == []

    # 3. Raw set_device / set_stream calls
    v3 = scan_source_for_multigpu_hazards(
        "import torch\ndef f(s):\n    torch.cuda.set_device(1)\n    torch.cuda.set_stream(s)\n",
        "planted_raw_setter.py",
    )
    assert [r for r, _, _ in v3] == ["raw-device-or-stream-setter"] * 2

    # 4. Un-normalized @lru_cache / @cache on torch.device
    v4a = scan_source_for_multigpu_hazards(
        "from functools import lru_cache\nimport torch\n@lru_cache\ndef f(device: torch.device):\n    return device\n",
        "planted_lru_cache.py",
    )
    assert [r for r, _, _ in v4a] == ["unnormalized-device-cache"]

    v4b = scan_source_for_multigpu_hazards(
        "from functools import cache\nimport torch\ndef _probe(device: torch.device):\n    return device\n"
        "_cached = cache(_probe)\ndef bad(device: torch.device):\n    return _cached(device)\n",
        "planted_unnormalized_private_cache.py",
    )
    assert [r for r, _, _ in v4b] == ["unnormalized-device-cache"]


# ---------------------------------------------------------------------------
# Fast CPU unit tests for boundary device guards & mixed-device rejection
# ---------------------------------------------------------------------------


def test_boundary_device_guard_unit_checks(monkeypatch):
    # CPU device is a no-op even when CUDA is unavailable.
    with _inputs._cuda_device_guard(torch.device("cpu")):
        pass

    target = torch.device("cuda", 1)
    events: list[tuple[str, object]] = []

    class _MockDeviceCtx:
        def __init__(self, dev):
            self.dev = dev

        def __enter__(self):
            events.append(("enter", self.dev))
            return self

        def __exit__(self, *exc):
            events.append(("exit", self.dev))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", _MockDeviceCtx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    # _check_not_capturing(target) enters torch.cuda.device(target) itself!
    with pytest.raises(RuntimeError, match="does not support CUDA graph capture"):
        _cuda_fused._check_not_capturing(target)
    assert events == [("enter", target), ("exit", target)]


def test_mixed_device_rejected_cleanly_on_cpu_meta():
    x_cpu = torch.zeros(64, dtype=torch.float32)
    x_meta = torch.empty(64, dtype=torch.float32, device="meta")

    with pytest.raises(ValueError, match="same device"):
        zimtohrli(x_cpu, x_meta)
    with pytest.raises(ValueError, match="same device"):
        distance(x_cpu, x_meta)
    with pytest.raises(ValueError, match="same device"):
        distance_batch(x_cpu.view(1, 1, 64), x_meta.view(1, 1, 64))
    with pytest.raises(ValueError, match="same device"):
        _api._score(x_cpu.view(1, 1, 64), x_meta.view(1, 1, 64))

    spec_cpu = torch.zeros((1, 4, 128), dtype=torch.float32)
    spec_meta = torch.empty((1, 4, 128), dtype=torch.float32, device="meta")
    with pytest.raises(ValueError, match="same device"):
        _alignment.align(spec_cpu, spec_meta)
    paths_cpu = torch.zeros((1, 4, 2), dtype=torch.long)
    lengths_cpu = torch.ones((1,), dtype=torch.long)
    with pytest.raises(ValueError, match="same device"):
        _nsim.nsim(spec_cpu, spec_meta, paths_cpu, lengths_cpu)

    if HAS_TORCHMETRICS:
        from torchzimtohrli import Zimtohrli

        metric = Zimtohrli()
        with pytest.raises(ValueError, match="same device"):
            metric.update(x_cpu, x_meta)
        with pytest.raises(ValueError, match="same device"):
            metric(x_cpu, x_meta)


# ---------------------------------------------------------------------------
# L4:2 Multi-GPU Campaign Tests (P0.1 - P0.6)
# ---------------------------------------------------------------------------


def _require_two_distinct_gpus() -> None:
    required = os.environ.get("TORCHZIMTOHRLI_MULTIGPU_REQUIRED") == "1"
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        msg = f"requires >= 2 CUDA devices (found {torch.cuda.device_count() if torch.cuda.is_available() else 0})"
        if required:
            pytest.fail(f"TORCHZIMTOHRLI_MULTIGPU_REQUIRED=1: {msg}")
        pytest.skip(msg)
    uuids = [str(getattr(torch.cuda.get_device_properties(i), "uuid", "")) for i in range(2)]
    if not uuids[0] or not uuids[1] or uuids[0] == uuids[1]:
        msg = f"requires 2 distinct GPU UUIDs (got {uuids!r})"
        if required:
            pytest.fail(f"TORCHZIMTOHRLI_MULTIGPU_REQUIRED=1: {msg}")
        pytest.skip(msg)


def _run_audit_subcell(subcell: str, *, timeout: int, extra_env: dict[str, str] | None = None) -> dict:
    assert AUDIT_SCRIPT.is_file(), f"Missing {AUDIT_SCRIPT}"
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-u", str(AUDIT_SCRIPT), "--subcell", subcell],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    marker = f"SUBCELL_JSON {subcell} "
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith(marker):
            payload = json.loads(line[len(marker) :])
    return {"rc": proc.returncode, "payload": payload, "stdout": proc.stdout, "stderr": proc.stderr}


def test_multigpu_required_env_hard_fails_when_under_2_gpus(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)

    monkeypatch.delenv("TORCHZIMTOHRLI_MULTIGPU_REQUIRED", raising=False)
    with pytest.raises(pytest.skip.Exception):
        _require_two_distinct_gpus()

    monkeypatch.setenv("TORCHZIMTOHRLI_MULTIGPU_REQUIRED", "1")
    with pytest.raises(pytest.fail.Exception, match="TORCHZIMTOHRLI_MULTIGPU_REQUIRED=1"):
        _require_two_distinct_gpus()


@pytest.mark.parametrize("cells", ["", " , "])
def test_audit_refuses_an_empty_cell_list(monkeypatch, capsys, cells):
    spec = importlib.util.spec_from_file_location("multigpu_audit_cli", AUDIT_SCRIPT)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    ran = []
    monkeypatch.setattr(audit, "run_worker", lambda selected, **options: ran.append(selected) or 0)
    monkeypatch.setattr(sys, "argv", ["multigpu_audit.py", "--worker", "--cells", cells])
    with pytest.raises(SystemExit) as stopped:
        audit.main()
    assert stopped.value.code == 2 and ran == []
    assert "check nothing" in capsys.readouterr().err
    # A named cell, or the packaging check on its own, still reaches the worker.
    for arguments, selected in ((["--cells", "p0_3"], ["p0_3"]), (["--cells", cells, "--check-dist"], [])):
        monkeypatch.setattr(sys, "argv", ["multigpu_audit.py", "--worker", *arguments])
        assert audit.main() == 0
        assert ran.pop() == selected


def test_p0_1_device_context_differential_sweep_and_vjp():
    _require_two_distinct_gpus()
    if not HAS_TORCHMETRICS:
        pytest.skip("requires torchzimtohrli[metrics]")
    res = _run_audit_subcell("p0_1", timeout=120)
    assert res["rc"] == 0 and res["payload"] and res["payload"]["status"] == "PASS", res


def test_p0_2_operator_census_and_device_shift_replay_oracle():
    _require_two_distinct_gpus()
    if not HAS_TORCHMETRICS:
        pytest.skip("requires torchzimtohrli[metrics]")
    res = _run_audit_subcell("p0_2_census", timeout=150, extra_env={"CUDA_LAUNCH_BLOCKING": "1"})
    assert res["rc"] == 0 and res["payload"] and res["payload"]["status"] == "PASS", res
    assert res["payload"]["has_ldexp"] is False
    assert res["payload"]["canary_backward_dispatch"] is True
    assert res["payload"]["canary_backward_profiler"] is True
    assert res["payload"]["clean_control_ok"] is True

    # Live torch.ldexp #435 positive control replayed through the exact same replay oracle helper
    ctrl = _run_audit_subcell("p0_2_ldexp_ctrl", timeout=60, extra_env={"CUDA_LAUNCH_BLOCKING": "1"})
    assert ctrl["rc"] == 0, f"Live torch.ldexp control exited {ctrl['rc']}: {ctrl}"
    assert ctrl["payload"] is not None, f"Missing payload from torch.ldexp control: {ctrl}"
    assert ctrl["payload"]["status"] in {"CAUGHT_EXCEPTION", "CAUGHT_MISMATCH"}, ctrl
    assert ctrl["payload"]["stage"] in {"shifted", "ulp", "device", "alloc_on_dev0"}, ctrl

    # Meta-control: patching torch.ldexp to execute on cuda:1 must NOT pass the control gate
    ctrl_patched = _run_audit_subcell(
        "p0_2_ldexp_ctrl",
        timeout=60,
        extra_env={"CUDA_LAUNCH_BLOCKING": "1", "TORCHZIMTOHRLI_TEST_PATCH_LDEXP": "1"},
    )
    assert ctrl_patched["rc"] == 1, f"Patched torch.ldexp control unexpectedly exited 0: {ctrl_patched}"
    assert (ctrl_patched["payload"] or {}).get("status") == "UNEXPECTED_MATCH", ctrl_patched


def test_p0_3_capture_query_correctness():
    _require_two_distinct_gpus()
    if not HAS_TORCHMETRICS:
        pytest.skip("requires torchzimtohrli[metrics]")
    res = _run_audit_subcell("p0_3", timeout=90)
    assert res["rc"] == 0 and res["payload"] and res["payload"]["status"] == "PASS", res


def test_p0_4_mixed_device_guard_and_zero_context_poisoning():
    _require_two_distinct_gpus()
    if not HAS_TORCHMETRICS:
        pytest.skip("requires torchzimtohrli[metrics]")
    res = _run_audit_subcell("p0_4", timeout=90, extra_env={"CUDA_LAUNCH_BLOCKING": "1"})
    assert res["rc"] == 0 and res["payload"] and res["payload"]["status"] == "PASS", res


def test_p0_5_side_stream_cold_warm_and_metric_lifecycle():
    _require_two_distinct_gpus()
    if not HAS_TORCHMETRICS:
        pytest.skip("requires torchzimtohrli[metrics]")
    res = _run_audit_subcell("p0_5", timeout=120)
    assert res["rc"] == 0 and res["payload"] and res["payload"]["status"] == "PASS", res


def test_p0_6_two_rank_nccl_ddp_smoke():
    _require_two_distinct_gpus()
    if not HAS_TORCHMETRICS:
        pytest.skip("requires torchzimtohrli[metrics]")
    res_std = _run_audit_subcell("p0_6_std", timeout=90)
    assert res_std["rc"] == 0 and res_std["payload"] and res_std["payload"]["status"] == "PASS", res_std
    res_nosd = _run_audit_subcell("p0_6_no_set_device", timeout=90)
    assert res_nosd["rc"] == 0 and res_nosd["payload"] and res_nosd["payload"]["status"] == "PASS", res_nosd
