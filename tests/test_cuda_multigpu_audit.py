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
from types import SimpleNamespace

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


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    """Map each absolutely imported local name to the name it was imported as."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update({a.asname: a.name for a in node.names if a.asname})
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            aliases.update({a.asname or a.name: f"{node.module}.{a.name}" for a in node.names})
    return aliases


def _resolved_name(node: ast.AST, aliases: dict[str, str]) -> str | None:
    name = _dotted_name(node)
    if name is None:
        return None
    head, dot, rest = name.partition(".")
    return aliases.get(head, head) + dot + rest


def _is_cuda_device_context(item: ast.withitem, aliases: dict[str, str]) -> bool:
    ctx = item.context_expr
    if not isinstance(ctx, ast.Call):
        return False
    name = _resolved_name(ctx.func, aliases)
    return name in ("torch.cuda.device", "cuda.device", "_cuda_device_guard") or (
        name is not None and name.endswith("._device_guard")
    )


def _is_cuda_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value == "cuda"


def _device_params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    found: set[str] = set()
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        # Unparsed, so that unions, Optional[...] and string annotations count too.
        annotation = ast.unparse(arg.annotation) if arg.annotation is not None else ""
        if "device" in arg.arg or "device" in annotation.lower():
            found.add(arg.arg)
    return found


_CACHE_NAMES = ("lru_cache", "functools.lru_cache", "cache", "functools.cache")


def _is_cache_decorator(node: ast.AST, aliases: dict[str, str]) -> bool:
    target = node.func if isinstance(node, ast.Call) else node
    return _resolved_name(target, aliases) in _CACHE_NAMES


def _unwrap_cache_call(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """Return target function name if node is cache(fn) or lru_cache(...)(fn)."""
    if not isinstance(node, ast.Call) or len(node.args) != 1:
        return None
    if not _is_cache_decorator(node.func, aliases):
        return None
    target = _dotted_name(node.args[0])
    return None if target is None else target.rsplit(".", 1)[-1]


def _is_normalize_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and (_dotted_name(node.func) or "").rsplit(".", 1)[-1] == "_normalize_device"


def _held(node: ast.AST, names: dict[str, str | None]) -> str | None:
    """Say whether an expression holds a raw or a normalized device, or a key made from one."""
    if _is_normalize_call(node):
        return "normalized"
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute):  # device.type and device.index are not devices.
        return None
    parts = [node.body, node.orelse] if isinstance(node, ast.IfExp) else ast.iter_child_nodes(node)
    kinds = [_held(part, names) for part in parts]
    if "raw" in kinds:
        return "raw"
    clean = "normalized" in kinds if isinstance(node, ast.Tuple) else isinstance(node, ast.IfExp) and None not in kinds
    return "normalized" if clean else None


def _held_names(fn: ast.FunctionDef | ast.AsyncFunctionDef, lineno: int) -> dict[str, str | None]:
    """Follow a function up to this line, and say which names then hold a raw or a normalized device."""
    def either(a: dict, b: dict) -> dict:
        pairs = {name: (a.get(name), b.get(name)) for name in a | b}
        return {name: "raw" if "raw" in pair else pair[0] and pair[1] for name, pair in pairs.items()}

    def follow(body: list[ast.stmt], names: dict) -> dict:
        for node in body:
            if node.lineno >= lineno:
                break
            # In the order that they can run.
            blocks = [getattr(node, "body", []), *(part.body for field in ("handlers", "cases")
                                                   for part in getattr(node, field, ()))]
            blocks += [getattr(node, field, []) for field in ("orelse", "finalbody")]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.end_lineno < lineno:
                    continue
                if not isinstance(node, ast.ClassDef):
                    names = names | dict.fromkeys(_device_params(node), "raw")
            if node.end_lineno >= lineno:
                for block in blocks:
                    if block and block[0].lineno <= lineno <= block[-1].end_lineno:
                        return follow(block, names)
                    if not isinstance(node, (ast.If, ast.Match)):  # An earlier block may have run before this one.
                        names = either(names, follow(block, names))
                return names
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                stored = [n.id for t in targets for n in ast.walk(t)
                          if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
                kind = _held(node.value, names)
                names = names | {n: kind or ("raw" if n in _device_params(fn) else None) for n in stored}
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                names = follow(node.body, names)
            elif isinstance(node, ast.If):
                # A device that has an index is normalized already.
                test = ast.unparse(node.test)
                indexed = {name: "normalized" for name in names if test == f"{name}.index is None"}
                names = either(follow(node.body, names), follow(node.orelse, names | indexed))
            else:
                for block in blocks:
                    names = either(names, follow(block, names))
        return names

    return follow(fn.body, dict.fromkeys(_device_params(fn), "raw"))


def _device_index(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    params = [arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args)]
    params = params[params[:1] in (["self"], ["cls"]):]  # A call of a method does not pass these.
    devices = _device_params(fn)
    return next((i for i, name in enumerate(params) if name in devices), len(params))


def _passes_normalized(call: ast.Call, index: int, fn: ast.AST | None) -> bool:
    """Whether a call to a private cache passes a normalized device."""
    passed = call.args[index:index + 1] or [kw.value for kw in call.keywords if kw.arg == "device"]
    names = {} if fn is None else _held_names(fn, call.lineno)
    return bool(passed) and _held(passed[0], names) == "normalized"


def _raw_device_key_line(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int | None:
    """Return the first line where a dict cache is keyed by an un-normalized device parameter."""
    lines = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Subscript):
            table, key = node.value, node.slice
        elif (
            isinstance(node, ast.Call)
            and node.args
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("get", "setdefault", "pop")
        ):
            table, key = node.func.value, node.args[0]
        else:
            continue
        name = (_dotted_name(table) or "").lower()
        if ("cache" in name or "locks" in name) and _held(key, _held_names(fn, node.lineno)) == "raw":
            lines.append(node.lineno)
    return min(lines, default=None)


def scan_source_for_multigpu_hazards(source: str, filename: str = "<string>") -> list[tuple[str, int, str]]:
    """Return (rule_id, lineno, message) violations for multi-GPU AST tripwires."""
    tree = ast.parse(source, filename=filename)
    aliases = _import_aliases(tree)
    violations: list[tuple[str, int, str]] = []

    def report(rule: str, lineno: int, message: str) -> None:
        violations.append((rule, lineno, f"{filename}:{lineno}: {message}"))

    # Every definition, since methods and functions often share a name.
    fns = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]

    # Private caches keyed by a raw device: callers must normalize the device first.
    private_device_caches: dict[str, int] = {}  # name -> position of the device argument

    # Dict caches keyed by a device parameter.
    for fn in fns:
        name = fn.name
        lineno = _raw_device_key_line(fn)
        if lineno is None:
            continue
        if name.startswith("_"):
            private_device_caches[name] = _device_index(fn)
        else:
            report("unnormalized-device-cache", lineno,
                   f"{name!r} keys a dict cache by an un-normalized torch.device")

    # Wrapper caches `name = cache(fn)` where fn takes a device, at any depth.
    stored: dict[ast.AST, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if len(targets) == 1 and (target := _dotted_name(targets[0])) is not None:
                stored[node.value] = target.rsplit(".", 1)[-1]
    for node in ast.walk(tree):
        wrapped = _unwrap_cache_call(node, aliases)
        takes_device = [f for f in fns if f.name == wrapped and _device_params(f)]
        if not takes_device:
            continue
        if stored.get(node, "").startswith("_"):
            private_device_caches[stored[node]] = _device_index(takes_device[0])
        else:
            report("unnormalized-device-cache", node.lineno,
                   f"public or unnamed cache wraps device-taking {wrapped!r} "
                   "without normalizing torch.device")

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self._cuda_device_depth = 0
            self._fn_stack: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

        def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            if _device_params(node) and any(
                _is_cache_decorator(dec, aliases) for dec in node.decorator_list
            ):
                report("unnormalized-device-cache", node.lineno,
                       f"@cache/@lru_cache directly decorates device-taking function "
                       f"{node.name!r}; normalize torch.device before caching")
            # A nested function can run after the enclosing device guard has exited.
            depth, self._cuda_device_depth = self._cuda_device_depth, 0
            self._fn_stack.append(node)
            self.generic_visit(node)
            self._fn_stack.pop()
            self._cuda_device_depth = depth

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Lambda(self, node: ast.Lambda) -> None:
            depth, self._cuda_device_depth = self._cuda_device_depth, 0
            self.generic_visit(node)
            self._cuda_device_depth = depth

        def visit_With(self, node: ast.With) -> None:
            entering = any(_is_cuda_device_context(item, aliases) for item in node.items)
            for item in node.items:
                self.visit(item)
            if entering:
                self._cuda_device_depth += 1
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                if entering:
                    self._cuda_device_depth -= 1

        def visit_Call(self, node: ast.Call) -> None:
            name = _resolved_name(node.func, aliases)
            last = name.rsplit(".", 1)[-1] if name is not None else None
            keywords = {kw.arg: kw.value for kw in node.keywords}
            enclosing = self._fn_stack[-1] if self._fn_stack else None
            unguarded = self._cuda_device_depth == 0

            # Rule 1: Ban bare is_current_stream_capturing() outside with torch.cuda.device(...).
            if last == "is_current_stream_capturing" and unguarded:
                report("bare-capture-query", node.lineno,
                       f"{name}() called outside with torch.cuda.device(...)")

            # Rule 2: Ban unindexed "cuda" in device construction, allocation, .to() and .cuda().
            if name in ("torch.device", "device"):
                kind = node.args[0] if node.args else keywords.get("type")
                if kind is not None and _is_cuda_literal(kind):
                    if len(node.args) < 2 and "index" not in keywords:
                        report("unindexed-cuda-literal", node.lineno,
                               "unindexed torch.device('cuda') literal")
            if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
                if node.args and _is_cuda_literal(node.args[0]):
                    report("unindexed-cuda-literal", node.lineno, "unindexed .to('cuda') literal")
            if isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
                if not node.args and "device" not in keywords:
                    report("unindexed-cuda-literal", node.lineno,
                           ".cuda() without an explicit device")
            if "device" in keywords and _is_cuda_literal(keywords["device"]):
                report("unindexed-cuda-literal", node.lineno,
                       "unindexed device='cuda' keyword literal")

            # Rule 3: Ban raw set_device / set_stream calls (must use context managers).
            if last in ("set_device", "set_stream"):
                report("raw-device-or-stream-setter", node.lineno,
                       f"raw {name}() call banned; use context manager")

            # Rule 4: Ban reliance on the current device or a literal device index.
            no_device = not node.args and "device" not in keywords
            if name == "torch.cuda.current_device":
                if enclosing is None or enclosing.name != "_normalize_device":
                    report("implicit-current-device", node.lineno,
                           "current_device() outside _normalize_device()")
            if name in ("torch.cuda.current_stream", "torch.cuda.Stream") and no_device and unguarded:
                report("implicit-current-device", node.lineno,
                       f"{name}() without a device outside with torch.cuda.device(...)")
            if name == "torch.cuda.device":
                index = node.args[0] if node.args else keywords.get("device")
                if isinstance(index, ast.Constant) and isinstance(index.value, int):
                    report("hard-coded-device", node.lineno,
                           f"torch.cuda.device({index.value}) pins one GPU")

            # Rule 5: Calls to a private device cache must pass a normalized device, or pass the
            # obligation on to their own callers by being such a cache themselves.
            if last in private_device_caches and not (
                enclosing is not None and enclosing.name in private_device_caches
            ):
                if not _passes_normalized(node, private_device_caches[last], enclosing):
                    report("unnormalized-device-cache", node.lineno,
                           f"call to device cache {last!r} passes an un-normalized device")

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


_BARE = "bare-capture-query"
_CUDA = "unindexed-cuda-literal"
_SETTER = "raw-device-or-stream-setter"
_CURRENT = "implicit-current-device"
_CACHE = "unnormalized-device-cache"


@pytest.mark.parametrize(
    "rules, source",
    [
        ([_CUDA] * 2, "def f(x):\n    return x.cuda(), x.cuda(non_blocking=True)\n"),
        ([], "def f(x, d):\n    return x.cuda(d), x.cuda(device=d)\n"),
        ([_CUDA], "import torch\nd = torch.device(type='cuda')\n"),
        ([], "import torch\nd = torch.device(type='cuda', index=1)\n"),
        ([_SETTER], "from torch.cuda import set_device as pick\npick(1)\n"),
        ([_SETTER], "from torch.cuda import set_stream as use\ndef f(s):\n    use(s)\n"),
        ([_BARE], "from torch.cuda import is_current_stream_capturing as busy\nbusy()\n"),
        ([_CURRENT] * 3, "import torch as t\nt.cuda.current_device()\n"
                         "t.cuda.current_stream()\nt.cuda.Stream()\n"),
        ([], "import torch\ndef _normalize_device(d):\n    return torch.cuda.current_device()\n"),
        ([], "import torch\ndef f(d):\n    torch.cuda.current_stream(d)\n"
             "    torch.cuda.Stream(device=d)\n"
             "    with torch.cuda.device(d):\n        torch.cuda.Stream()\n"),
        (["hard-coded-device"], "from torch import cuda as c\nwith c.device(0):\n    pass\n"),
        ([_BARE] * 2, "import torch\ndef f(d):\n    with torch.cuda.device(d):\n"
                      "        def later():\n"
                      "            return torch.cuda.is_current_stream_capturing()\n"
                      "        return later, lambda: torch.cuda.is_current_stream_capturing()\n"),
        ([_CACHE], "from functools import lru_cache as memo\n@memo(maxsize=2)\n"
                   "def f(device):\n    return device\n"),
        ([_CACHE] * 3, "import functools\ndef _probe(device):\n    return device\n"
                       "class A:\n    public = functools.cache(_probe)\n"
                       "def f():\n    return functools.lru_cache(maxsize=1)(_probe)\n"
                       "if True:\n    exported = functools.cache(_probe)\n"),
        ([_CACHE], "import functools\ndef _probe(device):\n    return device\n"
                   "class A:\n    def __init__(self):\n"
                   "        self._cached = functools.cache(_probe)\n"
                   "    def f(self, device):\n        return self._cached(device)\n"),
        # Annotations that are not a plain dotted name.
        *(
            ([_CACHE], "from functools import lru_cache\n@lru_cache\n"
                       f"def table(target: {annotation}):\n    return target\n")
            for annotation in ("torch.device | None", "Optional[torch.device]", "'torch.device'")
        ),
        # A later definition of the same name must not hide an earlier one.
        ([_CACHE], "_cache = {}\ndef probe(device):\n    _cache[device] = 1\n"
                   "class A:\n    def probe(self):\n        return 1\n"),
        ([_CACHE], "import functools\ndef _probe(device):\n    return device\n"
                   "public = functools.cache(_probe)\n"
                   "class A:\n    def _probe(self):\n        return 1\n"),
        ([_CACHE], "_cache = {}\ndef probe(device):\n    _cache[device] = 1\n"),
        # Normalizing into another name leaves the raw device as the key.
        ([_CACHE], "_cache = {}\ndef probe(device):\n    fixed = _normalize_device(device)\n"
                   "    _cache[device] = 1\n    return fixed\n"),
        ([_CACHE], "_cache = {}\ndef probe(device):\n    key = (device, 1)\n"
                   "    device = _normalize_device(device)\n    _cache[key] = device\n"),
        ([], "_cache = {}\ndef probe(device):\n    device = _normalize_device(device)\n"
             "    key = (device, 1)\n    _cache[key] = 1\n"),
        ([_CACHE], "_cache = {}\ndef probe(device, raw_device):\n    device = _normalize_device(device)\n"
                   "    device = raw_device\n    _cache[device] = 1\n"),
        # So does passing the raw device to a private cache, or normalizing it too late.
        ([_CACHE], "_cache = {}\ndef _probe(size, device):\n    return _cache.get(device)\n"
                   "def f(device):\n    fixed = _normalize_device(device)\n    return _probe(fixed, device)\n"),
        ([_CACHE], "_cache = {}\ndef _probe(device):\n    return _cache.get(device)\n"
                   "def f(device):\n    found = _probe(device)\n    device = _normalize_device(device)\n"
                   "    return found, device\n"),
        ([_CACHE], "_cache = {}\ndef _probe(key: tuple[torch.device, int]):\n    return _cache.get(key)\n"
                   "def f(device, other):\n    fixed = _normalize_device(other)\n"
                   "    key = (fixed, device)\n    return _probe(key)\n"),
        ([], "_cache = {}\ndef _probe(key: tuple[torch.device, int]):\n    return _cache.get(key)\n"
             "def f(device):\n    fixed = _normalize_device(device)\n    key = (fixed, 1)\n"
             "    return _probe(key)\n"),
        ([_CACHE], "_cache = {}\ndef probe(device, walk):\n    key = (device, walk)\n"
                   "    return _cache.get(key)\n"),
        ([_CACHE], "_cache = {}\ndef _probe(device):\n    return _cache.get(device)\n"
                   "def f(device):\n    return _probe(device)\n"),
        ([], "_cache = {}\ndef _probe(device):\n    return _cache.get(device)\n"
             "def f(device):\n    device = _normalize_device(device)\n    return _probe(device)\n"),
        # A raw device hides in a key under another name, in a call or in a nested tuple.
        *(
            ([_CACHE], "_cache = {}\ndef _probe(key: tuple[torch.device, int]):\n    return _cache.get(key)\n"
                       "def f(device):\n    fixed = _normalize_device(device)\n    other = device\n"
                       f"    key = (fixed, {hidden})\n    return _probe(key)\n")
            for hidden in ("other", "str(device)", "(device, 1)")
        ),
        # A device may be normalized in every branch, but not in one of two.
        *(
            (rules, "_cache = {}\ndef _probe(device):\n    return _cache.get(device)\n"
                    f"def f(device, flag):\n    if {test}:\n        device = _normalize_device(device)\n{other}"
                    "    return _probe(device)\n")
            for rules, test, other in (
                ([_CACHE], "flag", ""),
                ([], "flag", "    else:\n        device = _normalize_device(flag)\n"),
                ([], "device.index is None", ""),
                ([_CACHE], "device.index is not None", ""),
            )
        ),
        # The ways to pass a device to a private cache.
        *(
            (rules, "_cache = {}\nclass A:\n"
                    f"    def _probe(self, {parameters}):\n        return _cache.get(device)\n"
                    "    def f(self, device):\n        fixed: torch.device = _normalize_device(device)\n"
                    f"        return self._probe({passed}), fixed\n")
            for rules, parameters, passed in (
                ([], "device", "_normalize_device(device)"), ([], "device", "fixed"), ([_CACHE], "device", "device"),
                ([], "device, /", "fixed"), ([_CACHE], "device, /", "device"), ([_CACHE], "device, /", ""),
                ([], "size, device", "1, device=fixed"), ([_CACHE], "size, device", "1, device=device"),
            )
        ),
        ([_CACHE], "_cache = {}\ndef probe(device):\n    _cache[str(device)] = 1\n"),
        # A store into another table reads the key and does not assign it.
        ([_CACHE], "_cache = {}\n_hits = {}\ndef probe(device, n):\n    key = (device, n)\n"
                   "    _hits[key] = 1\n    return _cache.get(key)\n"),
        ([], "_cache = {}\ndef probe(device):\n    device = _normalize_device(device)\n"
             "    _cache[device] = 1\n    return _cache[device]\n"),
        # A block sees the names of the blocks that ran before it.
        *(([_CACHE], f"_cache = {{}}\ndef probe(device, n):\n    {first}\n        key = (device, n)\n{later}\n"
                     "        return _cache.get(key)\n")
          for first, later in (("try:", "    except ValueError:\n        pass\n    else:"),
                               ("try:", "    except ValueError:"), ("try:", "    finally:"),
                               ("for _ in range(n):", "    else:"))),
        ([_CACHE], "_cache = {}\ndef probe(device):\n    key: tuple = (device, 1)\n    _cache[key] = 1\n"),
    ],
)
def test_src_ast_multigpu_lint_widened_controls(rules, source):
    found = scan_source_for_multigpu_hazards(source, "planted.py")
    assert [r for r, _, _ in found] == rules, found


# ---------------------------------------------------------------------------
# CPU checks of the operator census and replay keys (the replay itself needs two GPUs)
# ---------------------------------------------------------------------------


def _load_audit():
    spec = importlib.util.spec_from_file_location("multigpu_audit_under_test", AUDIT_SCRIPT)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    return audit


def test_replay_signature_separates_layouts_aliases_and_scalars():
    audit = _load_audit()

    def key(*args, op="aten.add.Tensor"):
        return audit._signature(op, args, {})

    base = torch.arange(64, dtype=torch.float32)
    grid = base.reshape(8, 8)
    calls = [
        key(grid, grid.clone()),
        key(grid, grid),  # shared storage
        key(grid.t(), grid.clone()),  # strides
        key(base[:4], base[:4].clone()),  # shape
        key(base[1:5], base[:4].clone()),  # storage offset alignment
        key(grid, 1.0),
        key(grid, 2.0),  # scalar value
        key(grid, [1, 2, 3, 4, 5]),
        key(grid, [1, 2, 3, 4, 6]),  # beyond the first four list entries
    ]
    assert len(set(calls)) == len(calls)

    select = "aten.select.int"
    assert key(grid, 0, 3, op=select) == key(grid, 0, 5, op=select)  # one path per view
    assert key(grid, 0, 3, op=select) != key(grid, 1, 3, op=select)


def test_replay_clone_keeps_layout_and_shared_storage():
    audit = _load_audit()
    base = torch.arange(32, dtype=torch.float32)
    view = base[3:19].reshape(4, 4).t()
    (a, b), kwargs = audit._clone_call((view, base), {"out": base[1:3]})
    assert torch.equal(a, view) and torch.equal(b, base) and torch.equal(kwargs["out"], base[1:3])
    assert a.stride() == view.stride() and a.storage_offset() == view.storage_offset()
    shared = {t.untyped_storage().data_ptr() for t in (a, b, kwargs["out"])}
    assert len(shared) == 1 and base.untyped_storage().data_ptr() not in shared
    a.zero_()
    assert b[3].item() == 0 and base[3].item() == 3


def test_replay_keys_separate_a_bare_device_and_undefined_gradients():
    audit = _load_audit()

    def key(device):
        return audit._signature("aten.zeros.default", ([2],), {"device": device})

    # A bare "cuda" means the current device, so an indexed call must not stand in for it.
    assert key(torch.device("cuda")) != key(torch.device("cuda", 1))
    assert key(torch.device("cuda", 0)) != key(torch.device("cuda", 1))

    def on(index):
        # We need no GPU, because the key reads only the device that a tensor names.
        named = type("Named", (torch.Tensor,), {"device": torch.device("cuda", index)})
        return audit._signature("aten.neg.default", (torch.ones(2).as_subclass(named),), {})

    assert on(0) == on(0) != on(1)

    # Double backward passes a tensor without storage for an undefined gradient.
    zero = torch._efficientzerotensor((2, 3), dtype=torch.float64)
    ones = torch.ones(2, 3, dtype=torch.float64)
    assert audit._signature("aten.neg.default", (zero,), {}) != audit._signature("aten.neg.default", (ones,), {})
    wide = torch._efficientzerotensor((3, 2), dtype=torch.float64)
    assert audit._signature("aten.neg.default", (zero,), {}) != audit._signature("aten.neg.default", (wide,), {})
    (copy,), _ = audit._clone_call((zero,), {})
    assert torch.equal(copy, torch.zeros_like(ones)) and not copy._is_zerotensor()
    assert copy.dtype == torch.float64


def test_profiler_ops_accept_helpers_but_only_the_engine_may_write_in_place():
    audit = _load_audit()
    engine = SimpleNamespace(name="autograd::engine::evaluate_function: SomeBackward0", cpu_parent=None)
    node = SimpleNamespace(name="SomeBackward0", cpu_parent=engine)
    caller = SimpleNamespace(name="caller", cpu_parent=None)

    def missed(name, parent):
        event = SimpleNamespace(name=name, cpu_parent=parent)
        return audit._unrecorded_profiler_ops([event], set(audit._BACKWARD_IN_PLACE))

    for name in ("as_strided", "empty", "to", "detach_", "reshape", "_reshape_alias"):
        assert missed(f"aten::{name}", None) == [], name
    assert missed("aten::gather", None) == ["aten::gather"]
    for name, _ in audit._BACKWARD_IN_PLACE.values():
        assert missed(f"aten::{name}", node) == [], name
        for parent in (None, caller):
            assert missed(f"aten::{name}", parent) == [f"aten::{name}"], name
    # The engine accumulates gradients itself, so an add_ inside a backward node is ordinary.
    assert missed("aten::add_", engine) == []
    for parent in (None, caller, node):
        assert missed("aten::add_", parent) == ["aten::add_"]


def test_profiler_ops_are_all_recorded_by_the_dispatch_census():
    """Calibrate the census diff on the eager CPU VJP, then plant unrecorded ops."""
    from torch.profiler import ProfilerActivity, profile
    from torch.utils._python_dispatch import TorchDispatchMode

    audit = _load_audit()
    samples: dict = {}
    recorded: set[str] = set()

    class _Census(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            recorded.add(str(func))
            if str(func) in audit._BACKWARD_IN_PLACE:
                signature = audit._signature(str(func), args, kwargs)
                samples[signature] = (func, *audit._clone_call(args, kwargs))
            return func(*args, **kwargs)

    generator = torch.Generator().manual_seed(7)
    estimate, target = torch.rand(2, 2, 512, generator=generator) - 0.5

    def vjp():
        leaf = estimate.clone().requires_grad_(True)
        zimtohrli(leaf, target, backend="torch").sum().backward()

    with _Census():
        vjp()
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        vjp()
    events = prof.events()
    assert audit._unrecorded_profiler_ops(events, recorded) == []

    # A CUDA kernel can call ops inside an in-place write that the CPU profile lacks.
    writes = {f"aten::{name}" for name, _ in audit._BACKWARD_IN_PLACE.values()} | {"aten::add_"}
    inside = [
        SimpleNamespace(name="aten::kernel_inner", cpu_parent=e) for e in events if e.name in writes
    ]
    assert {e.cpu_parent.name for e in inside} == writes
    assert audit._unrecorded_profiler_ops([*events, *inside], recorded) == []

    # gather, clamp, le and where each call an idle op such as aten::to inside.
    # unfold_backward calls as_strided directly and then runs its own kernel.
    dropped = ["addcmul.default", "gather.default", "clamp.default", "le.Scalar", "where.self"]
    for op in [*dropped, "unfold_backward.default"]:
        name = op.split(".")[0]
        kept = {r for r in recorded if not r.startswith(f"aten.{name}.")}
        assert kept != recorded, op
        missed = audit._unrecorded_profiler_ops(events, kept)
        assert f"aten::{name}" in missed, (op, missed)

    # CUDA gather and scatter kernels call as_strided; recording it must not cover them.
    for name in ("gather", "scatter_add"):
        names = {f"aten::{name}", f"aten::{name}_"}
        viewed = [
            SimpleNamespace(name="aten::as_strided", cpu_parent=e)
            for e in events
            if e.name in names
        ]
        assert viewed, name
        kept = {r for r in recorded if r.split(".")[1] not in (name, f"{name}_")}
        kept.add("aten.as_strided.default")
        missed = audit._unrecorded_profiler_ops([*events, *viewed], kept)
        assert {e.cpu_parent.name for e in viewed} <= set(missed), (name, missed)

    # Without its recorded twin, an in-place backward write is reported too.
    for twin, (name, _) in audit._BACKWARD_IN_PLACE.items():
        missed = audit._unrecorded_profiler_ops(events, recorded - {twin})
        assert f"aten::{name}" in missed, (twin, missed)

    # The census replays those in-place forms on the operands of the twins.
    replayed = set()
    for op_name, func, args, kwargs in audit._backward_in_place_replays(samples):
        twin = next(t for t, (n, _) in audit._BACKWARD_IN_PLACE.items() if f".{n}." in op_name)
        out_args, out_kwargs = audit._clone_call(args, kwargs)
        out = getattr(getattr(torch.ops.aten, twin.split(".")[1]), twin.split(".")[2])(
            *out_args, **out_kwargs
        )
        assert torch.equal(func(*audit._clone_call(args, kwargs)[0], **kwargs), out), op_name
        replayed.add(op_name)
    assert replayed == {"aten.scatter_.src", "aten.scatter_add_.default"}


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
