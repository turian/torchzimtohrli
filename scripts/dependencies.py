# /// script
# requires-python = ">=3.11"
# dependencies = ["PyYAML==6.0.4"]
# ///
"""Check update policy offline, or query OSV for the public versions in this tree."""
import argparse
import ast
import itertools
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tomllib
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_BUILD = ".github/workflows/ci.yml"
PACKAGE_JOB = "installed"
# CI builds with the backend that uv sync installs from uv.lock, which checks its hash.
PACKAGE_COMMANDS = [
    'UV_PROJECT_ENVIRONMENT="$build_env" uv sync --locked --offline --only-group build',
    'uv build --offline --no-build-isolation --python "$build_env/bin/python" --sdist',
    'uv build --offline --no-build-isolation --python "$build_env/bin/python" --wheel dist/*.tar.gz --out-dir dist',
]
_COMMENT_RE = re.compile(r"(?m)(?:^|(?<=\s))#.*$")
# A word can hold quoted spaces. A global option can take the next word as its value.
_WORD = r"""(?:"[^"]*"|'[^']*'|[^\s"';&|])+"""
_UV_BUILD_RE = re.compile(rf"\buv(?:\s+-{_WORD}(?:\s+(?!-){_WORD})?)*\s+build\b")
HEX64 = re.compile(r"[0-9a-f]{64}", re.ASCII)
_MATRIX_EXPR_RE = re.compile(r"\$\{\{\s*matrix\.([A-Za-z_][A-Za-z0-9_-]*)\s*\}\}", re.ASCII)
_PINNED_SPEC_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9][A-Za-z0-9._+-]*)$")
_PEP723_START_RE = re.compile(r"(?m)^" + r"# /// script$")
_PEP723_BLOCK_RE = re.compile(r"(?ms)^" + r"# /// script\n(.*?)^# ///$")
_LAUNCHER_PACKAGE_NAMES = frozenset({"PACKAGES", "PIP_PACKAGES"})
_PACKAGE_VAR_RE = re.compile(r"^[A-Z0-9_]*PACKAGES$")
# Installers also ship as pip3, pip3.12, pip-3.12, pip3.13t and pip.exe.
_PIP = r"pip(?:-?\d+(?:\.\d+)*t?)?(?:\.exe)?"
# We cannot read an interpolation or a shell variable. It may end the installer's name.
_UNREAD = r"(?:\{dynamic\}|\$)"
# Options, or a part that we cannot read, may stand between pip and install. The group is lazy,
# so that a later word "install" cannot hide what follows the first one.
_INLINE_PIP_INSTALL_RE = re.compile(
    rf"\b{_PIP}(?:[\d.-]*{_UNREAD}[^\s;&|]*)?(?:\s+(?:-|[^\s;&|]*{_UNREAD})[^;&|\n]*?)??\s+install\b")
_INLINE_PIP_STOP_RE = re.compile(r"(?:&&|\|\||[;\n])")
_PIP_VALUE_FLAGS = frozenset({
    "-i", "--index-url", "--extra-index-url", "--python",
    "-t", "--target", "--prefix", "-f", "--find-links", "--trusted-host",
})


# The only files a launcher may hand to pip: a lock that inventory() audits by its
# name, and the scorer's wheel that the launcher builds from the checkout.
_AUDITED_PIP_REQUIREMENTS = "/tmp/pyohrli/requirements.lock"
_LOCAL_PIP_TARGETS = (".", "/tmp/wheel/torchzimtohrli-*.whl")


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def _resolve_matrix_rows(job, filename):
    strategy = job.get("strategy") if isinstance(job, dict) else None
    require(
        isinstance(strategy, dict),
        f"Expected a strategy matrix for setup-uv checksum in {filename}",
    )
    matrix = strategy.get("matrix")
    require(
        isinstance(matrix, dict) and matrix,
        f"Expected a static matrix mapping for setup-uv checksum in {filename}",
    )
    include = matrix["include"] if "include" in matrix else []
    exclude = matrix["exclude"] if "exclude" in matrix else []
    require(
        isinstance(include, list) and all(isinstance(row, dict) for row in include),
        f"Expected a list of mappings in matrix.include in {filename}",
    )
    require(
        isinstance(exclude, list) and all(isinstance(row, dict) and row for row in exclude),
        f"Expected a list of non-empty mappings in matrix.exclude in {filename}",
    )

    axis_keys = {k: v for k, v in matrix.items() if k not in ("include", "exclude")}
    for axis, values in axis_keys.items():
        require(
            isinstance(values, list) and len(values) > 0,
            f"Expected a non-empty list for matrix.{axis} in {filename}",
        )

    rows = []
    if axis_keys:
        keys = list(axis_keys)
        for values in itertools.product(*(axis_keys[k] for k in keys)):
            combo = dict(zip(keys, values, strict=True))
            if any(all(combo.get(k) == v for k, v in exc.items()) for exc in exclude):
                continue
            rows.append(combo)

    extra_rows = []
    for inc in include:
        matched = False
        if axis_keys:
            for row in rows:
                if all(row[k] == inc[k] for k in axis_keys if k in inc):
                    row.update(inc)
                    matched = True
        if not matched:
            extra_rows.append(dict(inc))

    resolved = [*rows, *extra_rows]
    require(len(resolved) > 0, f"Empty strategy matrix for setup-uv checksum in {filename}")
    return resolved, include


def require_setup_uv_checksum(step, job, filename):
    with_map = step.get("with")
    require(isinstance(with_map, dict), f"Missing with mapping for setup-uv in {filename}")
    raw = with_map.get("checksum")
    require(isinstance(raw, str) and bool(raw), f"Missing setup-uv checksum in {filename}")
    if HEX64.fullmatch(raw):
        return (raw,)
    match = _MATRIX_EXPR_RE.fullmatch(raw)
    require(
        match,
        f"Expected 64-lowercase-hex setup-uv checksum in {filename}: {raw!r}",
    )
    key = match.group(1)
    rows, include = _resolve_matrix_rows(job, filename)
    for inc in include:
        if key in inc:
            inc_val = inc[key]
            require(
                isinstance(inc_val, str) and bool(HEX64.fullmatch(inc_val)),
                f"Expected 64-lowercase-hex matrix.{key} value in matrix.include in {filename}: {inc_val!r}",
            )
    resolved = []
    for row in rows:
        value = row.get(key)
        require(
            isinstance(value, str) and bool(HEX64.fullmatch(value)),
            f"Expected 64-lowercase-hex matrix.{key} value for every matrix row in {filename}: {value!r}",
        )
        resolved.append(value)
    return tuple(resolved)


def check_workflow(workflow, filename):
    require(isinstance(workflow, dict), f"Expected a YAML mapping in {filename}")
    packages, actions = set(), set()
    containers = [
        *(job for job in (workflow.get("jobs") or {}).values() if isinstance(job, dict)),
        *([workflow["runs"]] if isinstance(workflow.get("runs"), dict) else []),
    ]
    for container in containers:
        for step in [container, *(container.get("steps") or [])]:
            if not isinstance(step, dict):
                continue
            ref = step.get("uses", "")
            if not ref or ref.startswith("./"):
                continue
            match = re.fullmatch(r"([\w.-]+/[\w.-]+)@([0-9a-f]{40})", ref)
            require(match, f"Expected a pinned action in {filename}")
            repo, sha = match.groups()
            repo_lower = repo.lower()
            actions.add((repo_lower, sha))
            if repo_lower == "astral-sh/setup-uv":
                require_setup_uv_checksum(step, container, filename)
                version = step["with"].get("version")
                require(
                    isinstance(version, str) and bool(version),
                    f"Missing setup-uv version in {filename}",
                )
                packages.add(("PyPI", "uv", version))
    return packages, actions


def parse_pinned_spec(spec, filename):
    require(
        isinstance(spec, str),
        f"Expected pinned string package spec in {filename}, got {spec!r}",
    )
    match = _PINNED_SPEC_RE.fullmatch(spec.strip())
    require(
        match is not None,
        f"Expected exact pinned package 'name==version' in {filename}, got {spec!r}",
    )
    name, version = match.groups()
    base_version = version.split("+", 1)[0]
    require(bool(base_version), f"Empty base version in {filename}: {spec!r}")
    return ("PyPI", re.sub(r"[-_.]+", "-", name).lower(), base_version)


def _docstring_nodes(tree):
    nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                nodes.add(node.body[0].value)
    return nodes


def _check_inline_pip_string(value, filename, *, joined=False):
    for match in _INLINE_PIP_INSTALL_RE.finditer(value):
        tail = value[match.end():]
        stop = _INLINE_PIP_STOP_RE.search(tail)
        segment = tail[:stop.start()] if stop else tail
        try:
            tokens = shlex.split(segment)
        except ValueError:
            tokens = segment.split()
        idx = 0
        while idx < len(tokens):
            token = tokens[idx]
            if token in ("-e", "--editable"):
                idx += 1
                require(
                    idx < len(tokens) and tokens[idx] == ".",
                    f"Un-audited editable pip-install argument in {filename}: {segment!r}",
                )
            elif token in _PIP_VALUE_FLAGS:
                idx += 1
            elif token in ("-r", "--requirement"):
                idx += 1
                require(
                    idx < len(tokens) and tokens[idx] == _AUDITED_PIP_REQUIREMENTS,
                    f"Un-audited requirements file in {filename}: {segment!r}",
                )
            elif re.match(r"-[A-Za-z]*[er]|--(ed|requirem)", token):
                # -r/path, -qe./dir, --requirement=path and abbreviations hide the path.
                require(False, f"Un-audited pip-install argument. Attached or abbreviated option in {filename}: {segment!r}")
            elif token.startswith("-") or token in _LOCAL_PIP_TARGETS or (joined and token == "{declared}"):
                pass
            else:
                require(
                    False,
                    f"Un-audited inline pip-install package {token!r} in {filename}; "
                    "declare it in PACKAGES or PIP_PACKAGES",
                )
            idx += 1


def _package_join(node, declared):
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "join" and not node.keywords and len(node.args) == 1
            and isinstance(node.args[0], ast.Name) and node.args[0].id in declared):
        return False
    receiver = node.func.value
    return ((isinstance(receiver, ast.Constant) and receiver.value == " ")
            or (isinstance(receiver, ast.Name) and receiver.id == "shlex"))


def _rebinds_shlex(node):
    """Whether a node gives another meaning to shlex, whose join we trust, or to one of its functions."""
    if isinstance(node, ast.Import):
        return any(alias.asname == "shlex" != alias.name for alias in node.names)
    if isinstance(node, ast.ImportFrom):
        return any((alias.asname or alias.name) == "shlex" for alias in node.names)
    if isinstance(node, ast.Attribute):
        return not isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Name) and node.value.id == "shlex"
    if isinstance(node, ast.Name):
        return not isinstance(node.ctx, ast.Load) and node.id == "shlex"
    if isinstance(node, ast.arg):
        return node.arg == "shlex"
    # Functions, classes, caught errors and patterns have a name.
    return not isinstance(node, ast.alias) and getattr(node, "name", None) == "shlex"


def _added_terms(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [*_added_terms(node.left), *_added_terms(node.right)]
    return [node]


def _command_text(parts, declared):
    """Spell a shell command with a placeholder for every part we cannot read."""
    text = []
    for part in parts:
        formatted = isinstance(part, ast.FormattedValue)
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            text.append(part.value)
        elif ((not formatted or (part.conversion == -1 and part.format_spec is None))
              and _package_join(part.value if formatted else part, declared)):
            text.append("{declared}")
        else:
            text.append("{dynamic}")
    return "".join(text)


def _check_pip_argv(items, filename):
    words = [item.value if isinstance(item, ast.Constant) and isinstance(item.value, str)
             else None for item in items]
    for i, word in enumerate(words):
        if word and re.fullmatch(_PIP, re.split(r"[/\\]", word)[-1]):
            require("install" not in words[i+1:], f"Un-audited pip-install argv in {filename}")


def _check_launcher_command(node, filename, declared):
    # Keep interpolations in position. Looking at the literal fragments alone
    # would see an empty install in f"pip install {package}".
    if isinstance(node, ast.JoinedStr):
        _check_inline_pip_string(_command_text(node.values, declared), filename, joined=True)
    elif isinstance(node, (ast.List, ast.Tuple)):
        # Direct argv installs bypass checks on complete shell strings. Use
        # an audited pip_install(*PACKAGES) call or static shell form instead.
        _check_pip_argv(node.elts, filename)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        if (isinstance(node.left, ast.Constant) and isinstance(node.left.value, str)
                and _INLINE_PIP_INSTALL_RE.search(node.left.value)):
            require(_package_join(node.right, declared), f"Un-audited pip-install expression in {filename}")
        # A command or argv can also be assembled from several added pieces.
        terms = _added_terms(node)
        if any(isinstance(term, (ast.List, ast.Tuple)) for term in terms):
            _check_pip_argv([item for term in terms for item in
                             (term.elts if isinstance(term, (ast.List, ast.Tuple)) else [term])], filename)
        else:
            parts = [part for term in terms for part in
                     (term.values if isinstance(term, ast.JoinedStr) else [term])]
            _check_inline_pip_string(_command_text(parts, declared), filename, joined=True)


def extract_script_packages(text, filename, *, check_inline_pip=False):
    """Extract pinned PyPI packages from PEP 723 headers and remote launcher lists."""
    packages = set()
    inline_names = set()
    if _PEP723_START_RE.search(text):
        match = _PEP723_BLOCK_RE.search(text)
        require(match is not None, f"Unterminated PEP 723 script header in {filename}")
        header_lines = [
            line[2:] if line.startswith("# ") else line.removeprefix("#")
            for line in match.group(1).splitlines()
        ]
        inline = tomllib.loads("\n".join(header_lines))
        deps = inline.get("dependencies", [])
        require(isinstance(deps, list), f"Expected dependencies list in PEP 723 header of {filename}")
        for spec in deps:
            parsed = parse_pinned_spec(spec, filename)
            packages.add(parsed)
            inline_names.add(parsed[1])

    tree = ast.parse(text, filename=filename)
    declared_vars = set()
    declarations = set()
    for stmt in tree.body:
        targets = []
        value = None
        if isinstance(stmt, ast.Assign):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            targets = [stmt.target.id]
            value = stmt.value
        for var_name in targets:
            if var_name in _LAUNCHER_PACKAGE_NAMES:
                require(var_name not in declared_vars, f"Duplicate {var_name} definition in {filename}")
                require(
                    isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) > 0,
                    f"Expected non-empty static tuple or list literal for {var_name} in {filename}",
                )
                for elt in value.elts:
                    require(
                        isinstance(elt, ast.Constant) and isinstance(elt.value, str),
                        f"Expected literal string package spec in {var_name} of {filename}",
                    )
                    packages.add(parse_pinned_spec(elt.value, filename))
                declared_vars.add(var_name)
                declarations.update(t for t in (stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target])
                                    if isinstance(t, ast.Name) and t.id == var_name)
            elif _PACKAGE_VAR_RE.fullmatch(var_name):
                require(
                    False,
                    f"Un-audited launcher package list {var_name} in {filename}; "
                    "use PACKAGES or PIP_PACKAGES",
                )

    imports_modal = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _LAUNCHER_PACKAGE_NAMES:
            require(node in declarations or isinstance(node.ctx, ast.Load), f"Rebound {node.id} in {filename}")
        require(not _rebinds_shlex(node), f"Rebound shlex in {filename}")
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.value, ast.Name):
            require(node.value.id not in declared_vars, f"Indirect access to {node.value.id} in {filename}")
        if isinstance(node, ast.arg):
            require(node.arg not in declared_vars, f"Shadowed {node.arg} in {filename}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            require(node.func.attr not in ("pip_install_from_requirements", "uv_pip_install_from_requirements"),
                    f"Un-audited {node.func.attr}() call in {filename}")
        if isinstance(node, ast.Import):
            if any(alias.name == "modal" or alias.name.startswith("modal.") for alias in node.names):
                imports_modal = True
        elif isinstance(node, ast.ImportFrom):
            if node.module == "modal" or (node.module or "").startswith("modal."):
                imports_modal = True
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("pip_install", "uv_pip_install")
        ):
            require(
                not node.keywords
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Starred)
                and isinstance(node.args[0].value, ast.Name)
                and node.args[0].value.id in declared_vars,
                f"Un-audited {node.func.attr}() call in {filename}; "
                "pass *PACKAGES or *PIP_PACKAGES from a static module-level list",
            )

    if imports_modal:
        require(
            "modal" in inline_names,
            f"Modal launcher {filename} must pin modal in its PEP 723 script header",
        )
        require(
            bool(declared_vars),
            f"Modal launcher {filename} must declare a static PACKAGES or PIP_PACKAGES list",
        )

    if check_inline_pip or imports_modal:
        docstrings = _docstring_nodes(tree)
        for node in ast.walk(tree):
            _check_launcher_command(node, filename, declared_vars)
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node not in docstrings
            ):
                _check_inline_pip_string(node.value, filename)

    return packages


def check_build_backend(root, files):
    """Require one exact uv-build pin and its hashes wherever we install the backend."""
    project = tomllib.loads((root / "pyproject.toml").read_text())
    system = project.get("build-system", {})
    # Another key, backend-path, could replace the hashed backend with a module from this repository.
    require(set(system) == {"requires", "build-backend"},
            "Expected only requires and build-backend in build-system")
    pins = [parse_pinned_spec(spec, "pyproject.toml") for spec in system["requires"]]
    require(len(pins) == 1 and pins[0][1] == "uv-build" and system["build-backend"] == "uv_build",
            "Expected exactly one uv_build pin in build-system.requires")
    pin = pins[0]
    group = project.get("dependency-groups", {}).get("build", [])
    require([parse_pinned_spec(spec, "pyproject.toml") for spec in group] == [pin],
            "Expected the build group to repeat the uv_build pin from build-system.requires")
    rows = [item for item in tomllib.loads((root / "uv.lock").read_text())["package"] if item["name"] == "uv-build"]
    require(len(rows) == 1 and rows[0]["version"] == pin[2]
            and rows[0].get("source") == {"registry": "https://pypi.org/simple"},
            "Expected exactly one uv-build version from PyPI matching pyproject.toml in uv.lock")
    archives = [*rows[0].get("wheels", []), *([rows[0]["sdist"]] if "sdist" in rows[0] else [])]
    require(archives and all(re.fullmatch(r"sha256:[0-9a-f]{64}", item.get("hash", "")) for item in archives),
            "Expected SHA-256 hashes for uv-build in uv.lock")
    for filename in files:
        if filename.startswith((".github/workflows/", ".github/actions/")):
            text = _COMMENT_RE.sub("", (root / filename).read_text())
            for spec in re.findall(r"(?i)\buv[-_.]build\b[^\s'\"]*", text):
                require(parse_pinned_spec(spec, filename) == pin, f"Align uv-build in {filename}")
        elif filename.endswith(".py") and not filename.startswith(("tests/", "scripts/")):
            text = (root / filename).read_text(encoding="utf-8")
            # The remote launchers install this project without build isolation, so they need the backend.
            specs = [item.value for stmt in ast.parse(text, filename=filename).body
                     if isinstance(stmt, (ast.Assign, ast.AnnAssign))
                     for target in (stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target])
                     if isinstance(target, ast.Name) and target.id in _LAUNCHER_PACKAGE_NAMES
                     for item in stmt.value.elts]
            if specs and "--no-build-isolation" in text:
                found = [spec for spec in (parse_pinned_spec(item, filename) for item in specs) if spec[1] == "uv-build"]
                require(found == [pin], f"Expected exactly one uv-build pin matching pyproject.toml in {filename}")


def _commands(steps):
    """List the shell commands in these steps, without comments and with continued lines joined."""
    text = "\n".join(step.get("run") or "" for step in steps)
    lines = _COMMENT_RE.sub("", text).replace("\\\n", " ").splitlines()
    return [" ".join(line.split()) for line in lines if line.strip()]


def _cache_is_off(value):
    # GitHub passes an unquoted false to an action as the string "false".
    return str(value).lower() == "false"


def check_package_build(workflow):
    """Require the exact hash-checked commands in steps that always run, and no other uv build."""
    jobs, job = workflow["jobs"], workflow["jobs"].get(PACKAGE_JOB, {})
    steps = [step for step in job.get("steps", []) if "if" not in step and "if" not in job]
    commands, size = _commands(steps), len(PACKAGE_COMMANDS)
    require(PACKAGE_COMMANDS in [commands[i:i + size] for i in range(len(commands))],
            f"Expected a hash-checked build backend in the {PACKAGE_JOB} job of {PACKAGE_BUILD}")
    every = _commands([step for job in jobs.values() for step in job.get("steps", [])])
    require(sum(len(_UV_BUILD_RE.findall(line)) for line in every) == 2,
            f"Expected only the two hash-checked uv build commands in {PACKAGE_BUILD}")
    # uv does not recheck a backend that is already unpacked in a restored cache.
    setups = [(name, step) for name, each in jobs.items() for step in each.get("steps", [])
              if step.get("uses", "").lower().startswith("astral-sh/setup-uv@")]
    require(PACKAGE_JOB in dict(setups)
            and all(_cache_is_off((step.get("with") or {}).get("enable-cache")) for _, step in setups),
            f"Expected setup-uv in the {PACKAGE_JOB} job of {PACKAGE_BUILD}, and enable-cache: false in every job")


def inventory(root):
    import yaml

    config = yaml.safe_load((root / ".github/dependabot.yml").read_bytes())
    expected = {("github-actions", "/")}
    packages, actions = set(), set()
    if (root / "rust-toolchain.toml").exists():
        expected.add(("rust-toolchain", "/"))
    if (root / "pyproject.toml").exists():
        expected.add(("uv", "/"))
        project = tomllib.loads((root / "pyproject.toml").read_text())
        require(project["tool"]["uv"]["exclude-newer"] == "14 days", "Check the uv cutoff")
        require((root / "uv.lock").is_file(), "Missing uv.lock")
        for tool in project.get("build-system", {}).get("requires", []):
            packages.add(parse_pinned_spec(tool, "pyproject.toml"))

    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    files = [name for name in files if name]
    for filename in files:
        path = root / filename
        if path.name == "Cargo.toml":
            manifest = tomllib.loads(path.read_text())
            if manifest.get("dependencies"):
                require(path.with_name("Cargo.lock").is_file(), f"Missing Cargo.lock for {filename}")
        elif path.name in ("uv.lock", "Cargo.lock"):
            for item in tomllib.loads(path.read_text())["package"]:
                source = item.get("source", {})
                if path.name == "Cargo.lock" and isinstance(source, str) and source.startswith("registry+"):
                    directory = "/" if path.parent == root else "/" + path.parent.relative_to(root).as_posix()
                    expected.add(("cargo", directory))
                    packages.add(("crates.io", item["name"], item["version"]))
                elif isinstance(source, dict) and "registry" in source:
                    packages.add(("PyPI", item["name"], item["version"].split("+")[0]))
        elif path.name in ("requirements.lock", "seabass.lock"):
            rows = re.findall(r"(?m)^([\w.-]+)==([\w.+-]+)", path.read_text())
            require(rows, f"No pinned versions in {filename}")
            packages.update(("PyPI", name, v.split("+")[0]) for name, v in rows)
        elif filename.startswith((".github/workflows/", ".github/actions/")) and path.suffix in (".yaml", ".yml"):
            text = path.read_text()
            workflow = yaml.safe_load(text)
            wf_packages, wf_actions = check_workflow(workflow, filename)
            packages.update(wf_packages)
            actions.update(wf_actions)
            packages.update(("PyPI", name.lower(), v) for name, v in re.findall(r"--with ([\w-]+)==([\w.]+)", text))
        elif path.suffix == ".py" and not filename.startswith("tests/"):
            packages.update(
                extract_script_packages(
                    path.read_text(encoding="utf-8"),
                    filename,
                    check_inline_pip=filename.startswith(("scripts/", "tools/")),
                )
            )

    # Both the command in use and every setup action must agree with the Makefile.
    current = subprocess.check_output(["uv", "--version"], text=True).split()[1]
    require({v for e, n, v in packages if (e, n) == ("PyPI", "uv")} == {current},
            "Align the installed uv and setup-uv versions")
    # Dependabot updates pyproject.toml and uv.lock but not the GPU launchers.
    require(len({v for e, n, v in packages if (e, n) == ("PyPI", "uv-build")}) <= 1,
            "Align uv-build across pyproject.toml, uv.lock and the launchers")
    if (root / "pyproject.toml").exists():
        check_build_backend(root, files)
        check_package_build(yaml.safe_load((root / PACKAGE_BUILD).read_text()))
    updates = config["updates"]
    actual = {(entry["package-ecosystem"], entry["directory"]) for entry in updates}
    require(actual == expected and len(actual) == len(updates), f"Expected update coverage {sorted(expected)}")
    for entry in updates:
        require(entry.get("cooldown") == {"default-days": 14}, "Expected a 14-day cooldown")
        require(entry["schedule"]["interval"] == "weekly", "Expected weekly proposals")
        for group in entry.get("groups", {}).values():
            require(group.get("applies-to") == "version-updates", "Keep security proposals separate")
    require(packages and actions, "Empty dependency inventory")
    require(len(actions) == len({repo.lower() for repo, _ in actions}), "Align action pins across workflows")
    return packages, actions


def github_tags(name):
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "torchzimtohrli-dependencies",
    }
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    tags = []
    seen = set()
    url = f"https://api.github.com/repos/{name}/tags?per_page=100"
    while url:
        require(url.startswith("https://api.github.com/"), f"Unexpected pagination URL: {url}")
        require(url not in seen, f"Pagination loop for {name}")
        seen.add(url)
        request = Request(url, headers=headers)
        if token:
            # urllib copies ordinary headers to wherever a redirect points.
            request.add_unredirected_header("Authorization", f"Bearer {token}")
        with urlopen(request, timeout=30) as response:
            page = json.load(response)
            require(isinstance(page, list), f"Unexpected GitHub tags response for {name}")
            tags.extend(page)
            links = ", ".join(response.headers.get_all("Link", []))
            match = re.search(r'<([^>]+)>;\s*rel="next"', links)
            url = match.group(1) if match else None
    return tags


def audit_queries(packages, actions):
    for name, sha in sorted(actions):
        # The shared checker follows a source commit independently of verifier releases.
        if name == "turian/verify2fmodel":
            packages.add(("Git commit", name, sha))
            continue
        tags = github_tags(name)
        versions = {t["name"][1:] for t in tags if t["commit"]["sha"] == sha
                    and re.fullmatch(r"v\d+\.\d+\.\d+", t["name"])}
        require(len(versions) == 1, f"Check the release tag for {name}@{sha}")
        packages.add(("GitHub Actions", name, versions.pop()))
    rows = sorted(packages)
    queries = [{"commit": v} if e == "Git commit" else {"package": {"ecosystem": e, "name": n}, "version": v}
               for e, n, v in rows]
    return rows, queries


def audit(packages, actions):
    rows, queries = audit_queries(packages, actions)
    req = Request("https://api.osv.dev/v1/querybatch", json.dumps({"queries": queries}).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=30) as response:
        results = json.load(response)["results"]
    require(isinstance(results, list) and len(results) == len(rows), "Incomplete OSV response")
    for result in results:
        require(isinstance(result, dict) and not result.keys() - {"vulns"}
                and isinstance(result.get("vulns", []), list), "Unexpected or paginated OSV response")
    findings = [{"package": row, "ids": [v["id"] for v in result["vulns"]]}
                for row, result in zip(rows, results, strict=True) if result.get("vulns")]
    print(json.dumps({"versions": len(rows), "matches": findings}, indent=2))
    return bool(findings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="query GitHub tags and OSV")
    args = parser.parse_args()
    packages, actions = inventory(ROOT)
    if args.audit:
        raise SystemExit(int(audit(packages, actions)))
    print(f"Update policy passed for {len(packages)} package versions and {len(actions)} action pins")
