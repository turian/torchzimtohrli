# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Run the persistent pinned Google C++ + Hypothesis discovery fuzzer on Modal.

Stages torchzimtohrli and tools/pyohrli_fuzz into a digest-pinned Modal
gcc:14.2.0-bookworm container (16 vCPU, NVIDIA L4 GPU, 32 GiB RAM), compiles the
persistent C++ SSE2 reference worker (calling Google's C++ library as Pyohrli
does) from SHA-256-verified google/zimtohrli@bca3c9cd and google/highway@7fff3c66,
and runs the differential fuzzing discovery suite.

Dry-runs staging without allocating Modal resources unless --run is passed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent


def _load_protocol():
    module_name = "_pyohrli_fuzz_protocol"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, HERE / "protocol.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_protocol = _load_protocol()
BASE_IMAGE = _protocol.BASE_IMAGE
DEFAULT_ABS_TOL = _protocol.DEFAULT_ABS_TOL
GOOGLE_ZIMTOHRLI_COMMIT = _protocol.GOOGLE_ZIMTOHRLI_COMMIT
GOOGLE_ZIMTOHRLI_SHA256 = _protocol.GOOGLE_ZIMTOHRLI_SHA256
GOOGLE_ZIMTOHRLI_URL = _protocol.GOOGLE_ZIMTOHRLI_URL
HIGHWAY_COMMIT = _protocol.HIGHWAY_COMMIT
HIGHWAY_SHA256 = _protocol.HIGHWAY_SHA256
HIGHWAY_URL = _protocol.HIGHWAY_URL
PYOHRLI_CXXFLAGS = _protocol.PYOHRLI_CXXFLAGS
PYTHON_STANDALONE_SHA256 = _protocol.PYTHON_STANDALONE_SHA256
PYTHON_STANDALONE_URL = _protocol.PYTHON_STANDALONE_URL

ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = "tools/pyohrli_fuzz"
WORKER_BIN = "/opt/pyohrli_fuzz/pyohrli_worker"
DEFAULT_PATH_CHECK_STRIDE = 10
LOCAL_REPO_OVERLAY_PATHS = (
    "tools/pyohrli_fuzz",
    "tests/test_pyohrli_fuzz_protocol.py",
    "tests/test_pyohrli_fuzz.py",
    "scripts/dependencies.py",
)
PRIVATE_SANDBOX_REPORT_PATH = "/tmp/pyohrli_fuzz_private_report.json"
SHRINK_DIR = "/tmp/shrink"


@dataclass(frozen=True)
class StagingProvenance:
    scorer_commit: str
    local_repo: bool
    local_harness: bool
    verify_repo: bool
    includes_git_metadata: bool
    overlaid_files: tuple[str, ...]
    repo_sha256: str
    harness_sha256: str
    staged_source_sha256: str

PIP_INDEX_URL = "https://download.pytorch.org/whl/cu130"
# A pin must be at least 14 days old when we add it.
PIP_PACKAGES = (
    "torch==2.14.1+cu130",
    "torchmetrics==1.9.0",
    "cuda-bindings==13.3.1",
    "numpy==2.5.5",
    "hypothesis==6.170.27",
    "pytest==9.2.0",
    "packaging==26.4",
    "uv-build==0.13.15",
    "PyYAML==6.0.4",
    "uv==0.13.10",
)

DEFAULT_CPU = 16
DEFAULT_GPU = "L4"
DEFAULT_MEMORY_MIB = 32768
DEFAULT_TIMEOUT_SECONDS = 1800
# The most one run may request from the metered sandbox.
GPUS = (DEFAULT_GPU, "none")
MAX_CPU = DEFAULT_CPU
MAX_MEMORY_MIB = DEFAULT_MEMORY_MIB
MAX_TIMEOUT_SECONDS = 3600

GOOGLE_CPP_SOURCES = (
    "cpp/zimt/zimtohrli.cc",
    "third_party/highway/hwy/abort.cc",
    "third_party/highway/hwy/aligned_allocator.cc",
    "third_party/highway/hwy/nanobenchmark.cc",
    "third_party/highway/hwy/per_target.cc",
    "third_party/highway/hwy/perf_counters.cc",
    "third_party/highway/hwy/print.cc",
    "third_party/highway/hwy/profiler.cc",
    "third_party/highway/hwy/stats.cc",
    "third_party/highway/hwy/targets.cc",
    "third_party/highway/hwy/timer.cc",
)


def build_python_install_command() -> str:
    return (
        "set -eu; "
        f"curl -fsSL --proto =https -o /tmp/python.tgz {shlex.quote(PYTHON_STANDALONE_URL)}; "
        f"echo '{PYTHON_STANDALONE_SHA256}  /tmp/python.tgz' | sha256sum -c -; "
        "mkdir -p /opt/python; "
        "tar -xzf /tmp/python.tgz -C /opt/python --strip-components=1; "
        "rm -f /tmp/python.tgz; "
        "ln -sf /opt/python/bin/python3.13 /usr/local/bin/python3; "
        "ln -sf /opt/python/bin/python3.13 /usr/local/bin/python"
    )


def build_pip_install_command() -> str:
    """Install only the wheels whose hashes requirements.lock names."""
    return (
        "set -eu; "
        "/opt/python/bin/python3.13 -m pip install --no-cache-dir "
        "--require-hashes --no-deps --only-binary=:all: "
        f"--extra-index-url {shlex.quote(PIP_INDEX_URL)} "
        "-r /tmp/pyohrli/requirements.lock"
    )


def build_wheel_install_command() -> str:
    """Build the scorer's wheel and install it, so that we observe an installed wheel."""
    return (
        "uv build -q --offline --no-build-isolation --python /opt/python/bin/python3.13 "
        "--wheel --out-dir /tmp/wheel; "
        "/opt/python/bin/python3.13 -m pip install -q --no-deps --no-index "
        "/tmp/wheel/torchzimtohrli-*.whl"
    )


def build_cpp_stage_command() -> str:
    """Download, SHA-256-verify, and pre-compile Google Zimtohrli + Highway object files."""
    objs_cmd = (
        "set -eu; "
        "mkdir -p /opt/pyohrli_src/third_party/highway /opt/pyohrli_fuzz; "
        f"curl -fsSL --proto =https -o /tmp/zimt.tgz {shlex.quote(GOOGLE_ZIMTOHRLI_URL)}; "
        f"echo '{GOOGLE_ZIMTOHRLI_SHA256}  /tmp/zimt.tgz' | sha256sum -c -; "
        f"curl -fsSL --proto =https -o /tmp/hwy.tgz {shlex.quote(HIGHWAY_URL)}; "
        f"echo '{HIGHWAY_SHA256}  /tmp/hwy.tgz' | sha256sum -c -; "
        "tar -xzf /tmp/zimt.tgz -C /opt/pyohrli_src --strip-components=1; "
        "tar -xzf /tmp/hwy.tgz -C /opt/pyohrli_src/third_party/highway --strip-components=1; "
        "rm -f /tmp/zimt.tgz /tmp/hwy.tgz; "
        "cd /opt/pyohrli_src; "
        "printf '#include \"hwy/detect_targets.h\"\\n"
        "static_assert(HWY_TARGETS == HWY_SSE2);\\n"
        "static_assert(HWY_STATIC_TARGET == HWY_SSE2);\\n' "
        f"| g++ -std=c++17 {PYOHRLI_CXXFLAGS} -Icpp -Ithird_party/highway -x c++ -fsyntax-only -; "
        "mkdir -p /opt/pyohrli_fuzz/obj; "
        + "; ".join(
            f"g++ -std=c++17 {PYOHRLI_CXXFLAGS} -Icpp -Ithird_party/highway "
            f"-c {shlex.quote(src)} -o /opt/pyohrli_fuzz/obj/{Path(src).stem}.o"
            for src in GOOGLE_CPP_SOURCES
        )
    )
    return objs_cmd


def build_worker_link_command(worker_cc_path: str) -> str:
    objs = " ".join(f"/opt/pyohrli_fuzz/obj/{Path(src).stem}.o" for src in GOOGLE_CPP_SOURCES)
    return (
        f"g++ -std=c++17 {PYOHRLI_CXXFLAGS} "
        f"-I/opt/pyohrli_src/cpp -I/opt/pyohrli_src/third_party/highway "
        f"{shlex.quote(worker_cc_path)} {objs} -Wl,-rpath,/usr/local/lib64 -o {WORKER_BIN}"
    )


def _has_valid_git_metadata(repo_root: Path = ROOT) -> bool:
    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        git_dir = subprocess.run(
            ["git", "rev-parse", "--git-dir"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return False
    return inside == "true" and bool(git_dir)


def _dirty_working_tree_paths(repo_root: Path = ROOT) -> list[str]:
    out = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z", "-uall"],
        cwd=repo_root,
        check=True,
        capture_output=True,
    ).stdout
    if not out:
        return []
    entries = out.split(b"\0")
    paths: list[str] = []
    idx = 0
    while idx < len(entries):
        entry = entries[idx]
        idx += 1
        if not entry:
            continue
        if len(entry) < 4:
            continue
        status = entry[:2].decode("utf-8", errors="replace")
        rel = entry[3:].decode("utf-8", errors="replace")
        paths.append(rel)
        if "R" in status or "C" in status:
            if idx < len(entries) and entries[idx]:
                paths.append(entries[idx].decode("utf-8", errors="replace"))
            idx += 1
    return sorted(set(paths))


def _is_allowed_local_overlay(rel_path: str) -> bool:
    normalized = rel_path.rstrip("/")
    for allowed in LOCAL_REPO_OVERLAY_PATHS:
        if normalized == allowed or normalized.startswith(f"{allowed}/"):
            return True
    return False


def _is_hashed(parts: tuple[str, ...]) -> bool:
    return not {".git", "__pycache__"} & set(parts) and not (parts and parts[-1].endswith(".pyc"))


def check_staged_links(tree: Path) -> None:
    """Refuse a link whose target the tree digest does not cover.

    Modal uploads the contents of whatever a file link resolves to, while the digest
    records only the link's target path.
    """
    root = Path(os.path.realpath(tree))
    for path in sorted(tree.rglob("*")):
        if not path.is_symlink():
            continue
        target = Path(os.path.realpath(path))
        if not target.is_relative_to(root) or not _is_hashed(target.relative_to(root).parts):
            raise ValueError(
                f"Cannot stage link {path.relative_to(tree).as_posix()!r}: it points outside "
                "the hashed files of its staged tree"
            )
        if not target.exists():
            raise ValueError(f"Cannot stage link {path.relative_to(tree).as_posix()!r}: its target is missing")


def compute_tree_sha256(root: Path) -> str:
    """Hash sorted relative paths, contents, executable bits and symlink targets."""
    hasher = hashlib.sha256()
    files: list[tuple[str, Path]] = []
    for path in root.rglob("*"):
        if not _is_hashed(path.relative_to(root).parts):
            continue
        if path.is_symlink() or path.is_file():
            files.append((path.relative_to(root).as_posix(), path))
    files.sort(key=lambda item: item[0])
    for rel, path in files:
        # Git records only the executable bit, so archive and checkout staging agree.
        if path.is_symlink():
            kind, data = b"link", os.fsencode(os.readlink(path))
        else:
            kind = b"exec" if path.stat().st_mode & 0o100 else b"file"
            data = path.read_bytes()
        hasher.update(kind)
        hasher.update(b"\0")
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(len(data)).encode("ascii"))
        hasher.update(b"\0")
        hasher.update(data)
        hasher.update(b"\0")
    return hasher.hexdigest()


def resolve_commit(revision: str, repo_root: Path = ROOT) -> str:
    sha = subprocess.run(
        ["git", "rev-parse", "--verify", f"{revision}^{{commit}}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"Cannot resolve commit {revision!r}")
    return sha


def validate_cli_args(args: argparse.Namespace, *, repo_root: Path = ROOT) -> str:
    """Validate CLI flags and git provenance upfront before staging or launching Modal."""
    if args.short_examples < 0 or args.long_examples < 0:
        raise ValueError("short_examples and long_examples must be >= 0")
    if args.abs_tol < 0:
        raise ValueError("abs_tol must be >= 0")
    if args.eager_max_samples < 0 or args.eager_stride < 0:
        raise ValueError("eager_max_samples and eager_stride must be >= 0")
    if getattr(args, "path_check_stride", DEFAULT_PATH_CHECK_STRIDE) < 0:
        raise ValueError("path_check_stride must be >= 0")
    if (args.mode == "shrink") != (args.output is not None):
        raise ValueError("--mode shrink needs --output, and no other mode takes it")
    if args.mutants is not None and args.mode != "shrink":
        raise ValueError("--mutants needs --mode shrink")
    if args.shrink_examples <= 0:
        raise ValueError("shrink_examples must be > 0")
    for name, cap in (("cpu", MAX_CPU), ("memory", MAX_MEMORY_MIB), ("timeout", MAX_TIMEOUT_SECONDS)):
        if not 1 <= getattr(args, name) <= cap:
            raise ValueError(f"{name} must be between 1 and {cap}")

    if not _has_valid_git_metadata(repo_root):
        raise ValueError(f"Repository root lacks valid git metadata: {repo_root}")

    scorer_commit = resolve_commit(args.scorer_commit, repo_root=repo_root)

    if args.verify_repo and not args.local_repo:
        raise ValueError(
            "--verify-repo requires valid git metadata in the staged repository and cannot be "
            "combined with git-archive staging (pass --local-repo at HEAD, or omit --verify-repo)"
        )

    if args.local_repo:
        head_commit = resolve_commit("HEAD", repo_root=repo_root)
        if scorer_commit != head_commit:
            raise ValueError(
                f"--local-repo is bound to HEAD ({head_commit}) and cannot be combined with "
                f"--scorer-commit={args.scorer_commit!r} ({scorer_commit}); omit --local-repo "
                f"to stage an arbitrary commit cleanly"
            )
        dirty_paths = _dirty_working_tree_paths(repo_root)
        disallowed = [p for p in dirty_paths if not _is_allowed_local_overlay(p)]
        if disallowed:
            raise ValueError(
                "--local-repo cannot silently ignore dirty working tree paths outside allowed "
                f"overlay paths: {disallowed}"
            )

    return scorer_commit


# ANSI control sequences and OSC strings, then any other C0 or C1 control but tab and newline.
_TERMINAL_CONTROLS = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?|[\x00-\x08\x0b-\x1f\x7f-\x9f]"
)


def sanitize_modal_output_line(line: str, *, max_line_chars: int = 4096) -> str:
    """Bound streamed Modal stdout lines and drop terminal control sequences."""
    line = _TERMINAL_CONTROLS.sub("", line)
    if len(line) <= max_line_chars:
        return line
    suffix = "\n" if line.endswith("\n") else ""
    truncated_len = max(0, max_line_chars - 32)
    return f"{line[:truncated_len]}...[truncated {len(line)} chars]{suffix}"


def stage_inputs(
    directory: Path,
    *,
    scorer_commit: str,
    local_harness: bool,
    local_repo: bool = False,
    verify_repo: bool = False,
    repo_root: Path = ROOT,
) -> StagingProvenance:
    if not _has_valid_git_metadata(repo_root):
        raise ValueError(f"Repository root lacks valid git metadata: {repo_root}")
    if not re.fullmatch(r"[0-9a-f]{40}", scorer_commit):
        scorer_commit = resolve_commit(scorer_commit, repo_root=repo_root)
    if verify_repo and not local_repo:
        raise ValueError(
            "--verify-repo requires valid git metadata in the staged repository "
            "(cannot stage via git archive without --local-repo)"
        )

    overlaid: list[str] = []
    if local_repo:
        head_commit = resolve_commit("HEAD", repo_root=repo_root)
        if scorer_commit != head_commit:
            raise ValueError(
                f"--local-repo requires scorer_commit == HEAD ({head_commit}), got {scorer_commit}"
            )
        dirty_paths = _dirty_working_tree_paths(repo_root)
        disallowed = [p for p in dirty_paths if not _is_allowed_local_overlay(p)]
        if disallowed:
            raise ValueError(
                "--local-repo cannot silently ignore dirty working tree paths outside allowed "
                f"overlay paths: {disallowed}"
            )
    else:
        dirty_paths = []

    repo_dir = directory / "repo"
    harness_dir = directory / "harness"
    repo_dir.mkdir(parents=True, exist_ok=True)
    harness_dir.mkdir(parents=True, exist_ok=True)

    includes_git_metadata = False
    if local_repo and verify_repo:
        # Clean detached checkout bound explicitly to scorer_commit (not arbitrary checked-out branch).
        # Fetch that commit alone. A clone would upload every local branch and stash.
        for command in (
            ["git", "init", "--quiet", str(repo_dir)],
            ["git", "-C", str(repo_dir), "fetch", "--quiet", "--depth=1", "--no-tags",
             "--no-write-fetch-head", repo_root.resolve().as_uri(), scorer_commit],
        ):
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(
            ["git", "-C", str(repo_dir), "checkout", "--detach", "--quiet", scorer_commit],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        staged_head = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if staged_head != scorer_commit:
            raise RuntimeError(
                f"Staged checkout HEAD {staged_head} != requested scorer_commit {scorer_commit}"
            )
        includes_git_metadata = True
    else:
        archive = subprocess.run(
            ["git", "archive", "--format=tar", scorer_commit],
            cwd=repo_root,
            check=True,
            capture_output=True,
        ).stdout
        subprocess.run(["tar", "xf", "-", "-C", str(repo_dir)], input=archive, check=True)

    if local_repo and dirty_paths:
        for rel in dirty_paths:
            src = repo_root / rel
            dst = repo_dir / rel
            # The commit may hold a link where the working tree now has a folder. Writing through it
            # would change another file, here or outside the staged tree.
            if Path(os.path.realpath(dst.parent)) != Path(os.path.realpath(repo_dir), rel).parent:
                raise ValueError(f"Cannot stage {rel!r}: its folder is a link in the commit")
            if src.is_symlink() or src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                # Never write through a link, and never copy what a link points to.
                if dst.is_symlink() or dst.is_file():
                    dst.unlink()
                shutil.copy2(src, dst, follow_symlinks=False)
                overlaid.append(rel)
            elif not src.exists() and (dst.is_symlink() or dst.exists()):
                dst.unlink()
                overlaid.append(f"deleted:{rel}")

    if local_harness:
        shutil.copytree(
            repo_root / HARNESS_DIR,
            harness_dir / HARNESS_DIR,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            symlinks=True,
        )
    else:
        harness_archive = subprocess.run(
            ["git", "archive", "--format=tar", scorer_commit, HARNESS_DIR],
            cwd=repo_root,
            check=True,
            capture_output=True,
        ).stdout
        subprocess.run(["tar", "xf", "-", "-C", str(harness_dir)], input=harness_archive, check=True)

    check_staged_links(repo_dir)
    check_staged_links(harness_dir)
    repo_sha256 = compute_tree_sha256(repo_dir)
    harness_sha256 = compute_tree_sha256(harness_dir)
    staged_source_sha256 = hashlib.sha256(
        f"scorer_commit={scorer_commit}\nrepo_sha256={repo_sha256}\nharness_sha256={harness_sha256}\n".encode(
            "utf-8"
        )
    ).hexdigest()

    provenance = StagingProvenance(
        scorer_commit=scorer_commit,
        local_repo=bool(local_repo),
        local_harness=bool(local_harness),
        verify_repo=bool(verify_repo),
        includes_git_metadata=includes_git_metadata,
        overlaid_files=tuple(sorted(overlaid)),
        repo_sha256=repo_sha256,
        harness_sha256=harness_sha256,
        staged_source_sha256=staged_source_sha256,
    )
    (directory / "staging_provenance.json").write_text(
        json.dumps(asdict(provenance), indent=2) + "\n", encoding="utf-8"
    )
    return provenance


def build_driver_args(
    args: argparse.Namespace,
    scorer_commit: str,
    *,
    staged_source_sha256: str | None = None,
) -> list[str]:
    driver_args = [
        "--worker-bin",
        WORKER_BIN,
        "--scorer-commit",
        scorer_commit,
        "--mode",
        args.mode,
        "--short-examples",
        str(args.short_examples),
        "--long-examples",
        str(args.long_examples),
        "--seed",
        str(args.seed),
        "--abs-tol",
        str(args.abs_tol),
        "--eager-max-samples",
        str(args.eager_max_samples),
        "--eager-stride",
        str(args.eager_stride),
        "--path-check-stride",
        str(getattr(args, "path_check_stride", DEFAULT_PATH_CHECK_STRIDE)),
        "--output-json",
        PRIVATE_SANDBOX_REPORT_PATH,
    ]
    if staged_source_sha256 is not None:
        driver_args.extend(["--staged-source-sha256", staged_source_sha256])
    return driver_args


def mutant_names(mutants: Path | None) -> list[str]:
    """List the directories that each hold one changed copy of the scorer package."""
    if mutants is None:
        return []
    names = sorted(path.name for path in mutants.iterdir() if (path / "torchzimtohrli").is_dir())
    if not names or not all(re.fullmatch(r"[a-z][a-z-]*", name) for name in names) or "scorer" in names:
        raise ValueError(f"No usable changed copies of torchzimtohrli in {mutants}")
    return names


def build_shrink_script(args: argparse.Namespace, scorer_commit: str, mutants: list[str]) -> str:
    """Run the shrinking search on the scorer and on each changed copy of it."""
    command = shlex.join([
        "/opt/python/bin/python3.13", "-u", f"/inputs/harness/{HARNESS_DIR}/shrink.py",
        "--worker-bin", WORKER_BIN, "--scorer-commit", scorer_commit,
        "--examples", str(args.shrink_examples), "--seed", str(args.seed),
        "--threshold", str(args.abs_tol),
    ])
    # PYTHONPATH precedes the installed scorer. Each file names the package it loaded.
    searches = [f"{command} --output {SHRINK_DIR}/scorer.jsonl"] + [
        f"env PYTHONPATH=/inputs/mutants/{name} {command} --output {SHRINK_DIR}/{name}.jsonl" for name in mutants
    ]
    # Each search uses one CPU thread, so they run side by side.
    return (
        f"mkdir -m 700 {SHRINK_DIR}; pids=; "
        + " ".join(f"{search} & pids=\"$pids $!\";" for search in searches)
        + " status=0; for pid in $pids; do wait $pid || status=1; done; exit $status"
    )


def remove_observations(output: Path, names: list[str]) -> None:
    """Remove older observations, so that a search that writes nothing leaves no file."""
    for name in names:
        (output / f"{name}.jsonl").unlink(missing_ok=True)


def fetch_observations(sandbox, output: Path, names: list[str]) -> None:
    """Copy the private observations here before the sandbox goes, even after a failed run."""
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in names:
        proc = sandbox.exec("cat", f"{SHRINK_DIR}/{name}.jsonl")
        text = proc.stdout.read()
        if proc.wait() == 0:
            _protocol.write_private_text(output / f"{name}.jsonl", text)
            print(f"Saved {output / name}.jsonl", flush=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_modal(
    args: argparse.Namespace,
    directory: Path,
    scorer_commit: str,
    provenance: StagingProvenance | None = None,
) -> int:
    import modal

    staged_sha = provenance.staged_source_sha256 if provenance is not None else "unknown"
    image = (
        modal.Image.from_registry(BASE_IMAGE, add_python=None)
        .env(
            {
                "DEBIAN_FRONTEND": "noninteractive",
                "PATH": "/opt/python/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            }
        )
        .run_commands(build_python_install_command())
        .add_local_file(
            directory / "harness" / HARNESS_DIR / "requirements.lock",
            "/tmp/pyohrli/requirements.lock",
            copy=True,
        )
        .run_commands(build_pip_install_command())
        .run_commands(build_cpp_stage_command())
        .add_local_dir(directory, remote_path="/inputs")
    )
    app = modal.App("torchzimtohrli-pyohrli-fuzz")
    gpu = None if args.gpu == "none" else args.gpu
    started, start_iso = time.time(), utc_now()
    with modal.enable_output(), app.run():
        sandbox = modal.Sandbox.create(
            "sleep",
            str(args.timeout),
            app=app,
            image=image,
            gpu=gpu,
            cpu=(args.cpu, args.cpu),  # A single number is a request without an upper limit.
            memory=(args.memory, args.memory),
            timeout=args.timeout,
        )
        try:
            print(
                f"PYOHRLI_FUZZ_MODAL app={app.app_id} sandbox={sandbox.object_id} "
                f"modal={modal.__version__} base={BASE_IMAGE} gpu={args.gpu} "
                f"cpu={args.cpu} memory={args.memory} scorer={scorer_commit} "
                f"staged_source_sha256={staged_sha} "
                f"mode={args.mode} short={args.short_examples} long={args.long_examples} "
                f"seed={args.seed} started={start_iso}",
                flush=True,
            )
            link_cmd = build_worker_link_command(f"/inputs/harness/{HARNESS_DIR}/worker.cc")
            if args.verify_repo:
                script = (
                    "set -eu; exec 2>&1; "
                    "cp -a /inputs/repo /tmp/repo; cd /tmp/repo; "
                    "git rev-parse --is-inside-work-tree >/dev/null; "
                    "if [ -n \"$(git status --porcelain)\" ]; then "
                    "git config user.name verifier; git config user.email verifier@local; "
                    "git add -A; TZ=UTC git commit -q -m 'ephemeral modal verification snapshot'; "
                    "fi; "
                    "uv --version; "
                    "make check-deps; "
                    "/opt/python/bin/python3.13 -m pytest -q tests/test_pyohrli_fuzz_protocol.py tests/test_pyohrli_fuzz.py; "
                    "export UV_PYTHON=/opt/python/bin/python3.13; "
                    "uv sync --locked --extra metrics; "
                    "rm -rf dist; "
                    "build_env=/tmp/package-build; "
                    "UV_PROJECT_ENVIRONMENT=\"$build_env\" uv sync --locked --offline --only-group build; "
                    "uv build --offline --no-build-isolation --python \"$build_env/bin/python\" --sdist; "
                    "uv build --offline --no-build-isolation --python \"$build_env/bin/python\" --wheel dist/*.tar.gz --out-dir dist; "
                    "UV_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked --offline --no-sync python -I tools/check_dist.py"
                )
            else:
                mutants = mutant_names(args.mutants)
                driver_args = " ".join(
                    shlex.quote(a)
                    for a in build_driver_args(
                        args,
                        scorer_commit,
                        staged_source_sha256=provenance.staged_source_sha256
                        if provenance is not None
                        else None,
                    )
                )
                campaign = (
                    build_shrink_script(args, scorer_commit, mutants)
                    if args.mode == "shrink"
                    else f"/opt/python/bin/python3.13 -u /inputs/harness/{HARNESS_DIR}/fuzz_driver.py {driver_args}"
                )
                script = (
                    "set -eu; exec 2>&1; "
                    "cp -a /inputs/repo /tmp/repo; cd /tmp/repo; "
                    f"{build_wheel_install_command()}; "
                    f"{link_cmd}; "
                    f"export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; {campaign}"
                )
            proc = sandbox.exec("sh", "-c", script, workdir="/tmp")
            for line in proc.stdout:
                print(sanitize_modal_output_line(line), end="", flush=True)
            rc = proc.wait()
            if args.mode == "shrink":
                fetch_observations(sandbox, args.output, ["scorer", *mutant_names(args.mutants)])
            elapsed = round(time.time() - started, 2)
            print(
                f"PYOHRLI_FUZZ_MODAL_DONE app={app.app_id} sandbox={sandbox.object_id} "
                f"rc={rc} wall_seconds={elapsed} finished={utc_now()}",
                flush=True,
            )
            return rc
        finally:
            sandbox.terminate()
    # app.run() swallows Ctrl-C, so we get here only after one.
    raise KeyboardInterrupt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scorer-commit", default="HEAD", help="Git revision for torchzimtohrli")
    parser.add_argument(
        "--local-harness",
        action="store_true",
        help="Stage tools/pyohrli_fuzz/ from the local checkout instead of git archive",
    )
    parser.add_argument(
        "--local-repo",
        action="store_true",
        help="Stage HEAD with explicitly recorded local harness/test overlays (requires --scorer-commit == HEAD)",
    )
    parser.add_argument(
        "--verify-repo",
        action="store_true",
        help="Run make check-deps, protocol pytest, uv build, and tools/check_dist.py on Modal (requires --local-repo)",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "gates", "controls", "adversarial", "short", "long", "shrink"),
        default="all",
        help="shrink searches with shrink.py and leaves the verdict to verifyzimtohrli",
    )
    parser.add_argument("--shrink-examples", type=int, default=200, help="Inputs per surface for --mode shrink")
    parser.add_argument("--mutants", type=Path, help="Directory of changed scorer copies to search as well")
    parser.add_argument("--output", type=Path, help="Private directory for the observations of --mode shrink")
    parser.add_argument("--short-examples", type=int, default=2000)
    parser.add_argument("--long-examples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--abs-tol", type=float, default=DEFAULT_ABS_TOL)
    parser.add_argument("--eager-max-samples", type=int, default=4097)
    parser.add_argument("--eager-stride", type=int, default=40)
    parser.add_argument("--path-check-stride", type=int, default=DEFAULT_PATH_CHECK_STRIDE)
    parser.add_argument("--cpu", type=int, default=DEFAULT_CPU)
    parser.add_argument("--gpu", choices=GPUS, default=DEFAULT_GPU)
    parser.add_argument("--memory", type=int, default=DEFAULT_MEMORY_MIB)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--run", action="store_true", help="Allocate Modal compute and execute")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="pyohrli-fuzz-stage-") as tmp:
        stage_dir = Path(tmp)
        try:
            scorer_commit = validate_cli_args(args)
            provenance = stage_inputs(
                stage_dir,
                scorer_commit=scorer_commit,
                local_harness=args.local_harness,
                local_repo=args.local_repo,
                verify_repo=args.verify_repo,
            )
            if mutant_names(args.mutants):
                shutil.copytree(args.mutants, stage_dir / "mutants", symlinks=True)
                check_staged_links(stage_dir / "mutants")
        except ValueError as exc:
            print(f"Invalid modal_fuzz.py configuration: {exc}", file=sys.stderr, flush=True)
            return 2
        print(
            f"Staged torchzimtohrli@{scorer_commit} "
            f"(staged_source_sha256={provenance.staged_source_sha256}, "
            f"repo_sha256={provenance.repo_sha256[:16]}, "
            f"harness_sha256={provenance.harness_sha256[:16]}, "
            f"includes_git_metadata={provenance.includes_git_metadata}, "
            f"overlaid_files={len(provenance.overlaid_files)}, "
            f"local_harness={args.local_harness}, local_repo={args.local_repo}, "
            f"verify_repo={args.verify_repo}, base={BASE_IMAGE}, gpu={args.gpu}, "
            f"cpu={args.cpu}, memory={args.memory}MiB, mode={args.mode}, "
            f"short={args.short_examples}, long={args.long_examples})",
            flush=True,
        )
        if not args.run:
            print("Dry run only; pass --run to allocate Modal compute.", flush=True)
            return 0
        if args.mode == "shrink":
            remove_observations(args.output, ["scorer", *mutant_names(args.mutants)])
        return run_modal(args, stage_dir, scorer_commit, provenance=provenance)


if __name__ == "__main__":
    raise SystemExit(main())
