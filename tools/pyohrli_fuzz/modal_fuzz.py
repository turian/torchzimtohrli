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
from datetime import datetime, timezone
import importlib.util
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

PIP_INDEX_URL = "https://download.pytorch.org/whl/cu130"
# All pins respect the 14-day cooldown policy (every release uploaded on or before 2026-11-30).
PIP_PACKAGES = (
    "torch==2.14.1+cu130",
    "torchmetrics==1.9.0",
    "cuda-bindings==13.3.1",
    "numpy==2.5.5",
    "hypothesis==6.170.27",
    "pytest==9.2.0",
    "packaging==26.4",
    "uv-build==0.13.8",
    "PyYAML==6.0.4",
    "uv==0.13.10",
)

DEFAULT_CPU = 16
DEFAULT_GPU = "L4"
DEFAULT_MEMORY_MIB = 32768
DEFAULT_TIMEOUT_SECONDS = 1800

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
    quoted = " ".join(shlex.quote(pkg) for pkg in PIP_PACKAGES)
    return (
        "set -eu; "
        "/opt/python/bin/python3.13 -m pip install --no-cache-dir "
        f"--extra-index-url {shlex.quote(PIP_INDEX_URL)} {quoted}"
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


def resolve_commit(revision: str, repo_root: Path = ROOT) -> str:
    sha = subprocess.run(
        ["git", "rev-parse", "--verify", f"{revision}^{{commit}}"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"Cannot resolve commit {revision!r}")
    return sha


def stage_inputs(
    directory: Path,
    *,
    scorer_commit: str,
    local_harness: bool,
    local_repo: bool = False,
    repo_root: Path = ROOT,
) -> None:
    repo_dir = directory / "repo"
    harness_dir = directory / "harness"
    repo_dir.mkdir(parents=True, exist_ok=True)
    harness_dir.mkdir(parents=True, exist_ok=True)

    if local_repo:
        # Copy tracked + modified working tree files excluding .git/dist/__pycache__
        # for pre-commit verification on Modal.
        subprocess.run(
            ["git", "clone", "--no-hardlinks", str(repo_root), str(repo_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # Overlay working tree tracked and untracked files in our owned paths.
        for rel in ("tools/pyohrli_fuzz", "tests/test_pyohrli_fuzz_protocol.py", "scripts/dependencies.py"):
            src = repo_root / rel
            dst = repo_dir / rel
            if src.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            elif src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    else:
        archive = subprocess.run(
            ["git", "archive", "--format=tar", scorer_commit],
            cwd=repo_root,
            check=True,
            capture_output=True,
        ).stdout
        subprocess.run(["tar", "xf", "-", "-C", str(repo_dir)], input=archive, check=True)

    if local_harness:
        shutil.copytree(
            repo_root / HARNESS_DIR,
            harness_dir / HARNESS_DIR,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    else:
        harness_archive = subprocess.run(
            ["git", "archive", "--format=tar", scorer_commit, HARNESS_DIR],
            cwd=repo_root,
            check=True,
            capture_output=True,
        ).stdout
        subprocess.run(["tar", "xf", "-", "-C", str(harness_dir)], input=harness_archive, check=True)


def build_driver_args(args: argparse.Namespace, scorer_commit: str) -> list[str]:
    return [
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
    ]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_modal(args: argparse.Namespace, directory: Path, scorer_commit: str) -> int:
    import modal

    image = (
        modal.Image.from_registry(BASE_IMAGE, add_python=None)
        .env(
            {
                "DEBIAN_FRONTEND": "noninteractive",
                "PATH": "/opt/python/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            }
        )
        .run_commands(build_python_install_command())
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
            cpu=args.cpu,
            memory=args.memory,
            timeout=args.timeout,
        )
        try:
            print(
                f"PYOHRLI_FUZZ_MODAL app={app.app_id} sandbox={sandbox.object_id} "
                f"modal={modal.__version__} base={BASE_IMAGE} gpu={args.gpu} "
                f"cpu={args.cpu} memory={args.memory} scorer={scorer_commit} "
                f"mode={args.mode} short={args.short_examples} long={args.long_examples} "
                f"seed={args.seed} started={start_iso}",
                flush=True,
            )
            link_cmd = build_worker_link_command(f"/inputs/harness/{HARNESS_DIR}/worker.cc")
            if args.verify_repo:
                script = (
                    "set -eu; exec 2>&1; "
                    "cp -a /inputs/repo /tmp/repo; cd /tmp/repo; "
                    "if [ -n \"$(git status --porcelain)\" ]; then "
                    "git config user.name verifier; git config user.email verifier@local; "
                    "git add -A; TZ=UTC git commit -q -m 'ephemeral modal verification snapshot'; "
                    "fi; "
                    "uv --version; "
                    "make check-deps; "
                    "/opt/python/bin/python3.13 -m pytest -q tests/test_pyohrli_fuzz_protocol.py; "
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
                driver_args = " ".join(
                    shlex.quote(a) for a in build_driver_args(args, scorer_commit)
                )
                script = (
                    "set -eu; exec 2>&1; "
                    "cp -a /inputs/repo /tmp/repo; cd /tmp/repo; "
                    "/opt/python/bin/python3.13 -m pip install -q --no-deps --no-build-isolation --no-index -e .; "
                    f"{link_cmd}; "
                    f"env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
                    f"/opt/python/bin/python3.13 -u /inputs/harness/{HARNESS_DIR}/fuzz_driver.py {driver_args}"
                )
            proc = sandbox.exec("sh", "-c", script, workdir="/tmp")
            for line in proc.stdout:
                print(line, end="", flush=True)
            rc = proc.wait()
            elapsed = round(time.time() - started, 2)
            print(
                f"PYOHRLI_FUZZ_MODAL_DONE app={app.app_id} sandbox={sandbox.object_id} "
                f"rc={rc} wall_seconds={elapsed} finished={utc_now()}",
                flush=True,
            )
            return rc
        finally:
            sandbox.terminate()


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
        help="Stage working tree clone with local edits (for pre-commit --verify-repo)",
    )
    parser.add_argument(
        "--verify-repo",
        action="store_true",
        help="Run make check-deps, protocol pytest, uv build, and tools/check_dist.py on Modal",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "gates", "controls", "adversarial", "short", "long"),
        default="all",
    )
    parser.add_argument("--short-examples", type=int, default=2000)
    parser.add_argument("--long-examples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--abs-tol", type=float, default=DEFAULT_ABS_TOL)
    parser.add_argument("--eager-max-samples", type=int, default=4097)
    parser.add_argument("--eager-stride", type=int, default=40)
    parser.add_argument("--cpu", type=int, default=DEFAULT_CPU)
    parser.add_argument("--gpu", default=DEFAULT_GPU)
    parser.add_argument("--memory", type=int, default=DEFAULT_MEMORY_MIB)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--run", action="store_true", help="Allocate Modal compute and execute")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    scorer_commit = resolve_commit(args.scorer_commit)
    with tempfile.TemporaryDirectory(prefix="pyohrli-fuzz-stage-") as tmp:
        stage_dir = Path(tmp)
        stage_inputs(
            stage_dir,
            scorer_commit=scorer_commit,
            local_harness=args.local_harness,
            local_repo=args.local_repo,
        )
        print(
            f"Staged torchzimtohrli@{scorer_commit} "
            f"(local_harness={args.local_harness}, local_repo={args.local_repo}, "
            f"verify_repo={args.verify_repo}, base={BASE_IMAGE}, gpu={args.gpu}, "
            f"cpu={args.cpu}, memory={args.memory}MiB, mode={args.mode}, "
            f"short={args.short_examples}, long={args.long_examples})",
            flush=True,
        )
        if not args.run:
            print("Dry run only; pass --run to allocate Modal compute.", flush=True)
            return 0
        return run_modal(args, stage_dir, scorer_commit)


if __name__ == "__main__":
    raise SystemExit(main())
