# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Run the tests of one public commit on a rented GPU, one attempt per invocation.

Modal (default): one ephemeral sandbox, one A100-40GB (or ``--gpu none``),
at most two CPU cores, 16 GiB and 600 seconds, always terminated. Hugging Face
Jobs (``--platform hf``): one job on ``--flavor`` with a ten-minute timeout;
it takes no ``--gpu``.
Without ``--run`` we only stage and print the plan. With it, the commit must be
downloadable from public GitHub. Arguments after ``--``
replace the default pytest selection. Run with ``uv run --script``.
See docs/cuda-alignment.md.
"""

import argparse
import re
import shlex
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

# pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime, Python 3.12, CUDA 13.0.3.
IMAGE = "pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44"
PACKAGES = ("torchmetrics==1.9.0", "pytest==9.2.0", "packaging==26.4", "numpy==2.5.5",
            "scipy==1.18.1", "uv-build==0.13.13")
TESTS = ("tests/test_cuda_stress.py", "tests/test_cuda.py", "tests/test_cuda_alignment.py",
         "tests/test_cuda_fused.py", "tests/test_cuda_gradient.py", "tests/test_cuda_loader.py",
         "tests/test_cuda_walk.py", "tests/test_cuda_streams.py", "tests/test_cuda_walk_chunking.py",
         "tests/test_cuda_invariants.py")
# CUDA test files outside the default run: the guards run on CPU, the multi-GPU files
# need two devices, and the execution contracts are selected after "--".
NOT_DEFAULT = ("tests/test_cuda_audit_guards.py", "tests/test_cuda_exec_contracts.py",
               "tests/test_cuda_multigpu.py", "tests/test_cuda_multigpu_audit.py")
SOURCE = "https://codeload.github.com/turian/torchzimtohrli/tar.gz/"
# Print the device, driver, runtime, build and the precision and determinism flags in force.
ENVIRONMENT = r"""
import json, platform, torch
r = {"python": platform.python_version(), "torch": torch.__version__,
     "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
     "fp32_precision": torch.backends.fp32_precision,
     "matmul_precision": torch.get_float32_matmul_precision(),
     "deterministic": torch.are_deterministic_algorithms_enabled(),
     "cudnn_deterministic": torch.backends.cudnn.deterministic,
     "cudnn_benchmark": torch.backends.cudnn.benchmark}
try:
    import cuda.bindings
    r["cuda_bindings"] = cuda.bindings.__version__
except ImportError as error:
    r["cuda_bindings"] = repr(error)
if torch.cuda.is_available():
    from torchzimtohrli import _cuda_fused
    device = torch.device("cuda", 0)
    r.update(gpu=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0),
             fused_available=_cuda_fused.available(device),
             matmul_fp32=torch.backends.cuda.matmul.fp32_precision,
             cudnn_fp32=torch.backends.cudnn.fp32_precision)
print("CUDA_STRESS_ENVIRONMENT " + json.dumps(r), flush=True)
"""
WORKER = ('exec 2>&1; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader '
          '|| echo "nvidia-smi unavailable"; '
          'python -m pip install -q --no-deps --no-build-isolation --no-index -e .; '
          'python -c "$ENVIRONMENT_PROBE"; exec python -u -m pytest -q -rs -s -p no:cacheprovider "$@"')


def stage(commit, directory):
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Supply a full 40-character commit")
    archive = directory / "source.tar.gz"
    # Tracked files of that commit only, whichever branch is checked out.
    subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(archive), commit],
                   cwd=Path(__file__).resolve().parents[1], check=True)
    return archive


def require_public_commit(commit):
    """Stop unless anyone can download the commit from GitHub."""
    try:
        with urllib.request.urlopen(urllib.request.Request(SOURCE + commit, method="HEAD"), timeout=30):
            pass
    except OSError as error:
        raise SystemExit(f"{commit} is not downloadable from public GitHub ({error}); push it first")


def run_in_sandbox(modal, name, image, *, gpu, cpus, seconds, banner, detail, command):
    """Stream one command from an ephemeral 16 GiB sandbox, and always terminate it."""
    app = modal.App(name)
    with modal.enable_output(), app.run():
        sandbox = modal.Sandbox.create("sleep", str(seconds), app=app, image=image, gpu=gpu,
                                       cpu=(cpus, cpus), memory=(16384, 16384), timeout=seconds)
        try:
            print(f"{banner}app={app.app_id} sandbox={sandbox.object_id} modal={modal.__version__} {detail}",
                  flush=True)
            process = sandbox.exec(*command)
            for line in process.stdout:
                print(line, end="", flush=True)
            return process.wait()
        finally:
            sandbox.terminate()


def modal_run(args, archive, tests):
    import modal

    # The image's Debian Python holds Torch; install beside it, as the image does.
    image = (modal.Image.from_registry(IMAGE).env({"PIP_BREAK_SYSTEM_PACKAGES": "1"})
             .pip_install(*PACKAGES)
             .add_local_file(archive, remote_path="/inputs/source.tar.gz"))
    gpu = None if args.gpu == "none" else args.gpu
    device = "export TORCHZIMTOHRLI_STRESS_DEVICE=cpu; " if gpu is None else ""
    script = ("set -eu; mkdir /tmp/repo; cd /tmp/repo; tar xzf /inputs/source.tar.gz; "
              f"export ENVIRONMENT_PROBE={shlex.quote(ENVIRONMENT)}; {device}{args.exports}{WORKER}")
    return run_in_sandbox(modal, "torchzimtohrli-cuda-stress", image, gpu=gpu, cpus=2, seconds=600,
                          banner="", detail=f"gpu={args.gpu} image={IMAGE} commit={args.commit}",
                          command=("sh", "-c", script, "worker", *tests))


def hf_command(args, tests):
    # The job downloads the public commit itself, so the commit must be pushed.
    script = (f"set -eu; export PIP_BREAK_SYSTEM_PACKAGES=1; cd /tmp; python -c 'import sys, urllib.request; "
              f"urllib.request.urlretrieve(sys.argv[1], \"s.tgz\")' {SOURCE}{args.commit}; "
              "mkdir repo; tar xzf s.tgz -C repo --strip-components=1; cd repo; "
              f"python -m pip install -q {' '.join(PACKAGES)}; "
              f"export ENVIRONMENT_PROBE={shlex.quote(ENVIRONMENT)}; {args.exports}{WORKER}")
    return ["hf", "jobs", "run", "--flavor", args.flavor, "--timeout", "10m",
            f"docker.io/{IMAGE}", "sh", "-c", script, "worker", *tests]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--platform", choices=("modal", "hf"), default="modal")
    parser.add_argument("--gpu", choices=("A100-40GB", "none"),
                        help="Modal GPU (default A100-40GB), or none for CPU only")
    parser.add_argument("--flavor", default="t4-small", help="Hugging Face Jobs flavor")
    parser.add_argument("--env", action="append", default=[], metavar="TORCHZIMTOHRLI_X=1",
                        help="Opt-in test switch; repeatable. No other variables are passed.")
    parser.add_argument("--run", action="store_true", help="Allocate the metered resource")
    argv, tests = sys.argv[1:], []
    if "--" in argv:
        argv, tests = argv[: argv.index("--")], argv[argv.index("--") + 1 :]
    args = parser.parse_args(argv)
    if args.platform == "hf" and args.gpu is not None:
        parser.error("--platform hf rents the --flavor hardware and takes no --gpu; "
                     "use --platform modal --gpu none for a CPU dry run")
    args.gpu = args.gpu or "A100-40GB"
    if not re.fullmatch("[0-9a-f]{40}", args.commit):
        parser.error("--commit must be a full 40-character lowercase commit")
    if not all(re.fullmatch(r"TORCHZIMTOHRLI_[A-Z_]+=[\w.-]*", e) for e in args.env):
        parser.error("--env accepts only TORCHZIMTOHRLI_NAME=value switches")
    gpu = args.platform == "hf" or args.gpu != "none"
    if gpu and any(e.startswith("TORCHZIMTOHRLI_STRESS_DEVICE=") for e in args.env):
        parser.error("a GPU run needs no TORCHZIMTOHRLI_STRESS_DEVICE; use --gpu none for a dry run")
    args.exports = "".join(f"export {e}; " for e in args.env)
    if args.run:
        require_public_commit(args.commit)
    tests = tests or list(TESTS)
    if args.platform == "hf":
        command = hf_command(args, tests)
        print(" ".join(shlex.quote(c) for c in command[:8]), "...", flush=True)
        return subprocess.run(command).returncode if args.run else 0
    with tempfile.TemporaryDirectory() as tmp:
        archive = stage(args.commit, Path(tmp))
        print(f"Staged {args.commit} ({archive.stat().st_size} bytes) for {args.gpu}", flush=True)
        return modal_run(args, archive, tests) if args.run else 0


if __name__ == "__main__":
    sys.exit(main())
