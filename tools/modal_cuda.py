# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Run the tests of one public commit on a rented GPU, one attempt per invocation.

Modal (default): one ephemeral sandbox, one A100-40GB (or another ``--gpu``),
at most two CPU cores, 16 GiB and 600 seconds, always terminated. Hugging Face
Jobs (``--platform hf``): one job on ``--flavor`` with a ten-minute timeout;
it takes no ``--gpu`` and requires ``--driver``, the NVIDIA driver the run is
about. ``--lane floor`` runs the lowest PyTorch we support, on a Modal T4 or A10.
Without ``--run`` we only stage and print the plan. With it, the commit must be
downloadable from public GitHub. Arguments after ``--``
replace the default pytest selection. Run with ``uv run --script``.
See docs/cuda-alignment.md.
"""

import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

# pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime, Python 3.12, CUDA 13.0.3.
IMAGE = "pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44"
PACKAGES = ("torchmetrics==1.9.0", "pytest==9.2.0", "packaging==26.4", "uv-build==0.13.13")
# Only the current image takes these. The floor image has the NumPy its PyTorch was built
# with, and these releases need a newer Python than it has.
PIP_PACKAGES = ("numpy==2.5.5", "scipy==1.18.1")
# pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime, the floor that platform-smoke.yml tests on CPU.
# It ships no cuda.bindings, so the fused kernels are unavailable and CUDA scoring runs eagerly.
FLOOR_TORCH = "2.4.0"
FLOOR_IMAGE = "pytorch/pytorch@sha256:393fa73fbcfd290b46483cebc29a284fcc10d5be493e3d4844f9781152c2daa4"
FLOOR_GPUS = ("T4", "A10")
# The tests that do not need the fused kernels.
FLOOR_TESTS = ("tests/test_cuda.py", "tests/test_cuda_alignment.py::test_cuda_alignment_controls")
TESTS = ("tests/test_cuda_stress.py", "tests/test_cuda.py", "tests/test_cuda_alignment.py",
         "tests/test_cuda_fused.py", "tests/test_cuda_gradient.py", "tests/test_cuda_loader.py",
         "tests/test_cuda_walk.py", "tests/test_cuda_streams.py", "tests/test_cuda_walk_chunking.py",
         "tests/test_cuda_invariants.py")
# CUDA test files outside the default run: the guards run on CPU, the multi-GPU files
# need two devices, and the execution contracts are selected after "--".
NOT_DEFAULT = ("tests/test_cuda_audit_guards.py", "tests/test_cuda_exec_contracts.py",
               "tests/test_cuda_multigpu.py", "tests/test_cuda_multigpu_audit.py")
# Requested Modal GPU: compute capability, device names, substitutes and the GiB
# band of the named device. A listed substitute, always an 80 GiB card, runs with a
# warning. The names mirror the verifier's matrix and the bands torch2fmodel's:
# https://github.com/turian/verifyzimtohrli/blob/main/scripts/gpu-matrix.yaml
# https://github.com/turian/torch2fmodel/blob/main/experiments/cuda/check_wheel.py
SUBSTITUTE_GIB = (77, 81)
GPUS = {
    "T4": ((7, 5), ("Tesla T4", "NVIDIA T4"), (), (14, 16)),
    "A10": ((8, 6), ("NVIDIA A10", "NVIDIA A10G"), (), (21, 24)),
    "A100-40GB": ((8, 0), ("NVIDIA A100-SXM4-40GB", "NVIDIA A100-PCIE-40GB"),
                  ("NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-80GB"), (37, 41)),
    "L40S": ((8, 9), ("NVIDIA L40S",), (), (43, 48)),
    "H200": ((9, 0), ("NVIDIA H200",), ("NVIDIA H100 80GB HBM3", "NVIDIA H100 PCIe"), (137, 142)),
    "B200": ((10, 0), ("NVIDIA B200",), (), (176, 192)),
    "B300": ((10, 3), ("NVIDIA B300 SXM6 AC",), (), (264, 288)),
    "RTX-PRO-6000": ((12, 0), ("NVIDIA RTX PRO 6000 Blackwell Server Edition",), (), (93, 96)),
}
# L40S:2 rents the pair that the multi-GPU tests need.
CHOICES = (*GPUS, "L40S:2", "none")
# Hugging Face Jobs flavors with one matrix device. A job there accepts no substitute.
FLAVORS = {"t4-small": "T4", "t4-medium": "T4", "a10g-small": "A10", "a10g-large": "A10",
           "l40sx1": "L40S", "h200": "H200", "rtx-pro-6000": "RTX-PRO-6000"}
SOURCE = "https://codeload.github.com/turian/torchzimtohrli/tar.gz/"
# Print the device, driver, runtime, build and the precision and determinism flags in force.
# On a GPU run EXPECTED_GPU holds what was rented. CUDA-only tests skip and pytest
# exits 0 without a device, so we stop here unless the request was met.
ENVIRONMENT = r"""
import json, os, platform, subprocess, torch
# The floor PyTorch has no fp32_precision settings.
r = {"python": platform.python_version(), "torch": torch.__version__,
     "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
     "fp32_precision": getattr(torch.backends, "fp32_precision", None),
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
             matmul_fp32=getattr(torch.backends.cuda.matmul, "fp32_precision", None),
             cudnn_fp32=getattr(torch.backends.cudnn, "fp32_precision", None))
try:
    r["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, check=True, timeout=60).stdout.split()
except (OSError, subprocess.SubprocessError) as error:
    r["driver"] = []
    r["driver_error"] = repr(error)
print("CUDA_STRESS_ENVIRONMENT " + json.dumps(r), flush=True)
expected = json.loads(os.environ.get("EXPECTED_GPU", "null"))
if expected is not None:
    if not torch.cuda.is_available():
        raise SystemExit("GPU_CHECK FAILED: CUDA is unavailable, the CUDA tests would skip")
    if r["fused_available"] != expected["fused"]:
        raise SystemExit(f"GPU_CHECK FAILED: fused kernels available is {r['fused_available']}, "
                         f"expected {expected['fused']}")
    if "torch" in expected and torch.__version__.split("+")[0] != expected["torch"]:
        raise SystemExit(f"GPU_CHECK FAILED: torch {torch.__version__}, expected {expected['torch']}")
    if "driver" in expected:
        want = expected["driver"]
        if not r["driver"] or any(v != want and not v.startswith(want + ".") for v in r["driver"]):
            raise SystemExit(f"GPU_CHECK FAILED: driver {r['driver'] or r.get('driver_error')}, "
                             f"expected {want}")
    if torch.cuda.device_count() != expected["count"]:
        raise SystemExit(f"GPU_CHECK FAILED: {torch.cuda.device_count()} devices, "
                         f"expected {expected['count']}")
    for index in range(expected["count"]):
        name = torch.cuda.get_device_name(index)
        capability = list(torch.cuda.get_device_capability(index))
        if name not in expected["names"] + expected["substitutes"] or capability != expected["capability"]:
            raise SystemExit(f"GPU_CHECK FAILED: device {index} is {name} {capability}")
        low, high = expected["substitute_gib" if name in expected["substitutes"] else "gib"]
        memory = torch.cuda.get_device_properties(index).total_memory
        if not low * 2**30 <= memory <= high * 2**30:
            raise SystemExit(f"GPU_CHECK FAILED: device {index} {name} has {memory} bytes, "
                             f"expected {low} to {high} GiB")
        if name in expected["substitutes"]:
            print(f"GPU_CHECK WARN: {name} substitutes for the requested device", flush=True)
"""
WORKER = ('exec 2>&1; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader '
          '|| echo "nvidia-smi unavailable"; '
          'python -m pip install -q --no-deps --no-build-isolation --no-index -e .; '
          'python -c "$ENVIRONMENT_PROBE"; exec python -u -m pytest -q -rs -s -p no:cacheprovider "$@"')


def expectation(gpu, *, lane="current", driver=None, substitutes=True):
    """Return the shell export that tells the worker what we rented."""
    name, _, count = gpu.partition(":")
    capability, names, allowed, gib = GPUS[name]
    expected = {"count": int(count or 1), "capability": capability,
                "names": names, "substitutes": allowed if substitutes else (),
                "gib": gib, "substitute_gib": SUBSTITUTE_GIB, "fused": lane != "floor"}
    if lane == "floor":
        expected["torch"] = FLOOR_TORCH
    if driver is not None:
        expected["driver"] = driver
    return f"export EXPECTED_GPU={shlex.quote(json.dumps(expected))}; "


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


def modal_run(args, archive, tests):
    import modal

    # The image's own Python holds Torch; install beside it, as the image does.
    source = FLOOR_IMAGE if args.lane == "floor" else IMAGE
    image = (modal.Image.from_registry(source).env({"PIP_BREAK_SYSTEM_PACKAGES": "1"})
             .pip_install(*PACKAGES))
    if args.lane != "floor":
        image = image.pip_install(*PIP_PACKAGES)
    image = image.add_local_file(archive, remote_path="/inputs/source.tar.gz")
    app = modal.App("torchzimtohrli-cuda-stress")
    gpu = None if args.gpu == "none" else args.gpu
    with modal.enable_output(), app.run():
        sandbox = modal.Sandbox.create("sleep", "600", app=app, image=image, gpu=gpu,
                                       cpu=(2, 2), memory=(16384, 16384), timeout=600)
        try:
            print(f"app={app.app_id} sandbox={sandbox.object_id} modal={modal.__version__} "
                  f"gpu={args.gpu} lane={args.lane} image={source} commit={args.commit}", flush=True)
            device = "export TORCHZIMTOHRLI_STRESS_DEVICE=cpu; " if gpu is None else ""
            script = ("set -eu; mkdir /tmp/repo; cd /tmp/repo; tar xzf /inputs/source.tar.gz; "
                      f"export ENVIRONMENT_PROBE={shlex.quote(ENVIRONMENT)}; {device}{args.exports}"
                      f"{'' if gpu is None else expectation(gpu, lane=args.lane, driver=args.driver)}{WORKER}")
            process = sandbox.exec("sh", "-c", script, "worker", *tests)
            for line in process.stdout:
                print(line, end="", flush=True)
            return process.wait()
        finally:
            sandbox.terminate()


def hf_command(args, tests):
    # The job downloads the public commit itself, so the commit must be pushed.
    script = (f"set -eu; export PIP_BREAK_SYSTEM_PACKAGES=1; cd /tmp; python -c 'import sys, urllib.request; "
              f"urllib.request.urlretrieve(sys.argv[1], \"s.tgz\")' {SOURCE}{args.commit}; "
              "mkdir repo; tar xzf s.tgz -C repo --strip-components=1; cd repo; "
              f"python -m pip install -q {' '.join(PACKAGES)} {' '.join(PIP_PACKAGES)}; "
              f"export ENVIRONMENT_PROBE={shlex.quote(ENVIRONMENT)}; {args.exports}"
              f"{expectation(FLAVORS[args.flavor], driver=args.driver, substitutes=False)}{WORKER}")
    return ["hf", "jobs", "run", "--flavor", args.flavor, "--timeout", "10m",
            f"docker.io/{IMAGE}", "sh", "-c", script, "worker", *tests]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--platform", choices=("modal", "hf"), default="modal")
    parser.add_argument("--gpu", choices=CHOICES,
                        help="Modal GPU (default A100-40GB), or none for CPU only. The run "
                             "fails unless that device appears")
    parser.add_argument("--flavor", choices=FLAVORS, default="t4-small", help="Hugging Face Jobs flavor")
    parser.add_argument("--driver", metavar="580",
                        help="NVIDIA driver version, or its leading parts, that every device must "
                             "report. Required with --platform hf")
    parser.add_argument("--lane", choices=("current", "floor"), default="current",
                        help=f"floor: PyTorch {FLOOR_TORCH} on a Modal {' or '.join(FLOOR_GPUS)}")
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
    if args.platform == "hf" and args.lane == "floor":
        parser.error("--lane floor runs on Modal only")
    if args.platform == "hf" and args.driver is None:
        parser.error("--platform hf requires --driver, so the run cannot pass on another driver")
    args.gpu = args.gpu or (FLOOR_GPUS[0] if args.lane == "floor" else "A100-40GB")
    if args.lane == "floor" and args.gpu not in (*FLOOR_GPUS, "none"):
        parser.error(f"--lane floor takes --gpu {', '.join(FLOOR_GPUS)} or none")
    if args.driver is not None:
        if not re.fullmatch(r"[0-9]+(\.[0-9]+)*", args.driver):
            parser.error("--driver is a version such as 580 or 580.95.05")
        if args.gpu == "none":
            parser.error("--gpu none has no driver to check")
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
    tests = tests or list(FLOOR_TESTS if args.lane == "floor" else TESTS)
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
