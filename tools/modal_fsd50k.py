# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Run tools/verification/observe_fsd50k.py for one commit on one Modal L4.

We use the image and the pinned Google build of tools/cuda_audit.py. The
sandbox fetches the audio and is terminated after at most 900 seconds. Without
``--run`` we only stage the commit and print the plan. Run with
``uv run --script``. Arguments after ``--`` go to the observer.
"""

import argparse
import shlex
import sys
import tempfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import cuda_audit as audit

TIMEOUT = 900
# The versions of tools/cuda_audit.py. The editable install needs uv-build, the Google build setuptools.
PACKAGES = (
    "torchmetrics==1.9.0",
    "pytest==9.2.0",
    "packaging==26.4",
    "numpy==2.5.5",
    "scipy==1.18.1",
    "uv-build==0.13.13",
    "setuptools==84.2.1",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="Allocate the metered resource")
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        argv, extra = argv[: argv.index("--")], argv[argv.index("--") + 1 :]
    args = parser.parse_args(argv)
    if args.run:
        from modal_cuda import require_public_commit

        require_public_commit(args.commit)
    with tempfile.TemporaryDirectory() as tmp:
        archive = audit.stage(args.commit, Path(tmp))
        print(f"Staged {args.commit} ({archive.stat().st_size} bytes) for Modal L4", flush=True)
        return run(args, archive, extra) if args.run else 0


def run(args, archive, extra):
    import modal

    image = (
        modal.Image.from_registry(audit.IMAGE)
        .env({"PIP_BREAK_SYSTEM_PACKAGES": "1", "DEBIAN_FRONTEND": "noninteractive"})
        .run_commands(
            "set -eu; apt-get update && apt-get install -y --no-install-recommends "
            "g++ python3-dev curl ca-certificates && rm -rf /var/lib/apt/lists/*"
        )
        .pip_install(*PACKAGES)
        .run_commands(audit._BUILD_PYOHRLI_CMD)
        .add_local_file(archive, remote_path="/inputs/source.tar.gz")
        .add_local_file(args.manifest, remote_path="/inputs/manifest.json")
    )
    app = modal.App("torchzimtohrli-fsd50k-observer")
    with modal.enable_output(), app.run():
        sandbox = modal.Sandbox.create("sleep", str(TIMEOUT), app=app, image=image, gpu="L4",
                                       cpu=(4, 4), memory=(16384, 16384), timeout=TIMEOUT)
        try:
            print(f"app={app.app_id} sandbox={sandbox.object_id} commit={args.commit} image={audit.IMAGE}",
                  flush=True)
            observer = ["python", "-u", "tools/verification/observe_fsd50k.py", "/inputs/manifest.json",
                        "--pyohrli-dir", audit.PYOHRLI_DIR, *extra]
            process = sandbox.exec("sh", "-c", (
                "set -eu; exec 2>&1; mkdir -p /tmp/repo; cd /tmp/repo; tar xzf /inputs/source.tar.gz; "
                "python -m pip install -q --no-deps --no-build-isolation --no-index -e .; "
                f"exec {shlex.join(observer)}"))
            for line in process.stdout:
                print(line, end="", flush=True)
            return process.wait()
        finally:
            sandbox.terminate()


if __name__ == "__main__":
    sys.exit(main())
