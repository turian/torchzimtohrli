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
import sys
import tempfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import cuda_audit as audit

TIMEOUT = 900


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
    image = audit.modal_image(archive, (
        "set -eu; apt-get update && apt-get install -y --no-install-recommends "
        "g++ python3-dev curl ca-certificates && rm -rf /var/lib/apt/lists/*"
    )).add_local_file(args.manifest, remote_path="/inputs/manifest.json")
    observer = ["python", "-u", "tools/verification/observe_fsd50k.py", "/inputs/manifest.json",
                "--pyohrli-dir", audit.PYOHRLI_DIR, *extra]
    return audit.modal_exec(
        image, "torchzimtohrli-fsd50k-observer", "L4", TIMEOUT,
        lambda ids: f"{ids} commit={args.commit} image={audit.IMAGE}",
        observer,
    )


if __name__ == "__main__":
    sys.exit(main())
