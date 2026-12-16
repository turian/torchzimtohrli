"""Check the private restore before sharing and the downloaded assets before staging."""

import argparse
import subprocess
from pathlib import Path

from scripts.publish import check_project, verify_directory
from tools import check_dist as dist


def check_stage(root, pin, commit):
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dist.ROOT, text=True).strip() != commit:
        raise ValueError("checkout differs from frozen commit")
    if {path.name for path in root.iterdir()} != {"manifest.json", *dist.ARCHIVES}:
        raise ValueError("expected only the retained manifest, sdist and wheel")
    return verify_directory(root, pin, commit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("commit")
    parser.add_argument("manifest_sha256")
    args = parser.parse_args()
    sdist, wheel = check_stage(args.directory, args.manifest_sha256, args.commit)
    check_project(args.commit)
    print(f"Commit {args.commit}\nManifest {args.manifest_sha256}\nSdist {sdist}\nWheel {wheel}")
