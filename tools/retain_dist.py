"""Copy or restore a pinned distribution pair in private, offline Linux staging."""

import argparse
import os
import shutil
import sys
import tarfile
import zipfile
from contextlib import ExitStack
from pathlib import Path

if not __package__:  # Direct invocation with python -I -S, outside the checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.check_dist import ARCHIVES, _regular_file, verify_manifest

MANIFEST = "manifest.json"


def _directory(path: Path, handles: ExitStack, base: Path = Path(".")) -> Path:
    """Pin each directory without following links, including the caller's parents."""
    for part in path.parts or (".",):
        fd = os.open(base / part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        handles.callback(os.close, fd)
        # Give the path-based distribution reader the directory we actually opened.
        base = Path("/proc/self/fd") / str(fd)
    return base


def copy_pair(source: Path, destination: Path, expected_sha256: str) -> None:
    """Use the same operation in both directions. Never replace a destination."""
    with ExitStack() as handles, ExitStack() as rollback:
        original = _directory(source, handles)
        verify_manifest(original / MANIFEST, expected_sha256)
        parent = _directory(destination.parent, handles)
        target = parent / destination.name
        target.mkdir(mode=0o700)
        rollback.callback(target.rmdir)
        stage = _directory(Path(destination.name), handles, parent)
        for name in (*ARCHIVES, MANIFEST):
            kind = "manifest" if name == MANIFEST else "archive"
            with _regular_file(original / name, kind) as src:
                path = stage / name
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                rollback.callback(path.unlink, missing_ok=True)
                with os.fdopen(fd, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        verify_manifest(stage / MANIFEST, expected_sha256)
        rollback.pop_all()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, help="new directory under an existing private parent")
    parser.add_argument("--expected-sha256", required=True, help="independently reviewed manifest digest")
    args = parser.parse_args()
    try:
        copy_pair(args.source, args.destination, args.expected_sha256)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, EOFError,
            tarfile.TarError, zipfile.BadZipFile) as error:
        print(f"BLOCKED distribution copy ({type(error).__name__})", file=sys.stderr)
        return 2
    print("Verified copied manifest, sdist and wheel")
    return 0


if __name__ == "__main__":
    sys.exit(main())
