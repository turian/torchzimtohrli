"""Inspect the retained trio without installing it or importing the package."""

import hashlib
import os
import re
import tempfile
import tomllib
import zipfile
from email.parser import BytesHeaderParser
from pathlib import Path

from tools import check_dist as dist


_TORCH_REQ = re.compile(r"torch\s*>=\s*2\.4\.0")
_METRICS_REQ = re.compile(
    r"""torchmetrics\s*>=\s*1\.9\s*;\s*(?:extra\s*==\s*['"]metrics['"]|\(\s*extra\s*==\s*['"]metrics['"]\s*\))"""
)


def require_public(classifiers):
    if any(re.match(r"\s*private\s*::", value, re.I) for value in classifiers):
        raise ValueError("private distribution classifier")


def require_optional_metrics(fields, name):
    reqs = [value.strip() for value in fields.get_all("Requires-Dist", [])]
    if (
        fields.get_all("Provides-Extra", []) != ["metrics"]
        or len(reqs) != 2
        or not any(_TORCH_REQ.fullmatch(r) for r in reqs)
        or not any(_METRICS_REQ.fullmatch(r) for r in reqs)
    ):
        raise ValueError(f"invalid release requirements in {name}")


def check_project(commit):
    project = tomllib.loads(dist._reviewed_blob(commit, "pyproject.toml").decode())["project"]
    require_public(project.get("classifiers", []))


def verify_directory(root, pin, commit):
    manifest = dist.verify_manifest(root / "manifest.json", pin)
    if manifest["commit"] != commit or manifest["uv_lock_sha256"] != hashlib.sha256(
        dist._reviewed_blob(commit, "uv.lock")
    ).hexdigest():
        raise ValueError("manifest source or lock differs from release")
    dist._check_reviewed_modules(commit, manifest["artifacts"])
    for name in dist.ARCHIVES:
        wheel = name.endswith(".whl")
        files = dist._archive_files((root / name).read_bytes(), wheel=wheel)
        key = f"{dist.INFO}/METADATA" if wheel else "PKG-INFO"
        fields = BytesHeaderParser().parsebytes(files[key])
        if fields.defects or fields.get_all("Name") != [dist.NAME] or fields.get_all("Version") != [dist.VERSION]:
            raise ValueError(f"invalid release metadata in {name}")
        require_public(fields.get_all("Classifier", []))
        require_optional_metrics(fields, name)
    return tuple(row["sha256"] for row in manifest["artifacts"])


def verify_pair(bundle, pin, commit):
    names = ("manifest.json", *dist.ARCHIVES)
    with tempfile.TemporaryDirectory() as directory, zipfile.ZipFile(bundle) as archive:
        if sorted(archive.namelist()) != sorted(names):
            raise ValueError("expected only the retained manifest, sdist and wheel")
        root = Path(directory)
        for name in names:
            (root / name).write_bytes(archive.read(name))
        return verify_directory(root, pin, commit)


if __name__ == "__main__":
    commit = os.environ["GITHUB_SHA"]
    pin = os.environ["MANIFEST_SHA256"]
    check_project(commit)
    sdist, wheel = verify_pair(Path(os.environ["RUNNER_TEMP"]) / "pair.zip", pin, commit)
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"sdist={sdist}\nwheel={wheel}", file=output)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
        print(f"Review artifact {os.environ['ARTIFACT_ID']} at `{commit}` before approval.", file=summary)
        print(f"\n- Manifest `{pin}`\n- Sdist `{sdist}`\n- Wheel `{wheel}`", file=summary)
