"""Audit archives, then score outside the checkout with each clean installation."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import wave
import zipfile
from email.parser import BytesParser
from pathlib import Path
from xml.etree import ElementTree

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
NAME = "torchzimtohrli"
VERSION = "0.9.0"
PREFIX = f"{NAME}-{VERSION}"
INFO = f"{PREFIX}.dist-info"
MODULES = {
    "__init__", "_alignment", "_api", "_filterbank", "_inputs", "_nsim",
    "_perceptual", "_resonator", "functional", "metric",
}
LICENSES = {"LICENSE", "THIRD_PARTY_NOTICES.md"}


def validate(files: dict[str, bytes], *, wheel: bool, citation: str) -> None:
    """Require an explicit inventory, including the original adapted source bytes."""
    sources = {f"{NAME}/{module}.py" for module in MODULES}
    embedded = {
        (name if wheel else f"src/{name}"): ROOT / "src" / name for name in sources
    }
    for license_file in LICENSES:
        key = f"{INFO}/licenses/{license_file}" if wheel else license_file
        embedded[key] = ROOT / license_file

    if wheel:
        metadata = f"{INFO}/METADATA"
        generated = {metadata, f"{INFO}/WHEEL", f"{INFO}/RECORD"}
    else:
        metadata = "PKG-INFO"
        generated = {metadata, "pyproject.toml"}
        embedded["pyproject.toml.orig"] = ROOT / "pyproject.toml"
        embedded["README.md"] = ROOT / "README.md"

    diff = files.keys() ^ (generated | embedded.keys())
    if diff:
        raise ValueError(f"unexpected or missing distribution files: {sorted(diff)}")
    for name, source in embedded.items():
        if files[name] != source.read_bytes():
            raise ValueError(f"archive content differs from {source}")
    if not wheel and tomllib.loads(files["pyproject.toml"].decode()) != tomllib.loads(
        files["pyproject.toml.orig"].decode()
    ):
        raise ValueError("sdist build settings changed")

    fields = BytesParser().parsebytes(files[metadata])
    # We keep one double-quoted, top-level version in CITATION.cff. Upstream
    # references can have independent, indented versions.
    versions = [line for line in citation.splitlines() if line.startswith("version:")]
    version = fields["Version"]
    if versions != [f'version: "{version}"']:
        raise ValueError(f"CITATION.cff version must match {metadata} version {version}")
    if (
        fields["Name"] != NAME
        or fields.get_all("Version") != [VERSION]
        or fields.get_all("Author") != ["Joseph Turian"]
        or fields.get_all("Maintainer") != ["Joseph Turian"]
        or fields["License-Expression"] != "Apache-2.0"
        or set(fields.get_all("License-File", [])) != LICENSES
        or "Private :: Do Not Upload" not in fields.get_all("Classifier", [])
        or SpecifierSet(fields["Requires-Python"]) != SpecifierSet(PROJECT["requires-python"])
        or set(map(Requirement, fields.get_all("Requires-Dist", [])))
        != {Requirement("torch>=2.14.1,<2.15"), Requirement("torchmetrics>=1.9,<1.10")}
    ):
        raise ValueError(f"invalid package metadata in {metadata}")


def audit(archive: Path) -> dict:
    files = {}
    payload = archive.read_bytes()
    wheel = archive.suffix == ".whl"
    if wheel:
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            for member in z.infolist():
                if member.is_dir():
                    continue
                if member.filename in files:
                    raise ValueError(f"duplicate wheel member {member.filename}")
                files[member.filename] = z.read(member)
    else:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
            for member in tar:
                if member.isdir():
                    continue
                name = member.name.removeprefix(f"{PREFIX}/")
                if not member.isfile() or name == member.name or name in files:
                    raise ValueError(f"invalid sdist member {member.name}")
                files[name] = tar.extractfile(member).read()

    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    validate(files, wheel=wheel, citation=citation)
    stale = citation.replace(f'\nversion: "{VERSION}"', f'\nversion: "{VERSION}.dev0"', 1)
    try:
        validate(files, wheel=wheel, citation=stale)
    except ValueError as exc:
        if "CITATION.cff version" not in str(exc):
            raise
    else:
        raise AssertionError("a stale software citation passed the metadata check")
    try:
        validate(files | {"restricted.wav": b""}, wheel=wheel, citation=citation)
    except ValueError as exc:
        if "restricted.wav" not in str(exc):
            raise
    else:
        raise AssertionError("a misplaced audio file passed the allowlist")
    package = NAME if wheel else f"src/{NAME}"
    return {
        "filename": archive.name,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "files": sorted(files),
        "module_sha256": {
            f"{module}.py": hashlib.sha256(files[f"{package}/{module}.py"]).hexdigest()
            for module in sorted(MODULES)
        },
    }


PROBE = """
import hashlib, importlib.metadata, importlib.util, json, sys, sysconfig
from pathlib import Path
if len(sys.argv) > 2:
    sys.path.insert(0, sys.argv[2])
path = Path(importlib.util.find_spec("torchzimtohrli").origin).resolve()
expected = Path(sysconfig.get_path("purelib")) / "torchzimtohrli" / "__init__.py"
if path != expected.resolve():
    sys.exit("checkout shadow: " + str(path))
digests = json.loads(sys.argv[1])
found = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.parent.glob("*.py")}
for name in sorted(found.keys() | digests.keys()):
    if found.get(name) != digests.get(name):
        sys.exit("installed module digest mismatch: " + name)
import torch, torchmetrics, torchzimtohrli
if importlib.metadata.version("torchzimtohrli") != "0.9.0":
    sys.exit("installed version changed")
print(path, sys.version, torch.__version__, torchmetrics.__version__)
"""


def installed(archive: Path, work: Path, receipt: dict) -> dict[str, int]:
    if hashlib.sha256(archive.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError(f"archive changed after audit: {archive.name}")
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(work / ".venv"), UV_OFFLINE="1")
    env.pop("VIRTUAL_ENV", None)
    env.pop("PYTHONPATH", None)
    python = work / ".venv/bin/python"

    def uv(*args, **kwargs):
        return subprocess.run(["uv", *args], cwd=work, env=env, check=True, **kwargs)

    deps = ("sync", "--locked", "--project", ROOT, "--no-install-project", "--no-dev")
    if archive.suffix == ".whl":
        uv(*deps)
        uv("pip", "install", "--python", python, "--no-deps", archive)
    else:
        uv(*deps, "--group", "build")
        uv("pip", "install", "--python", python, "--no-deps", "--no-build-isolation", archive)
        uv("pip", "uninstall", "--python", python, "uv-build")
    uv("pip", "check", "--python", python)
    run = ("run", "--locked", "--project", ROOT, "--no-sync", "python", "-I")
    probe = (*run, "-c", PROBE)
    digests = json.dumps(receipt["module_sha256"])
    uv(*probe, digests)
    stale = receipt["module_sha256"] | {"metric.py": hashlib.sha256(b"").hexdigest()}
    for args, reason in [
        ((digests, ROOT / "src"), f"checkout shadow: {ROOT / 'src'}"),
        ((json.dumps(stale),), "installed module digest mismatch: metric.py"),
    ]:
        try:
            uv(*probe, *args, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            if reason not in exc.stderr:
                raise
        else:
            raise AssertionError(f"installation check missed {reason}")

    # Both examples run before we introduce any test dependencies.
    shutil.copy(ROOT / "examples/tensors.py", work)
    uv(*run, "tensors.py")
    (work / "examples").mkdir()
    shutil.copy(ROOT / "examples/score_wav.py", work / "examples")
    for filename, value in (("prediction.wav", 0), ("reference.wav", -16384)):
        with wave.open(str(work / filename), "wb") as wav:
            wav.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
            wav.writeframes(value.to_bytes(2, "little", signed=True) * 64)
    uv(*run, "examples/score_wav.py", "reference.wav", "prediction.wav")

    uv(*deps, "--inexact", "--group", "test")
    uv(*probe, digests)
    suites = ("test_api.py", "test_metric.py", "test_wav.py")
    for name in suites:
        shutil.copy(ROOT / "tests" / name, work)
    uv(*run, "-m", "pytest", "-q", "--junitxml=results.xml", *suites)
    cases = ElementTree.parse(work / "results.xml").findall(".//testcase")
    counts = {}
    for name in suites:
        suite = Path(name).stem
        counts[suite] = sum(
            c.get("classname", "").split(".")[0] == suite and c.find("skipped") is None
            for c in cases
        )
        if not counts[suite]:
            raise ValueError(f"no executed tests in {suite}")
    return counts


def main() -> None:
    dist = ROOT / "dist"
    artifacts = [dist / f"{PREFIX}.tar.gz", dist / f"{PREFIX}-py3-none-any.whl"]
    if set(dist.glob("*.whl")) | set(dist.glob("*.tar.gz")) != set(artifacts):
        raise ValueError("expected exactly one sdist and its wheel")
    manifest = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        "artifacts": [audit(path) for path in artifacts],
    }
    for path, receipt in zip(artifacts, manifest["artifacts"], strict=True):
        with tempfile.TemporaryDirectory() as directory:
            receipt["installed_tests"] = installed(path, Path(directory), receipt)
    report = json.dumps(manifest, indent=2)
    (dist / "manifest.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
