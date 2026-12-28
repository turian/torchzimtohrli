"""Audit archives, then score outside the checkout with each clean installation."""

import argparse
import base64
import csv
import errno
import hashlib
import io
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import wave
import zipfile
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from email.parser import BytesParser
from importlib.metadata import version as installed_version
from pathlib import Path
from typing import BinaryIO
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "torchzimtohrli-distributions-v1"
NAME = "torchzimtohrli"
VERSION = "0.9.10"
PREFIX = f"{NAME}-{VERSION}"
INFO = f"{PREFIX}.dist-info"
ARCHIVES = (f"{PREFIX}.tar.gz", f"{PREFIX}-py3-none-any.whl")
MODULES = {
    "__init__", "_alignment", "_api", "_cpu_loops", "_cuda_fused", "_filterbank", "_inputs", "_nsim",
    "_perceptual", "_resonator", "functional", "metric",
}
CAPABILITIES = "gpu-capabilities.json"
GPU_CAPABILITIES = b'{"schema":"gpu-capabilities-v1","tier":"custom","kernels":["bank","bank_adjoint","fir","local_grid","repeat_sum","resonate","resonate_adjoint","trailing_sum","walk"]}\n'
PACKAGE_DATA = {"py.typed", "_cpu_loops.c", CAPABILITIES}
# The compiled sample loops. One CI job per system builds and tests its file from this commit.
LIBRARIES = {"_cpu_loops-linux-aarch64.bin", "_cpu_loops-linux-x86_64.bin", "_cpu_loops-macos-arm64.bin", "_cpu_loops-windows-x86_64.bin"}
# Current PyTorch wheels for Linux need this glibc. On an older system our file may not load, and we keep the PyTorch loops.
GLIBC = (2, 28)
LICENSES = {"LICENSE", "THIRD_PARTY_NOTICES.md"}
PUBLIC_SUITES = ("test_api", "test_metric", "test_wav")
# Runnable without arguments, before and after installing the metrics extra.
TORCH_EXAMPLES = ("examples/long_clips.py", "examples/resample.py", "examples/train.py")
METRIC_EXAMPLES = ("examples/evaluate.py", "examples/tensors.py")
BATCH_EXAMPLE = "examples/batched_backward.py"
# TorchMetrics brings the NumPy that this example reads its saved batch with.
WRITE_BATCH = """
import numpy as np
t = np.arange(96, dtype=np.float32) / 48_000
target = np.tile(0.5 * np.sin(2 * np.pi * 440 * t), (16, 2, 1)).astype(np.float32)
np.savez("batch.npz", preds=0.6 * np.roll(target, 23, axis=-1), target=target)
"""


@contextmanager
def _regular_file(path: Path, kind: str) -> Iterator[BinaryIO]:
    """Inspect and read one descriptor. O_NOFOLLOW applies to the final name."""
    if not getattr(os, "O_NOFOLLOW", None) or not getattr(os, "O_NONBLOCK", None):
        raise RuntimeError("distribution checks require POSIX O_NOFOLLOW and O_NONBLOCK")
    message = f"expected a regular {kind}: {path.name}"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as error:
        if error.errno != errno.ELOOP:
            raise  # Preserve missing paths, permission failures and other I/O errors.
        raise ValueError(message) from error
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(message)
        with os.fdopen(fd, "rb", closefd=False) as stream:
            yield stream
    finally:
        os.close(fd)


def validate_wheel(files: dict[str, bytes]) -> None:
    """Check the advertised wheel tag and every entry in this backend's RECORD."""
    metadata = BytesParser().parsebytes(files[f"{INFO}/WHEEL"])
    if (
        metadata.get_all("Wheel-Version") != ["1.0"]
        or metadata.get_all("Root-Is-Purelib") != ["true"]
        or metadata.get_all("Tag") != ["py3-none-any"]
    ):
        raise ValueError("expected a pure Python py3-none-any wheel")
    record = f"{INFO}/RECORD"
    rows = csv.reader(io.StringIO(files[record].decode("utf-8"), newline=""), strict=True)
    expected = [[record, "", ""]]
    for name, data in files.items():
        if name != record:
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            expected.append([name, f"sha256={digest}", str(len(data))])
    if sorted(rows) != sorted(expected):
        raise ValueError("wheel RECORD names, hashes or sizes do not match the archive")


def _package_fields(files: dict[str, bytes], *, wheel: bool):
    """Check public package metadata independently of the development lock."""
    from packaging.requirements import Requirement

    name = f"{INFO}/METADATA" if wheel else "PKG-INFO"
    fields = BytesParser().parsebytes(files[name])
    if any(value.startswith("Private ::") for value in fields.get_all("Classifier", [])):
        raise ValueError(f"private distribution classifier in {name}")
    if fields.get_all("Provides-Extra", []) != ["metrics"]:
        raise ValueError(f"invalid optional extras in {name}")
    requirements = fields.get_all("Requires-Dist", [])
    if len(requirements) != 3 or set(map(Requirement, requirements)) != {
        Requirement("torch>=2.4.0; python_full_version < '3.15'"),
        Requirement("torch>=2.15; python_full_version >= '3.15'"),
        Requirement('torchmetrics>=1.9; extra == "metrics"'),
    }:
        raise ValueError(f"invalid public requirements in {name}")
    return fields


def check_library(name: str, data: bytes) -> None:
    """Check that a compiled file is for the system in its name, and that its glibc is old enough."""
    header = int.from_bytes(data[60:64], "little")
    system = {
        "_cpu_loops-linux-aarch64.bin": data[:4] == b"\x7fELF" and data[18:20] == b"\xb7\x00",
        "_cpu_loops-linux-x86_64.bin": data[:4] == b"\x7fELF" and data[18:20] == b"\x3e\x00",
        "_cpu_loops-macos-arm64.bin": data[:8] == b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01",
        "_cpu_loops-windows-x86_64.bin": data[:2] == b"MZ" and data[header:header + 6] == b"PE\x00\x00\x64\x86",
    }[name]
    if not system:
        raise ValueError(f"{name} was compiled for another system")
    needs = [tuple(map(int, version)) for version in re.findall(rb"GLIBC_(\d+)\.(\d+)", data)]
    if max(needs, default=GLIBC) > GLIBC:
        raise ValueError(f"{name} needs glibc {'.'.join(map(str, max(needs)))}")


def validate(files: dict[str, bytes], *, wheel: bool, citation: str) -> dict:
    """Require an explicit inventory, including the original adapted source bytes."""
    # Detached digest verification needs only the Python standard library.
    import tomllib

    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    sources = {f"{NAME}/{module}.py" for module in MODULES} | {f"{NAME}/{name}" for name in PACKAGE_DATA}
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

    prefix = NAME if wheel else f"src/{NAME}"
    libraries = {f"{prefix}/{name}" for name in LIBRARIES}
    diff = files.keys() ^ (generated | embedded.keys() | libraries)
    if diff:
        raise ValueError(f"unexpected or missing distribution files: {sorted(diff)}")
    for name in sorted(LIBRARIES):
        check_library(name, files[f"{prefix}/{name}"])
    if files[f"{prefix}/{CAPABILITIES}"] != GPU_CAPABILITIES:
        raise ValueError("unexpected GPU capability manifest")
    if wheel:
        validate_wheel(files)
    for name, source in embedded.items():
        with _regular_file(source, "source file") as stream:
            if files[name] != stream.read():
                raise ValueError(f"archive content differs from {source}")
    if not wheel and tomllib.loads(files["pyproject.toml"].decode()) != tomllib.loads(
        files["pyproject.toml.orig"].decode()
    ):
        raise ValueError("sdist build settings changed")

    fields = _package_fields(files, wheel=wheel)
    # We keep one double-quoted, top-level version in CITATION.cff. Upstream
    # references can have independent, indented versions.
    versions = [line for line in citation.splitlines() if line.startswith("version:")]
    version = fields["Version"]
    if versions != [f'version: "{version}"']:
        raise ValueError(f"CITATION.cff version must match {metadata} version {version}")
    if (
        project["version"] != VERSION
        or fields.get_all("Name") != [NAME]
        or fields.get_all("Summary") != [project["description"]]
        or fields.get_all("Version") != [VERSION]
        or fields.get_all("Author") != ["Joseph Turian"]
        or fields.get_all("Maintainer") != ["Joseph Turian"]
        or fields.get_all("License-Expression") != ["Apache-2.0"]
        or set(fields.get_all("License-File", [])) != LICENSES
        or len(fields.get_all("Requires-Python", [])) != 1
        or SpecifierSet(fields["Requires-Python"]) != SpecifierSet(project["requires-python"])
        or fields.get_all("Keywords") != [",".join(project["keywords"])]
        or sorted(fields.get_all("Classifier", [])) != sorted(project["classifiers"])
        or sorted(fields.get_all("Project-URL", [])) != sorted(
            f"{label}, {url}" for label, url in project["urls"].items()
        )
    ):
        raise ValueError(f"invalid package metadata in {metadata}")
    return {
        "name": fields["Name"],
        "version": version,
        "provides_extra": fields.get_all("Provides-Extra", []),
        "requires_python": str(SpecifierSet(fields["Requires-Python"])),
        "requires_dist": sorted(str(Requirement(dep)) for dep in fields.get_all("Requires-Dist")),
        "license": fields["License-Expression"],
        "licenses_sha256": {
            name: hashlib.sha256(files[f"{INFO}/licenses/{name}" if wheel else name]).hexdigest()
            for name in sorted(LICENSES)
        },
    }


def _wheel_files(payload: bytes) -> dict[str, bytes]:
    files = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        for member in z.infolist():
            if member.is_dir():
                continue
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"linked wheel member {member.filename}")
            if member.filename in files:
                raise ValueError(f"duplicate wheel member {member.filename}")
            files[member.filename] = z.read(member)
    return files


def _archive_files(payload: bytes, *, wheel: bool) -> dict[str, bytes]:
    if wheel:
        return _wheel_files(payload)
    files = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
        for member in tar:
            if member.isdir():
                continue
            name = member.name.removeprefix(f"{PREFIX}/")
            if not member.isfile() or name == member.name or name in files:
                raise ValueError(f"invalid sdist member {member.name}")
            files[name] = tar.extractfile(member).read()
    return files


def _module_hashes(files: dict[str, bytes], *, wheel: bool, capabilities: bool = False) -> dict[str, str]:
    prefix = f"{NAME}/" if wheel else f"src/{NAME}/"
    members = {
        path.removeprefix(prefix): data
        for path, data in files.items() if path.startswith(prefix)
    }
    extra = members.keys() - {f"{module}.py" for module in MODULES}
    # Retained archives may predate either data file. Only new pairs ship the
    # capability manifest, always alongside the empty PEP 561 marker.
    if capabilities:
        if extra != PACKAGE_DATA | LIBRARIES or members[CAPABILITIES] != GPU_CAPABILITIES:
            raise ValueError("unexpected GPU capability manifest")
    elif extra - {"py.typed"}:
        raise ValueError("unexpected archive module inventory")
    if members.get("py.typed", b""):
        raise ValueError("unexpected archive module inventory")
    hashes = {
        name: hashlib.sha256(data).hexdigest()
        for name, data in members.items() if name not in PACKAGE_DATA | LIBRARIES
    }
    if hashes.keys() != {f"{module}.py" for module in MODULES}:
        raise ValueError("unexpected archive module inventory")
    return hashes


def _library_hashes(files: dict[str, bytes], *, wheel: bool) -> dict[str, str]:
    prefix = f"{NAME}/" if wheel else f"src/{NAME}/"
    return {name: hashlib.sha256(files[prefix + name]).hexdigest() for name in LIBRARIES if prefix + name in files}


def _reviewed_blob(commit: str, path: str) -> bytes:
    return subprocess.check_output(["git", "cat-file", "blob", f"{commit}:{path}"], cwd=ROOT)


def _check_reviewed_modules(commit: str, artifacts: list[dict]) -> None:
    """Anchor both declarations to the recorded Git objects before installing."""
    for module in sorted(MODULES):
        name = f"{module}.py"
        blob = _reviewed_blob(commit, f"src/{NAME}/{name}")
        expected = hashlib.sha256(blob).hexdigest()
        for row in artifacts:
            if row["module_sha256"].get(name) != expected:
                raise ValueError(f"{row['filename']} differs from reviewed source: {name}")


def audit(archive: Path) -> dict:
    with _regular_file(archive, "archive") as stream:
        payload = stream.read()
    wheel = archive.suffix == ".whl"
    files = _archive_files(payload, wheel=wheel)

    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    metadata = validate(files, wheel=wheel, citation=citation)
    stale = citation.replace(f'\nversion: "{VERSION}"', f'\nversion: "{VERSION}.dev0"', 1)
    try:
        validate(files, wheel=wheel, citation=stale)
    except ValueError as exc:
        if "CITATION.cff version" not in str(exc):
            raise
    else:
        raise AssertionError("a stale software citation passed the metadata check")
    for extra in ("restricted.wav", "tools/installed_tie.py", "tools/verification/observe_walk.py"):
        try:
            validate(files | {extra: b""}, wheel=wheel, citation=citation)
        except ValueError as exc:
            if extra not in str(exc):
                raise
        else:
            raise AssertionError(f"{extra} passed the distribution allowlist")
    return {
        "filename": archive.name,
        "metadata": metadata,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "files": sorted(files),
        "module_sha256": _module_hashes(files, wheel=wheel, capabilities=True),
        "library_sha256": _library_hashes(files, wheel=wheel),
    }


PROBE = """
import hashlib, importlib.metadata, importlib.util, json, sys, sysconfig
from pathlib import Path
if len(sys.argv) > 4:
    sys.path.insert(0, sys.argv[4])
path = Path(importlib.util.find_spec("torchzimtohrli").origin).resolve()
expected = Path(sysconfig.get_path("purelib")).resolve() / "torchzimtohrli" / "__init__.py"
if path != expected:
    sys.exit("checkout shadow: " + str(path))
digests = json.loads(sys.argv[1])
found = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.parent.glob("*.py")}
for name in sorted(found.keys() | digests.keys()):
    if found.get(name) != digests.get(name):
        sys.exit("installed module digest mismatch: " + name)
marker = path.parent / "py.typed"
if not marker.is_file() or marker.is_symlink() or marker.read_bytes() != b"":
    sys.exit("missing or invalid PEP 561 py.typed marker")
expect_metrics = sys.argv[2] == "1"
has_metrics = importlib.util.find_spec("torchmetrics") is not None
if has_metrics != expect_metrics:
    sys.exit(f"unexpected torchmetrics presence: {has_metrics}")
import torch, torchzimtohrli
if "torchmetrics" in sys.modules:
    sys.exit("torchmetrics imported eagerly by torchzimtohrli")
if importlib.metadata.version("torchzimtohrli") != sys.argv[3]:
    sys.exit("installed version changed")
if expect_metrics:
    import torchmetrics
    from torchzimtohrli import Zimtohrli
    print(path, sys.version, torch.__version__, torchmetrics.__version__, Zimtohrli.__name__)
else:
    try:
        _ = torchzimtohrli.Zimtohrli
    except ModuleNotFoundError as exc:
        if exc.name != "torchmetrics" or "torchzimtohrli[metrics]" not in str(exc):
            sys.exit(f"unexpected Zimtohrli error: {exc!r}")
    else:
        sys.exit("expected ModuleNotFoundError without torchmetrics")
    print(path, sys.version, torch.__version__, "no-torchmetrics")
"""


def _check_installed_modules(
    work: Path, command: Sequence[str | Path], hashes: dict, env=None, *, expect_metrics: bool = False
) -> None:
    probe = [*command, "-c", PROBE]
    digests = json.dumps(hashes)
    flag = "1" if expect_metrics else "0"
    subprocess.run([*probe, digests, flag, VERSION], cwd=work, env=env, check=True)
    stale = hashes | {"metric.py": hashlib.sha256(b"").hexdigest()}
    for args, reason in [
        ((digests, flag, VERSION, ROOT / "src"), f"checkout shadow: {ROOT / 'src'}"),
        ((json.dumps(stale), flag, VERSION), "installed module digest mismatch: metric.py"),
        ((digests, flag, f"{VERSION}.wrong"), "installed version changed"),
    ]:
        try:
            subprocess.run([*probe, *args], cwd=work, env=env, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            if reason not in exc.stderr:
                raise
        else:
            raise AssertionError(f"installation check missed {reason}")


def _stage_archive(archive: Path, work: Path, expected_sha256: str) -> Path:
    """Give uv a private copy of the exact bytes rechecked after audit."""
    with _regular_file(archive, "archive") as stream:
        payload = stream.read()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"archive changed after audit: {archive.name}")
    staged = work / archive.name
    with staged.open("xb") as stream:
        stream.write(payload)
    return staged


def _change_tie(source: bytes) -> bytes:
    strict = b"down_only = (down < diagonal) & (down <= right)"
    if source.count(strict) != 1:
        raise ValueError("expected a single strict down/diagonal comparison")
    return source.replace(strict, strict.replace(b"down < diagonal", b"down <= diagonal"))


def _mutant_install(archive: Path, env: dict, deps: tuple, run: tuple) -> dict[str, str]:
    """Build a private wheel from the audited modules with one changed comparison."""
    root = archive.parent / "mutant"
    source = root / "source"
    package = source / "src" / NAME
    package.mkdir(parents=True)
    original = _wheel_files(archive.read_bytes())
    for name in ("pyproject.toml", "README.md", *LICENSES):
        shutil.copyfile(ROOT / name, source / name)
    expected = {}
    for module in MODULES:
        name = f"{module}.py"
        data = original[f"{NAME}/{name}"]
        if module == "_alignment":
            data = _change_tie(data)
        (package / name).write_bytes(data)
        expected[name] = hashlib.sha256(data).hexdigest()
    for name in PACKAGE_DATA | LIBRARIES:
        (package / name).write_bytes(original[f"{NAME}/{name}"])

    mutant_env = dict(env, UV_PROJECT_ENVIRONMENT=str(root / ".venv"))

    def uv(*args):
        subprocess.run(["uv", *args], cwd=root, env=mutant_env, check=True)

    uv(
        "build", "--offline", "--no-build-isolation", "--python", sys.executable,
        "--wheel", source, "--out-dir", root,
    )
    wheel = root / archive.name
    payload = wheel.read_bytes()
    files = _wheel_files(payload)
    validate_wheel(files)
    record = f"{INFO}/RECORD"
    alignment = f"{NAME}/_alignment.py"
    if files != original | {alignment: _change_tie(original[alignment]), record: files[record]}:
        raise ValueError("unexpected payload change in tie control wheel")
    python = root / ".venv/bin/python"
    uv(*deps)
    uv("pip", "install", "--python", python, "--no-deps", wheel)
    uv("pip", "check", "--python", python)
    uv(*run, "-c", PROBE, json.dumps(expected), "0", VERSION)
    return {
        "TORCHZIMTOHRLI_TIE_MUTANT_PYTHON": str(python),
        "TORCHZIMTOHRLI_TIE_MUTANT_WHEEL": str(wheel),
        "TORCHZIMTOHRLI_TIE_MUTANT_SHA256": expected["_alignment.py"],
        "TORCHZIMTOHRLI_TIE_MUTANT_WHEEL_SHA256": hashlib.sha256(payload).hexdigest(),
    }


def _stage_installed_tests(work: Path, commit: str, *, standalone: bool) -> None:
    """Check every input before writing any of the standalone scripts."""
    paths = ["examples/score_wav.py", *(f"tests/{suite}.py" for suite in PUBLIC_SUITES)]
    if not standalone:
        paths.extend((
            *TORCH_EXAMPLES, *METRIC_EXAMPLES, BATCH_EXAMPLE,
            "tools/installed_tie.py", "tests/test_installed_tie.py",
            "tools/probe_gradients.py", "tests/test_public_api_snapshot.py",
        ))

    checked = {}
    for path in paths:
        with _regular_file(ROOT / path, "script") as stream:
            data = stream.read()
        if data != _reviewed_blob(commit, path):
            raise ValueError(f"{path} differs from reviewed source")
        checked[work / path.removeprefix("tests/")] = data
    for target, data in checked.items():
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(data)


def _direction_receipt(report: dict, commit: str, wheel_sha256: str) -> dict:
    """Require the short CPU result and keep its evidence separate from suite counts."""
    expected = {
        "protocol": "directional-f32-v4", "case": "signs-96", "device": "cpu",
        "verdict": "PASS", "directional_verdict": "AGREEMENT",
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"installed gradient {key}: expected {value}, got {report.get(key)!r}")
    fine = report["steps"][-1]
    return {
        **expected, "commit": commit, "wheel_sha256": wheel_sha256,
        "python": report["python"], "torch": report["torch"],
        "direction_sha256": report["direction_sha256"],
        "finest": {key: fine[key] for key in ("h", "projection", "slope", "budget")},
        "decrease": report["descent"]["decrease"],
    }


def _probe_reason(output: bytes | None) -> str:
    """Return the probe's own verdict and reason, bounded, and nothing else it printed."""
    try:
        report = json.loads(output)
        return f"{report['verdict']}: {report['reason']}"[:300]
    except (TypeError, ValueError, KeyError):
        return "no report"


def _exercise_observers(work: Path, commit: str, wheel_sha256: str, env: dict) -> None:
    """Run the CPU observers on synthetic inputs before imports create bytecode."""
    for name in (
        "verify_wheel", "observe_walk", "odaq_device", "test_odaq_device", "odaq_split",
        "test_odaq_split", "observe_ranks", "gpu_loader", "test_gpu_loader_install",
    ):
        (work / f"{name}.py").write_bytes(_reviewed_blob(commit, f"tools/verification/{name}.py"))
    # The launcher tests use the verifier's names for the launcher and its scorer.
    for name, path in (("verify-wheel.py", "tools/verification/verify_wheel.py"),
                       ("odaq.py", "benchmarks/odaq.py")):
        (work / name).write_bytes(_reviewed_blob(commit, path))
    venv = work / ".venv"
    python = venv / "bin/python"
    (work / "walk.json").write_text(json.dumps([[[[0], [1]], [[1], [0]]]]))
    walk = subprocess.check_output(
        [python, "-IB", "verify_wheel.py", "observe_walk.py", "walk.json", "--device", "cpu"],
        cwd=work, env=dict(env, VIRTUAL_ENV=str(venv), ZIMT_WHEEL_SHA256=wheel_sha256),
    )
    subprocess.run(
        [python, "-IB", "test_gpu_loader_install.py", venv / ARCHIVES[1], wheel_sha256],
        cwd=work, check=True, env=env,
    )
    for test in ("test_odaq_device.py", "test_odaq_split.py"):
        subprocess.run(
            [python, "-IB", test], cwd=work, check=True,
            env=dict(env, VIRTUAL_ENV=str(venv), ZIMT_WHEEL_SHA256=wheel_sha256,
                     ZIMT_ODAQ_SCRIPT=str(work / "odaq.py")),
        )
    # SciPy belongs to the locked development environment only.
    ranks = subprocess.check_output([sys.executable, "-IB", "observe_ranks.py"], cwd=work,
                                    input=b"[[1,2,3],[3,1,2]]")
    if not json.loads(walk) or not json.loads(ranks):
        raise ValueError("missing walk or rank observations")


def installed(archive: Path, work: Path, receipt: dict, commit: str) -> dict[str, int]:
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(work / ".venv"), UV_OFFLINE="1")
    env.pop("VIRTUAL_ENV", None)
    env.pop("PYTHONPATH", None)
    python = work / ".venv/bin/python"

    def uv(*args, **kwargs):
        return subprocess.run(["uv", *args], cwd=work, env=env, check=True, **kwargs)

    deps = ("sync", "--locked", "--project", ROOT, "--no-install-project", "--no-dev")
    if archive.suffix == ".whl":
        uv(*deps)
        # The observer launcher verifies the direct URL against the wheel in the environment.
        archive = _stage_archive(archive, work / ".venv", receipt["sha256"])
        uv("pip", "install", "--python", python, "--no-deps", archive)
        if sys.version_info[:2] == (3, 13):
            _exercise_observers(work, commit, receipt["sha256"], env)
    else:
        archive = _stage_archive(archive, work, receipt["sha256"])
        uv(*deps, "--group", "build")
        uv("pip", "install", "--python", python, "--no-deps", "--no-build-isolation", archive)
        uv("pip", "uninstall", "--python", python, "uv-build")
    uv("pip", "check", "--python", python)
    run = ("run", "--locked", "--project", ROOT, "--no-sync", "python", "-I")
    _check_installed_modules(work, ("uv", *run), receipt["module_sha256"], env, expect_metrics=False)
    # The installed tests below must score with the compiled loops.
    uv(*run, "-c", "from torchzimtohrli._cpu_loops import _load; raise SystemExit(_load() is None)")

    # Exercise the functional examples with Torch alone before installing [metrics].
    _stage_installed_tests(work, commit, standalone=False)
    for filename, value in (("prediction.wav", 0), ("reference.wav", -16384)):
        with wave.open(str(work / filename), "wb") as wav:
            wav.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
            wav.writeframes(value.to_bytes(2, "little", signed=True) * 64)
    uv(*run, "examples/score_wav.py", "reference.wav", "prediction.wav")
    for example in TORCH_EXAMPLES:
        uv(*run, example)

    # Install the optional metrics extra and run the stateful metric examples before test deps.
    uv(*deps, "--inexact", "--extra", "metrics")
    uv("pip", "check", "--python", python)
    for example in METRIC_EXAMPLES:
        uv(*run, example)
    uv(*run, "-c", WRITE_BATCH)
    uv(*run, BATCH_EXAMPLE, "batch.npz")

    uv(*deps, "--inexact", "--extra", "metrics", "--group", "test")
    uv(*run, "-c", PROBE, json.dumps(receipt["module_sha256"]), "1", VERSION)
    mode = "sdist" if archive.suffix != ".whl" else "pristine"
    if mode == "pristine" and sys.version_info[:2] == (3, 13):
        mode = "wheel"
        try:
            probe = uv(*run, "tools/probe_gradients.py", "--device", "cpu", "--case", "signs-96",
                       stdout=subprocess.PIPE)
        except subprocess.CalledProcessError as error:
            raise ValueError(f"installed gradient probe exited {error.returncode}, "
                             f"{_probe_reason(error.stdout)}") from None
        direction = _direction_receipt(json.loads(probe.stdout), commit, receipt["sha256"])
        print("INSTALLED_GRADIENT", json.dumps(direction, allow_nan=False, sort_keys=True), flush=True)
        env.update(_mutant_install(archive, env, deps, run))
    env.update(
        TORCHZIMTOHRLI_INSTALLED_TIE=mode,
        TORCHZIMTOHRLI_TIE_ARCHIVE=str(archive),
        TORCHZIMTOHRLI_TIE_ARCHIVE_SHA256=receipt["sha256"],
        TORCHZIMTOHRLI_TIE_COMMIT=commit,
        TORCHZIMTOHRLI_TIE_VERSION=VERSION,
        TORCHZIMTOHRLI_ALIGNMENT_SHA256=receipt["module_sha256"]["_alignment.py"],
    )
    # Run the 0.9.4 signature contract against each installed archive without
    # copying the checkout examples or changing the v1 manifest's suite keys.
    snapshot = "test_public_api_snapshot.py::PublicApiSnapshot"
    uv(*run, "-m", "pytest", "-q", "-s", "--junitxml=tie.xml", "test_installed_tie.py",
       f"{snapshot}::test_exact_all_dir_and_version",
       f"{snapshot}::test_exact_public_signatures",
       f"{snapshot}::test_removed_legacy_exports_absent_from_top_level")
    cases = ElementTree.parse(work / "tie.xml").findall(".//testcase")
    if (not any(case.get("classname") == "test_installed_tie" for case in cases)
            or any(case.find("skipped") is not None for case in cases)):
        raise ValueError("expected all installed tie and signature controls to execute")
    return _public_tests(work, ("uv", *run), env)


def _executed_tests(report: Path) -> dict[str, int]:
    """Count passing cases in each required suite, ignoring skipped cases."""
    counts = dict.fromkeys(PUBLIC_SUITES, 0)
    for case in ElementTree.parse(report).findall(".//testcase"):
        suite = case.get("classname", "").split(".")[0]
        if case.find("failure") is not None or case.find("error") is not None:
            raise ValueError(f"unsuccessful installed test in {suite}")
        if suite in counts and case.find("skipped") is None:
            counts[suite] += 1
    for suite, count in counts.items():
        if not count:
            raise ValueError(f"no executed tests in {suite}")
    return counts


def _public_tests(work: Path, command: Sequence[str | Path], env=None) -> dict[str, int]:
    suites = [f"{suite}.py" for suite in PUBLIC_SUITES]
    subprocess.run(
        [*command, "-m", "pytest", "-q", "--junitxml=results.xml", *suites],
        cwd=work, env=env, check=True,
    )
    return _executed_tests(work / "results.xml")


def verify_manifest(path: Path, expected_sha256: str) -> dict:
    """Recheck a copied pair against a separately retained manifest digest."""
    with _regular_file(path, "manifest") as stream:
        raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    if manifest["schema"] != SCHEMA:
        raise ValueError("unknown distribution manifest schema")
    rows = manifest["artifacts"]
    if tuple(row["filename"] for row in rows) != ARCHIVES:
        raise ValueError("expected the release sdist and wheel in order")
    source, wheel = rows
    if source["metadata"] != wheel["metadata"] or source["module_sha256"] != wheel["module_sha256"]:
        raise ValueError("sdist and wheel differ in release metadata or source payload")
    if set(source["module_sha256"]) != {f"{module}.py" for module in MODULES}:
        raise ValueError("unexpected module inventory")
    if source["metadata"]["name"] != NAME or source["metadata"]["version"] != VERSION:
        raise ValueError("unexpected package name or version")
    capabilities = f"{NAME}/{CAPABILITIES}" in wheel.get("files", [])
    if capabilities != (f"src/{NAME}/{CAPABILITIES}" in source.get("files", [])):
        raise ValueError("sdist and wheel differ in GPU capability inventory")
    if source.get("library_sha256") != wheel.get("library_sha256"):
        raise ValueError("sdist and wheel differ in their compiled files")
    for name, row in zip(ARCHIVES, rows, strict=True):
        with _regular_file(path.parent / name, "archive") as stream:
            payload = stream.read()
        if hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise ValueError(f"archive SHA-256 mismatch: {name}")
        # Reopen nothing by path. Inspect the same bytes whose digest we just checked.
        is_wheel = name.endswith(".whl")
        files = _archive_files(payload, wheel=is_wheel)
        for module, actual in _module_hashes(files, wheel=is_wheel, capabilities=capabilities).items():
            if row["module_sha256"][module] != actual:
                raise ValueError(f"module SHA-256 mismatch: {name} {module}")
        if row.get("library_sha256", {}) != _library_hashes(files, wheel=is_wheel):
            raise ValueError(f"compiled file SHA-256 mismatch: {name}")
    return manifest


def check_installed_wheel(manifest: dict, digest: str) -> None:
    """Replay the verified wheel's public tests in the caller's isolated environment."""
    if not sys.flags.isolated or Path.cwd().is_relative_to(ROOT):
        raise ValueError("run with python -I outside the checkout")
    _, wheel = manifest["artifacts"]
    command = (sys.executable, "-I")
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        _check_installed_modules(work, command, wheel["module_sha256"], expect_metrics=True)
        _stage_installed_tests(work, manifest["commit"], standalone=True)
        counts = _public_tests(work, command)
    print("INSTALLED_WHEEL", json.dumps({
        "commit": manifest["commit"], "manifest_sha256": digest, "wheel_sha256": wheel["sha256"],
        "module_count": len(wheel["module_sha256"]),
        "python": platform.python_version(), "torch": installed_version("torch"),
        "torchmetrics": installed_version("torchmetrics"), "installed_tests": counts,
    }, sort_keys=True))


def copy_pair(source: Path, destination: Path, expected_sha256: str) -> None:
    """Retain or restore in private staging with exclusive control of both trees."""
    for directory in (source, destination.parent):
        for path in (*reversed(directory.parents), directory):
            if not stat.S_ISDIR(path.lstat().st_mode):
                raise NotADirectoryError("staging requires real directories")

    verify_manifest(source / "manifest.json", expected_sha256)
    with ExitStack() as rollback:
        destination.mkdir(mode=0o700)
        rollback.callback(destination.rmdir)
        for name in (*ARCHIVES, "manifest.json"):
            kind = "manifest" if name == "manifest.json" else "archive"
            with _regular_file(source / name, kind) as src:
                target = destination / name
                fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                rollback.callback(target.unlink, missing_ok=True)
                with os.fdopen(fd, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                    dst.flush()
                    os.fsync(dst.fileno())
        verify_manifest(destination / "manifest.json", expected_sha256)
        # Sync the new names too, in the new directory and in its parent.
        for directory in (destination, destination.parent):
            _sync_directory(directory)
        rollback.pop_all()


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_retrieval(dist: Path, digest: str) -> None:
    """Exercise the same read-only check on copied, swapped and restored bytes."""
    with tempfile.TemporaryDirectory() as directory:
        stage = Path(directory)
        path = stage / "manifest.json"

        def copy(source: str, target: str) -> None:
            kind = "manifest" if source == path.name else "archive"
            with _regular_file(dist / source, kind) as src, (stage / target).open("wb") as dst:
                shutil.copyfileobj(src, dst)

        for name in (*ARCHIVES, path.name):
            copy(name, name)
        verify_manifest(path, digest)
        for name, other in zip(ARCHIVES, reversed(ARCHIVES), strict=True):
            copy(other, name)
            try:
                verify_manifest(path, digest)
            except ValueError as error:
                if str(error) != f"archive SHA-256 mismatch: {name}":
                    raise
            else:
                raise AssertionError(f"accepted wrong bytes for {name}")
            copy(name, name)
            verify_manifest(path, digest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-manifest", type=Path)
    parser.add_argument("--expected-sha256")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--copy-to", type=Path, help="copy the verified trio to a new private directory")
    action.add_argument("--check-installed-wheel", action="store_true",
                        help="also verify the current installation and run its public tests")
    args = parser.parse_args()
    if (args.copy_to or args.check_installed_wheel
            or args.verify_manifest is not None or args.expected_sha256 is not None):
        if not args.verify_manifest or not args.expected_sha256:
            parser.error("provide --verify-manifest and --expected-sha256 together")
        if args.copy_to:
            if args.verify_manifest.name != "manifest.json":
                parser.error("copy requires manifest.json")
            try:
                copy_pair(args.verify_manifest.parent, args.copy_to, args.expected_sha256)
            except (OSError, RuntimeError) as error:
                parser.exit(2, f"blocked distribution copy ({type(error).__name__})\n")
            except (ValueError, KeyError, TypeError, EOFError,
                    tarfile.TarError, zipfile.BadZipFile) as error:
                parser.exit(1, f"failed distribution copy ({type(error).__name__})\n")
            print("Verified copied manifest, sdist and wheel")
            return
        manifest = verify_manifest(args.verify_manifest, args.expected_sha256)
        if args.check_installed_wheel:
            check_installed_wheel(manifest, args.expected_sha256)
        print("Verified wheel and sdist digests")
        return

    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("distribution audit requires a clean source checkout")
    dist = ROOT / "dist"
    artifacts = [dist / name for name in ARCHIVES]
    if set(dist.glob("*.whl")) | set(dist.glob("*.tar.gz")) != set(artifacts):
        raise ValueError("expected exactly one sdist and its wheel")
    manifest = {
        "schema": SCHEMA,
        "build": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
            "packages": {name: installed_version(name) for name in ("torch", "torchmetrics", "uv-build")},
        },
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        "artifacts": [audit(path) for path in artifacts],
    }
    _check_reviewed_modules(manifest["commit"], manifest["artifacts"])
    for path, receipt in zip(artifacts, manifest["artifacts"], strict=True):
        with tempfile.TemporaryDirectory() as directory:
            receipt["installed_tests"] = installed(path, Path(directory), receipt, manifest["commit"])
    report = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    digest = hashlib.sha256(report).hexdigest()
    (dist / "manifest.json").write_bytes(report)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        copy_pair(dist, root / "saved", digest)
        copy_pair(root / "saved", root / "restored", digest)
        check_retrieval(root / "restored", digest)
    checksum = f"{digest}  manifest.json\n"
    (dist / "manifest.json.sha256").write_bytes(checksum.encode("ascii"))
    print(checksum, file=sys.stderr, end="")
    print(report.decode("utf-8"), end="")


if __name__ == "__main__":
    main()
