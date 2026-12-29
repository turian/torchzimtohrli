"""Small metadata controls in addition to the archive and installation checks."""

import base64
import hashlib
import importlib.util
import io
import json
import re
import os
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from metrics_requirement_cases import ACCEPTED, REJECTED
from tools.check_dist import (
    ARCHIVES, BATCH_EXAMPLE, INFO, LIBRARIES, LICENSES, METRIC_EXAMPLES, MODULES, NAME, PACKAGE_DATA, PREFIX, PROBE, ROOT,
    SCHEMA, TORCH_EXAMPLES, VERSION,
    _change_tie, _check_reviewed_modules, _direction_receipt, _executed_tests, _module_hashes, _probe_reason,
    _package_fields, _reviewed_blob, _stage_archive, _stage_installed_tests, _wheel_files, check_library, check_retrieval,
    validate, validate_wheel, verify_manifest,
)


def _data_files(package):
    """List the files beside the modules in a package directory."""
    return {
        path.name for path in package.iterdir()
        if path.is_file() and path.suffix != ".py" and path.name != ".DS_Store"
    }


# The first bytes of a file for each system.
LIBRARY_HEADERS = {
    "_cpu_loops-linux-aarch64.bin": b"\x7fELF" + bytes(14) + b"\xb7\x00",
    "_cpu_loops-linux-x86_64.bin": b"\x7fELF" + bytes(14) + b"\x3e\x00 GLIBC_2.2.5 GLIBC_2.14 ",
    "_cpu_loops-macos-arm64.bin": b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01",
    "_cpu_loops-windows-x86_64.bin": b"MZ" + bytes(58) + b"\x40\x00\x00\x00PE\x00\x00\x64\x86",
}


def write_modules(path, modules):
    """Write actual package members for the standard-library retrieval check."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path, "w") as archive:
            for name, payload in modules.items():
                archive.writestr(f"{NAME}/{name}", payload)
    else:
        with tarfile.open(path, "w:gz") as archive:
            for name, payload in modules.items():
                info = tarfile.TarInfo(f"{PREFIX}/src/{NAME}/{name}")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DistributionChecks(unittest.TestCase):
    def test_release_archives_reject_private_classifiers(self):
        public = (
            b"Provides-Extra: metrics\n"
            b"Requires-Dist: torch>=2.4.0 ; python_full_version < '3.15'\n"
            b"Requires-Dist: torch>=2.15 ; python_full_version >= '3.15'\n"
            b'Requires-Dist: torchmetrics>=1.9; extra == "metrics"\n\n'
        )
        for wheel, name in ((False, "PKG-INFO"), (True, f"{INFO}/METADATA")):
            with self.subTest(archive=name):
                private = b"Classifier: Private :: Do Not Upload\n" + public
                with self.assertRaisesRegex(ValueError, "private distribution classifier"):
                    _package_fields({name: private}, wheel=wheel)
                _package_fields({name: public}, wheel=wheel)

    def test_public_floors_reject_caps_and_unconditional_torchmetrics_in_each_format(self):
        original = (
            b"Provides-Extra: metrics\n"
            b"Requires-Dist: torch>=2.4.0 ; python_full_version < '3.15'\n"
            b"Requires-Dist: torch>=2.15 ; python_full_version >= '3.15'\n"
            b"Requires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n\n"
        )
        for wheel, name in ((False, "PKG-INFO"), (True, f"{INFO}/METADATA")):
            _package_fields({name: original}, wheel=wheel)
            for minimum, cap in ((b"torch>=2.4.0", b",<3.0"), (b"torchmetrics>=1.9", b",<1.10")):
                with self.subTest(archive=name, dependency=minimum):
                    capped = original.replace(minimum, minimum + cap)
                    with self.assertRaisesRegex(ValueError, "invalid public requirements"):
                        _package_fields({name: capped}, wheel=wheel)
                    _package_fields({name: original}, wheel=wheel)
            with self.subTest(archive=name, fault="unsafe-worker-runtime"):
                unsafe = original.replace(b"torch>=2.15", b"torch>=2.14.1")
                with self.assertRaisesRegex(ValueError, "invalid public requirements"):
                    _package_fields({name: unsafe}, wheel=wheel)
            with self.subTest(archive=name, fault="unconditional-torchmetrics"):
                unconditional = original.replace(b" ; extra == 'metrics'", b"")
                with self.assertRaisesRegex(ValueError, "invalid public requirements"):
                    _package_fields({name: unconditional}, wheel=wheel)
            with self.subTest(archive=name, fault="missing-provides-extra"):
                no_extra = original.replace(b"Provides-Extra: metrics\n", b"")
                with self.assertRaisesRegex(ValueError, "invalid optional extras"):
                    _package_fields({name: no_extra}, wheel=wheel)

    def test_shared_metrics_requirement_cases(self):
        def metadata(requirement):
            return (
                "Provides-Extra: metrics\n"
                "Requires-Dist: torch>=2.4.0 ; python_full_version < '3.15'\n"
                "Requires-Dist: torch>=2.15 ; python_full_version >= '3.15'\n"
                f"Requires-Dist: {requirement}\n\n"
            ).encode()

        for line in ACCEPTED:
            with self.subTest(accepted=line):
                _package_fields({"PKG-INFO": metadata(line)}, wheel=False)
        for line in REJECTED:
            with self.subTest(rejected=line), self.assertRaises(ValueError):
                _package_fields({"PKG-INFO": metadata(line)}, wheel=False)

    def test_validate_rejects_wrong_archive_version(self):
        self.assertEqual(VERSION, "0.9.10")
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        self.assertEqual(VERSION, project["version"])
        tie_spec = importlib.util.spec_from_file_location(
            "_torchzimtohrli_test_installed_tie", ROOT / "tests" / "test_installed_tie.py"
        )
        assert tie_spec is not None and tie_spec.loader is not None
        tie_module = importlib.util.module_from_spec(tie_spec)
        tie_spec.loader.exec_module(tie_module)
        self.assertEqual(tie_module.EXPECTED_VERSION, VERSION)
        citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")

        def build_files(*, wheel: bool, version: str) -> dict[str, bytes]:
            headers = [
                f"Name: {NAME}",
                f"Version: {version}",
                f"Summary: {project['description']}",
                "Author: Joseph Turian",
                "Maintainer: Joseph Turian",
                "License-Expression: Apache-2.0",
                *(f"License-File: {name}" for name in sorted(LICENSES)),
                f"Requires-Python: {project['requires-python']}",
                f"Keywords: {','.join(project['keywords'])}",
                *(f"Classifier: {value}" for value in project["classifiers"]),
                *(f"Project-URL: {label}, {url}" for label, url in project["urls"].items()),
                "Provides-Extra: metrics",
                "Requires-Dist: torch>=2.4.0 ; python_full_version < '3.15'",
                "Requires-Dist: torch>=2.15 ; python_full_version >= '3.15'",
                'Requires-Dist: torchmetrics>=1.9; extra == "metrics"',
            ]
            metadata_bytes = ("\n".join(headers) + "\n\n").encode("utf-8")
            sources = {f"{NAME}/{module}.py" for module in MODULES} | {
                f"{NAME}/{name}" for name in PACKAGE_DATA
            }
            files = {
                (name if wheel else f"src/{name}"): (ROOT / "src" / name).read_bytes()
                for name in sources
            }
            package = NAME if wheel else f"src/{NAME}"
            files |= {f"{package}/{name}": data for name, data in LIBRARY_HEADERS.items()}
            for license_file in LICENSES:
                key = f"{INFO}/licenses/{license_file}" if wheel else license_file
                files[key] = (ROOT / license_file).read_bytes()
            if wheel:
                files[f"{INFO}/METADATA"] = metadata_bytes
                files[f"{INFO}/WHEEL"] = (
                    b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
                )
                record_key = f"{INFO}/RECORD"
                rows = []
                for name, data in sorted(files.items()):
                    digest = (
                        base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
                    )
                    rows.append(f"{name},sha256={digest},{len(data)}")
                rows.append(f"{record_key},,")
                files[record_key] = ("\n".join(rows) + "\n").encode("utf-8")
            else:
                files["PKG-INFO"] = metadata_bytes
                pyproject_bytes = (ROOT / "pyproject.toml").read_bytes()
                files["pyproject.toml"] = pyproject_bytes
                files["pyproject.toml.orig"] = pyproject_bytes
                files["README.md"] = (ROOT / "README.md").read_bytes()
            return files

        for wheel in (False, True):
            valid = build_files(wheel=wheel, version=VERSION)
            self.assertEqual(validate(valid, wheel=wheel, citation=citation)["version"], VERSION)
            package = NAME if wheel else f"src/{NAME}"
            for library, other in zip(sorted(LIBRARIES), sorted(LIBRARIES, reverse=True), strict=True):
                key = f"{package}/{library}"
                with self.subTest(wheel=wheel, library=library):
                    missing = {name: data for name, data in valid.items() if name != key}
                    with self.assertRaisesRegex(ValueError, "unexpected or missing distribution files"):
                        validate(missing, wheel=wheel, citation=citation)
                    with self.assertRaisesRegex(ValueError, "another system"):
                        validate(valid | {key: LIBRARY_HEADERS[other]}, wheel=wheel, citation=citation)
            for wrong in ("0.9.8", "0.9.9", "0.9.11"):
                with self.subTest(wheel=wheel, wrong=wrong):
                    matching_citation = citation.replace(
                        f'\nversion: "{VERSION}"', f'\nversion: "{wrong}"', 1
                    )
                    self.assertNotEqual(matching_citation, citation)
                    bad = build_files(wheel=wheel, version=wrong)
                    with self.assertRaisesRegex(ValueError, "invalid package metadata"):
                        validate(bad, wheel=wheel, citation=matching_citation)

    def test_installed_probe_rejects_wrong_version(self):
        self.assertEqual(VERSION, "0.9.10")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            purelib = root / "purelib"
            pkg = purelib / NAME
            pkg.mkdir(parents=True)
            init_source = (
                "def __getattr__(name):\n"
                "    if name == 'Zimtohrli':\n"
                "        raise ModuleNotFoundError(\n"
                "            'Install torchzimtohrli[metrics]', name='torchmetrics'\n"
                "        )\n"
                "    raise AttributeError(name)\n"
            )
            (pkg / "__init__.py").write_text(init_source, encoding="utf-8")
            (pkg / "py.typed").write_bytes(b"")
            (purelib / "torch.py").write_text("__version__ = '2.14.1+cpu'\n", encoding="utf-8")
            digests = json.dumps({
                "__init__.py": hashlib.sha256((pkg / "__init__.py").read_bytes()).hexdigest()
            })

            runner = (
                "import sys, sysconfig\n"
                "purelib = sys.argv.pop(1)\n"
                "sys.path.insert(0, purelib)\n"
                "orig_get_path = sysconfig.get_path\n"
                "sysconfig.get_path = lambda name, *a, **kw: "
                "purelib if name == 'purelib' else orig_get_path(name, *a, **kw)\n"
                "exec(sys.argv.pop(1), {'__name__': '__main__'})\n"
            )

            def run_with_installed_version(installed: str) -> subprocess.CompletedProcess[str]:
                for existing in purelib.glob("*.dist-info"):
                    for child in existing.iterdir():
                        child.unlink()
                    existing.rmdir()
                dist_info = purelib / f"{NAME}-{installed}.dist-info"
                dist_info.mkdir()
                (dist_info / "METADATA").write_text(
                    f"Metadata-Version: 2.1\nName: {NAME}\nVersion: {installed}\n",
                    encoding="utf-8",
                )
                return subprocess.run(
                    [sys.executable, "-I", "-S", "-c", runner, str(purelib), PROBE, digests, "0", VERSION],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )

            ok = run_with_installed_version("0.9.10")
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertIn("no-torchmetrics", ok.stdout)
            for wrong in ("0.9.8", "0.9.9", "0.9.11"):
                with self.subTest(installed=wrong):
                    bad = run_with_installed_version(wrong)
                    self.assertNotEqual(bad.returncode, 0)
                    self.assertIn("installed version changed", bad.stderr)

            marker = pkg / "py.typed"
            (root / "empty").write_bytes(b"")
            for case, plant in (
                ("missing", lambda: None),
                ("not empty", lambda: marker.write_bytes(b"partial\n")),
                ("symlink", lambda: marker.symlink_to(root / "empty")),
            ):
                with self.subTest(marker=case):
                    marker.unlink()
                    plant()
                    bad = run_with_installed_version("0.9.10")
                    self.assertNotEqual(bad.returncode, 0)
                    self.assertIn("missing or invalid PEP 561 py.typed marker", bad.stderr)
                    marker.unlink(missing_ok=True)
                    marker.write_bytes(b"")
            restored = run_with_installed_version("0.9.10")
            self.assertEqual(restored.returncode, 0, restored.stderr)

    def test_count_only_executed_installed_tests(self):
        cases = (
            '<testcase classname="test_api" name="mono"/>'
            '<testcase classname="test_api.Batch" name="stereo"/>'
            '<testcase classname="test_api" name="optional"><skipped/></testcase>'
            '<testcase classname="test_metric" name="streamed"/>'
        )
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "results.xml"

            def read(wav):
                report.write_text(f"<testsuites><testsuite>{cases}{wav}</testsuite></testsuites>")
                return _executed_tests(report)

            valid = '<testcase classname="test_wav" name="pcm"/>'
            expected = {"test_api": 2, "test_metric": 1, "test_wav": 1}
            self.assertEqual(read(valid), expected)
            for absent in ("", '<testcase classname="test_wav" name="pcm"><skipped/></testcase>'):
                with self.assertRaisesRegex(ValueError, "no executed tests in test_wav"):
                    read(absent)
            for tag in ("failure", "error"):
                with self.assertRaisesRegex(ValueError, "unsuccessful installed test"):
                    read(f'<testcase classname="test_wav" name="pcm"><{tag}/></testcase>')
            self.assertEqual(read(valid), expected)

    def test_distribution_inventory_matches_runtime_modules(self):
        package = Path(__file__).resolve().parents[1] / "src" / NAME
        self.assertEqual({path.stem for path in package.glob("*.py")}, MODULES)
        # A checkout holds the compiled loops of no system, or of those we built or downloaded.
        self.assertEqual(_data_files(package) - LIBRARIES, PACKAGE_DATA)
        self.assertEqual((package / "py.typed").read_bytes(), b"")

    def test_inventory_ignores_only_finder_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory)
            for name in ("__init__.py", "py.typed", ".DS_Store", "stray.wav"):
                (package / name).write_bytes(b"")
            self.assertEqual(_data_files(package), {"py.typed", "stray.wav"})

    def test_compiled_files_match_the_loader_their_system_and_an_old_glibc(self):
        from torchzimtohrli import _cpu_loops

        self.assertEqual(set(_cpu_loops.LIBRARIES.values()), LIBRARIES)
        self.assertEqual(LIBRARY_HEADERS.keys(), LIBRARIES)
        with self.assertRaisesRegex(ValueError, "needs glibc 2.35"):
            check_library("_cpu_loops-linux-x86_64.bin", LIBRARY_HEADERS["_cpu_loops-linux-x86_64.bin"] + b"GLIBC_2.35")
        for name in LIBRARIES:
            check_library(name, LIBRARY_HEADERS[name])
            for other in LIBRARIES - {name}:
                with self.subTest(name=name, other=other), self.assertRaisesRegex(ValueError, "another system"):
                    check_library(name, LIBRARY_HEADERS[other])

    def test_gpu_capabilities_declare_every_shipped_kernel(self):
        package = ROOT / "src" / NAME
        source = "".join(path.read_text() for path in package.glob("*.py"))
        kernels = re.findall(r"__global__ void (\w+)\(", source)
        # A kernel written any other way must not slip past the pattern above.
        self.assertEqual(len(kernels), source.count("__global__"))
        declared = json.loads((package / "gpu-capabilities.json").read_bytes())["kernels"]
        self.assertEqual(declared, sorted(kernels))

    def test_gpu_capabilities_require_the_complete_profile(self):
        data = (ROOT / "src" / NAME / "gpu-capabilities.json").read_bytes()
        for wheel, prefix in ((True, f"{NAME}/"), (False, f"src/{NAME}/")):
            modules = {f"{prefix}{m}.py": b"" for m in MODULES}
            path = f"{prefix}gpu-capabilities.json"
            typed = modules | {f"{prefix}py.typed": b""}
            loops = {f"{prefix}{name}": b"" for name in ("_cpu_loops.c", *LIBRARIES)}
            complete = typed | loops | {path: data}
            with self.subTest(wheel=wheel):
                self.assertEqual(_module_hashes(complete, wheel=wheel, capabilities=True),
                                 _module_hashes(typed, wheel=wheel))
                with self.assertRaisesRegex(ValueError, "unexpected archive module inventory"):
                    _module_hashes(complete, wheel=wheel)
                for bad in (
                    typed, complete | {path: data.replace(b"custom", b"base")}, modules | loops | {path: data},
                    complete | {path: data.replace(b"\n", b"\r\n")}, typed | {path: data},
                    *({name: file for name, file in complete.items() if name != loop} for loop in loops),
                ):
                    with self.assertRaisesRegex(ValueError, "GPU capability manifest"):
                        _module_hashes(bad, wheel=wheel, capabilities=True)

    def test_gpu_capabilities_must_ship_in_both_archives(self):
        modules = {f"{module}.py": b"" for module in MODULES}
        digests = {name: hashlib.sha256(data).hexdigest() for name, data in modules.items()}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"

            def check(source, wheel, library=b"", in_wheel=b""):
                rows = []
                for name, marked, prefix in zip(ARCHIVES, (source, wheel), (f"src/{NAME}", NAME), strict=True):
                    files = modules | {"py.typed": b""}
                    # The digests of an archive describe its own files, unless we plant another library.
                    compiled = in_wheel if name.endswith(".whl") else b""
                    if marked:
                        files |= {"_cpu_loops.c": b""} | dict.fromkeys(LIBRARIES, compiled)
                        files["gpu-capabilities.json"] = (ROOT / "src" / NAME / "gpu-capabilities.json").read_bytes()
                    rows.append({
                        "filename": name, "sha256": write_modules(root / name, files),
                        "metadata": {"name": NAME, "version": VERSION}, "module_sha256": digests,
                        "files": [f"{prefix}/{path}" for path in files],
                        "library_sha256": dict.fromkeys(LIBRARIES if marked else (), hashlib.sha256(library or compiled).hexdigest()),
                    })
                data = json.dumps({"schema": SCHEMA, "artifacts": rows}).encode()
                manifest.write_bytes(data)
                verify_manifest(manifest, hashlib.sha256(data).hexdigest())

            check(True, True)
            for source in (False, True):
                with self.subTest(source=source), self.assertRaisesRegex(ValueError, "differ in GPU capability inventory"):
                    check(source, not source)
            with self.assertRaisesRegex(ValueError, "compiled file SHA-256 mismatch"):
                check(True, True, library=b"another file")
            with self.assertRaisesRegex(ValueError, "differ in their compiled files"):
                check(True, True, in_wheel=b"another file")
            check(True, True)

    def test_legacy_module_hashes_allow_only_empty_package_data(self):
        modules = {f"{m}.py": b"" for m in MODULES}
        for wheel, prefix in ((True, f"{NAME}/"), (False, f"src/{NAME}/")):
            base = {f"{prefix}{name}": data for name, data in modules.items()}
            with self.subTest(wheel=wheel):
                expected = _module_hashes(base, wheel=wheel)
                self.assertEqual(_module_hashes(base | {f"{prefix}py.typed": b""}, wheel=wheel), expected)
                for bad in (
                    base | {f"{prefix}py.typed": b"not-empty"},
                    base | {f"{prefix}extra.txt": b""},
                ):
                    with self.assertRaisesRegex(ValueError, "unexpected archive module inventory"):
                        _module_hashes(bad, wheel=wheel)

    def test_tie_control_changes_only_one_strict_comparison(self):
        source = Path(__file__).resolve().parents[1] / "src" / NAME / "_alignment.py"
        original = source.read_bytes()
        changed = _change_tie(original)
        self.assertEqual(changed.count(b"(down <= diagonal)"), 1)
        self.assertEqual(changed.replace(b"(down <= diagonal)", b"(down < diagonal)"), original)
        for invalid in (changed, original + original):
            with self.assertRaisesRegex(ValueError, "single strict"):
                _change_tie(invalid)
        self.assertEqual(_change_tie(source.read_bytes()), changed)

    def test_wheel_record_and_platform_tag(self):
        wheel = f"{INFO}/WHEEL"
        record = f"{INFO}/RECORD"
        data = b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        row = f"{wheel},sha256=JCVX9z8V-js2aV5qmQR2E3fiCs-Yu3vPO91cCBmO1JM,59\n".encode()
        files = {wheel: data, record: row + f"{record},,\n".encode()}
        validate_wheel(files)
        for invalid in (row, row + files[record], files[record].replace(b"JCVX", b"KCVX")):
            with self.assertRaisesRegex(ValueError, "RECORD"):
                validate_wheel(files | {record: invalid})
        with self.assertRaisesRegex(ValueError, "py3-none-any"):
            validate_wheel(files | {wheel: data.replace(b"py3", b"py2")})

    def test_linked_wheel_member_is_not_source(self):
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w") as archive:
            link = zipfile.ZipInfo(f"{NAME}/_cuda_fused.py")
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(link, b"other.py")
        with self.assertRaisesRegex(ValueError, "linked wheel member"):
            _wheel_files(payload.getvalue())

    def test_manifest_pin_and_source_identity_before_retrieval(self):
        # No archives should be opened when the pin or the payload comparison fails.
        rows = [{"filename": name, "metadata": {}, "module_sha256": {}} for name in ARCHIVES]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            for field in ("metadata", "module_sha256"):
                rows[1][field]["changed"] = "different"
                data = json.dumps({"schema": SCHEMA, "artifacts": rows}).encode()
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "manifest SHA-256 mismatch"):
                    verify_manifest(path, "0" * 64)
                with self.assertRaisesRegex(ValueError, "sdist and wheel differ"):
                    verify_manifest(path, hashlib.sha256(data).hexdigest())
                rows[1][field].clear()

    def test_installed_direction_requires_both_verdicts_for_the_short_cpu_case(self):
        report = {
            "protocol": "directional-f32-v4", "case": "signs-96", "device": "cpu",
            "verdict": "PASS", "directional_verdict": "AGREEMENT",
            "python": "3.13.18", "torch": "2.14.1+cpu", "direction_sha256": "a" * 64,
            "steps": [{"h": 2**-11, "projection": 0.00386, "slope": 0.00390625, "budget": 0.00051}],
            "descent": {"decrease": 0.000069},
        }
        commit, wheel = "b" * 40, "c" * 64
        for key, wrong in (("protocol", "directional-f32-v2"), ("directional_verdict", "UNRESOLVED"), ("verdict", "BLOCKED"),
                           ("case", "signs-1137"), ("device", "cuda")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"installed gradient {key}"):
                _direction_receipt(report | {key: wrong}, commit, wheel)
        receipt = _direction_receipt(report, commit, wheel)
        self.assertEqual((receipt["commit"], receipt["wheel_sha256"]), (commit, wheel))
        self.assertEqual(receipt["finest"], report["steps"][-1])

    def test_failed_probe_keeps_a_bounded_reason(self):
        output = json.dumps({"verdict": "BLOCKED", "reason": "x" * 1000, "other": "private"}).encode()
        self.assertEqual(_probe_reason(output), ("BLOCKED: " + "x" * 1000)[:300])
        for unreadable in (None, b"Traceback", b"[]", b"{}"):
            self.assertEqual(_probe_reason(unreadable), "no report")

    def test_every_example_runs_from_the_archives_or_is_the_known_exception(self):
        # It needs the loopback interface, which is down in the offline job's network namespace.
        exceptions = {"examples/distributed_eval.py"}
        installed = {"examples/score_wav.py", *TORCH_EXAMPLES, *METRIC_EXAMPLES, BATCH_EXAMPLE}
        examples = {f"examples/{path.name}" for path in (ROOT / "examples").glob("*.py")}
        self.assertEqual(examples, installed | exceptions)

    def test_installed_scripts_match_producer_before_staging(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "work"
            work.mkdir()
            public = ("examples/score_wav.py", "tests/test_api.py", "tests/test_metric.py", "tests/test_wav.py")
            scripts = (
                *public, "examples/long_clips.py", "examples/resample.py", "examples/train.py",
                "examples/evaluate.py", "examples/tensors.py", "examples/batched_backward.py",
                "tools/installed_tie.py", "tests/test_installed_tie.py",
                "tools/probe_gradients.py", "tests/test_public_api_snapshot.py",
            )
            for path in scripts:
                (root / path).parent.mkdir(exist_ok=True)
                (root / path).write_text(path)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "add", *scripts], cwd=root, check=True)
            tree = subprocess.check_output(["git", "write-tree"], cwd=root, text=True).strip()
            with patch("tools.check_dist.ROOT", root):
                for path in scripts:
                    with self.subTest(path=path):
                        (root / path).write_text("changed")
                        with self.assertRaisesRegex(ValueError, path):
                            _stage_installed_tests(work, tree, standalone=path in public)
                        self.assertEqual(list(work.iterdir()), [])
                        (root / path).write_text(path)
                for standalone, expected in ((True, public), (False, scripts)):
                    target = work / ("public" if standalone else "full")
                    target.mkdir()
                    _stage_installed_tests(target, tree, standalone=standalone)
                    self.assertEqual(
                        {p.relative_to(target).as_posix(): p.read_text() for p in target.rglob("*.py")},
                        {path.removeprefix("tests/"): path for path in expected},
                    )

    def test_install_stages_only_the_rechecked_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "install"
            work.mkdir()
            (root / "archives").mkdir()
            linked = root / "linked"
            linked.symlink_to(root / "archives", target_is_directory=True)
            for name in ARCHIVES:
                archive = linked / name
                payload = name.encode()
                digest = hashlib.sha256(payload).hexdigest()
                with self.assertRaises(FileNotFoundError):
                    _stage_archive(archive, work, digest)
                saved = root / "saved"
                saved.write_bytes(payload)
                archive.symlink_to(saved)
                with self.assertRaisesRegex(ValueError, "expected a regular archive"):
                    _stage_archive(archive, work, digest)
                archive.unlink()
                archive.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "archive changed after audit"):
                    _stage_archive(archive, work, digest)
                saved.replace(archive)
                if os.geteuid() != 0:
                    archive.chmod(0)
                    with self.assertRaises(PermissionError):
                        _stage_archive(archive, work, digest)
                    archive.chmod(0o600)
                staged = _stage_archive(archive, work, digest)
                self.assertEqual(staged, work / name)
                archive.write_bytes(b"changed again")
                self.assertEqual(staged.read_bytes(), payload)

    def test_detached_cli_checks_pinned_identity_and_regular_files(self):
        checkout = Path(__file__).resolve().parents[1]
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
        # Read committed bytes, so that uncommitted module edits cannot fail this check.
        modules = {f"{m}.py": _reviewed_blob(commit, f"src/{NAME}/{m}.py") for m in MODULES}
        digests = {name: hashlib.sha256(data).hexdigest() for name, data in modules.items()}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "check_dist.py"
            script.write_bytes((checkout / "tools/check_dist.py").read_bytes())
            stage = root / "stage"
            stage.mkdir()
            path = stage / "manifest.json"
            linked = root / "linked"
            linked.symlink_to(stage, target_is_directory=True)
            rows = []
            for name in ARCHIVES:
                rows.append({
                    "filename": name,
                    "sha256": write_modules(stage / name, modules),
                    "metadata": {"name": NAME, "version": VERSION},
                    "module_sha256": digests.copy(),
                })

            def write_manifest():
                data = json.dumps({"schema": SCHEMA, "artifacts": rows}).encode()
                path.write_bytes(data)
                return hashlib.sha256(data).hexdigest()

            def check(digest, error=None):
                result = subprocess.run(
                    [sys.executable, "-I", "-S", script, "--verify-manifest", linked / path.name,
                     "--expected-sha256", digest],
                    cwd=stage, env=os.environ | {"PATH": ""}, capture_output=True, text=True, timeout=10,
                )
                if error is None:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("Verified wheel and sdist digests", result.stdout)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, result.stderr)

            _check_reviewed_modules(commit, rows)
            check(write_manifest())
            # Agreement between two declarations cannot authenticate the CUDA source.
            cuda = "_cuda_fused.py"
            changed = modules | {cuda: modules[cuda] + b"\n# changed\n"}
            missing = {name: data for name, data in modules.items() if name != cuda}
            for row in rows:
                row["module_sha256"][cuda] = hashlib.sha256(changed[cuda]).hexdigest()
            with self.assertRaisesRegex(ValueError, "differs from reviewed source: _cuda_fused"):
                _check_reviewed_modules(commit, rows)
            check(write_manifest(), "module SHA-256 mismatch")
            for row in rows:
                row["module_sha256"][cuda] = digests[cuda]
            _check_reviewed_modules(commit, rows)
            check(write_manifest())
            # Keep whole-archive hashes current so only the member check can reject.
            for row in rows:
                archive = stage / row["filename"]
                row["sha256"] = write_modules(archive, changed)
                check(write_manifest(), f"module SHA-256 mismatch: {archive.name} {cuda}")
                row["sha256"] = write_modules(archive, missing)
                check(write_manifest(), "unexpected archive module inventory")
                row["sha256"] = write_modules(archive, modules)
                check(write_manifest())
            for field in ("name", "version"):
                for row in rows:
                    row["metadata"][field] += ".changed"
                check(write_manifest(), "unexpected package name or version")
                for row in rows:
                    row["metadata"][field] = row["metadata"][field].removesuffix(".changed")
            for row in rows:
                del row["module_sha256"]["metric.py"]
            with self.assertRaisesRegex(ValueError, "differs from reviewed source: metric.py"):
                _check_reviewed_modules(commit, rows)
            check(write_manifest(), "unexpected module inventory")
            for row in rows:
                row["module_sha256"]["metric.py"] = digests["metric.py"]
            _check_reviewed_modules(commit, rows)
            digest = write_manifest()
            check(digest)
            for flag in ("O_NOFOLLOW", "O_NONBLOCK"):
                with patch.object(os, flag, None):
                    with self.assertRaisesRegex(RuntimeError, "require POSIX O_NOFOLLOW"):
                        verify_manifest(path, digest)
                verify_manifest(path, digest)

            # A linked parent is allowed. A link or FIFO at the final name
            # must fail even if the saved file has the expected digest.
            check_retrieval(linked, digest)
            for file in (path, *(stage / name for name in ARCHIVES)):
                kind = "manifest" if file == path else "archive"
                for fault in ("symlink", "fifo"):
                    saved = file.rename(stage / "saved")
                    if fault == "symlink":
                        file.symlink_to(saved)
                    else:
                        os.mkfifo(file)
                    # Run the shared guard with a timeout before opening a FIFO in process.
                    error = f"expected a regular {kind}: {file.name}"
                    check(digest, error)
                    with self.assertRaisesRegex(ValueError, error):
                        check_retrieval(linked, digest)
                    if kind == "archive" and fault == "fifo":
                        expected = hashlib.sha256(saved.read_bytes()).hexdigest()
                        with self.assertRaisesRegex(ValueError, error):
                            _stage_archive(linked / file.name, root, expected)
                    file.unlink()
                    saved.rename(file)
                    check(digest)
                    check_retrieval(linked, digest)
