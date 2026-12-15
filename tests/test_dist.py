"""Small metadata controls in addition to the archive and installation checks."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.check_dist import (
    ARCHIVES, INFO, MODULES, NAME, SCHEMA, VERSION,
    _change_tie, _stage_archive, check_retrieval, validate_wheel, verify_manifest,
)


class DistributionChecks(unittest.TestCase):
    def test_distribution_inventory_matches_runtime_modules(self):
        package = Path(__file__).resolve().parents[1] / "src" / NAME
        self.assertEqual({path.stem for path in package.glob("*.py")}, MODULES)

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
        script = Path(__file__).resolve().parents[1] / "tools/check_dist.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / "stage"
            stage.mkdir()
            path = stage / "manifest.json"
            linked = root / "linked"
            linked.symlink_to(stage, target_is_directory=True)
            rows = []
            for name in ARCHIVES:
                payload = name.encode()
                (stage / name).write_bytes(payload)
                rows.append({
                    "filename": name,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "metadata": {"name": NAME, "version": VERSION},
                    "module_sha256": {f"{module}.py": "a" * 64 for module in MODULES},
                })

            def write_manifest():
                data = json.dumps({"schema": SCHEMA, "artifacts": rows}).encode()
                path.write_bytes(data)
                return hashlib.sha256(data).hexdigest()

            def check(digest, error=None):
                result = subprocess.run(
                    [sys.executable, "-I", "-S", script, "--verify-manifest", linked / path.name,
                     "--expected-sha256", digest],
                    cwd=stage, capture_output=True, text=True, timeout=10,
                )
                if error is None:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("Verified wheel and sdist digests", result.stdout)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, result.stderr)

            check(write_manifest())
            for field in ("name", "version"):
                for row in rows:
                    row["metadata"][field] += ".changed"
                check(write_manifest(), "unexpected package name or version")
                for row in rows:
                    row["metadata"][field] = row["metadata"][field].removesuffix(".changed")
            for row in rows:
                del row["module_sha256"]["metric.py"]
            check(write_manifest(), "unexpected module inventory")
            for row in rows:
                row["module_sha256"]["metric.py"] = "a" * 64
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
