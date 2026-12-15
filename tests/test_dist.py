"""Small metadata controls in addition to the archive and installation checks."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.check_dist import (
    ARCHIVES, INFO, MODULES, NAME, SCHEMA, VERSION, validate_wheel, verify_manifest,
)


class DistributionChecks(unittest.TestCase):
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
        # No files should be opened when the pin or the payload comparison fails.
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

    def test_detached_cli_checks_pinned_identity_and_regular_files(self):
        script = Path(__file__).resolve().parents[1] / "tools/check_dist.py"
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            path = stage / "manifest.json"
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

            def check(error=None):
                data = json.dumps({"schema": SCHEMA, "artifacts": rows}).encode()
                path.write_bytes(data)
                result = subprocess.run(
                    [sys.executable, "-I", "-S", script, "--verify-manifest", path,
                     "--expected-sha256", hashlib.sha256(data).hexdigest()],
                    cwd=stage, capture_output=True, text=True, timeout=10,
                )
                if error is None:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("Verified wheel and sdist digests", result.stdout)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, result.stderr)

            check()
            for field in ("name", "version"):
                for row in rows:
                    row["metadata"][field] += ".changed"
                check("unexpected package name or version")
                for row in rows:
                    row["metadata"][field] = row["metadata"][field].removesuffix(".changed")
            for row in rows:
                del row["module_sha256"]["metric.py"]
            check("unexpected module inventory")
            for row in rows:
                row["module_sha256"]["metric.py"] = "a" * 64
            archive = stage / ARCHIVES[0]
            saved = archive.rename(stage / "saved")
            archive.symlink_to(saved)
            check("expected a regular archive")
            archive.unlink()
            os.mkfifo(archive)
            check("expected a regular archive")
            archive.unlink()
            saved.rename(archive)
            check()
