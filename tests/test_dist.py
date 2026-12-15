"""Small metadata controls in addition to the archive and installation checks."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools.check_dist import ARCHIVES, INFO, SCHEMA, validate_wheel, verify_manifest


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
