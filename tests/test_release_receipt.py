"""Controls for the logged manifest, archive pair and main-commit binding."""

import hashlib
import json
import unittest

from scripts import release


class ReleaseReceiptTest(unittest.TestCase):
    ref = "c" * 40
    python = "3.13.18"

    def manifest(self):
        return {
            "schema": "torchzimtohrli-distributions-v1", "commit": self.ref,
            "build": {"python": self.python},
            "artifacts": [{"filename": name, "sha256": "a" * 64,
                           "installed_tests": {"test_api": 1, "test_metric": 1, "test_wav": 1}}
                          for name in sorted(release.FILES)],
        }

    def log(self, manifest):
        raw = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        digest = hashlib.sha256(raw.encode()).hexdigest()
        return b"".join(b"2026-12-15T00:00:00Z " + line.encode() + b"\n"
                        for line in (digest + "  manifest.json\n" + raw).splitlines())

    def test_manifest(self):
        log = self.log(self.manifest())
        result = release.check_manifest(log, self.ref, self.python)
        self.assertEqual(set(result["archives"]), release.FILES)
        with self.assertRaisesRegex(ValueError, "digest differs"):
            release.check_manifest(log.replace(b'"test_api": 1', b'"test_api": 0'), self.ref, self.python)
        with self.assertRaisesRegex(ValueError, "commit or interpreter"):
            release.check_manifest(log, "d" * 40, self.python)

    def test_omitted_distribution_and_skipped_tests(self):
        manifest = self.manifest()
        with self.assertRaisesRegex(ValueError, "wheel and sdist"):
            release.check_manifest(self.log(dict(manifest, artifacts=manifest["artifacts"][:1])), self.ref, self.python)
        manifest["artifacts"][0]["installed_tests"]["test_api"] = 0
        with self.assertRaisesRegex(ValueError, "missing installed tests"):
            release.check_manifest(self.log(manifest), self.ref, self.python)

    def test_run_binding_and_incomplete_matrix(self):
        from unittest.mock import patch

        run = {"head_sha": self.ref, "head_branch": "main", "event": "push",
               "path": ".github/workflows/ci.yml", "id": 42, "run_attempt": 1,
               "repository": {"full_name": release.REPO}, "head_repository": {"full_name": release.REPO},
               "html_url": "https://example.test/runs/42", "status": "completed", "conclusion": "success"}
        with self.assertRaisesRegex(ValueError, "requested commit"):
            release.check_run(run, "0" * 40)
        with patch.object(release, "github", return_value=b'{"total_count": 0, "jobs": []}'):
            with self.assertRaisesRegex(ValueError, "job matrix"):
                release.check_run(run, self.ref)
