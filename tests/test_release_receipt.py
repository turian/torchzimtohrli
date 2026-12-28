"""Controls for the logged manifest, archive pair and main-commit binding."""

import hashlib
import json
import unittest
from pathlib import Path

from scripts import release


class ReleaseReceiptTest(unittest.TestCase):
    ref = "c" * 40
    python = "3.13.18"
    lock_bytes = b'[[package]]\nname = "torchmetrics"\nversion = "1.9.0"\n'
    lock = hashlib.sha256(lock_bytes).hexdigest()

    def manifest(self):
        return {
            "schema": "torchzimtohrli-distributions-v1", "commit": self.ref,
            "build": {"python": self.python}, "uv_lock_sha256": self.lock,
            "artifacts": [{"filename": name, "sha256": "a" * 64, "module_sha256": {"metric.py": "e" * 64},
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
        result = release.check_manifest(log, self.ref, self.python, expected_lock_sha256=self.lock)
        self.assertEqual(set(result["archives"]), release.FILES)
        with self.assertRaisesRegex(ValueError, "digest differs"):
            changed = log.replace(b'"test_api": 1', b'"test_api": 0')
            release.check_manifest(changed, self.ref, self.python, expected_lock_sha256=self.lock)
        with self.assertRaisesRegex(ValueError, "commit or interpreter"):
            release.check_manifest(log, "d" * 40, self.python, expected_lock_sha256=self.lock)

    def test_compatibility_receipt(self):
        log = self.log(self.manifest())
        receipt = release.check_manifest(log, self.ref, self.python, expected_lock_sha256=self.lock)
        row = {"commit": self.ref, "python": self.python, "torch": "2.15.0+cpu",
               "manifest_sha256": log.split()[1].decode(), "wheel_sha256": "a" * 64,
               "installed_tests": {"test_api": 1, "test_metric": 1, "test_wav": 1},
               "torchmetrics": "1.9.0", "module_count": 1}

        def check(*rows):
            data = "".join(f"2026-12-15T00:00:00Z INSTALLED_WHEEL {json.dumps(r)}\n" for r in rows)
            return release.check_compatibility(data.encode(), self.ref, receipt, self.lock_bytes)

        self.assertEqual(check(row), row)
        for rows in ((), (row, row)):
            with self.assertRaisesRegex(ValueError, "exactly one"):
                check(*rows)
        for key, wrong in {"commit": "d" * 40, "python": "3.12.16", "torch": "2.14.1+cpu",
                           "manifest_sha256": "b" * 64, "wheel_sha256": "b" * 64,
                           "installed_tests": {}, "torchmetrics": "1.8.2", "module_count": 2}.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check(row | {key: wrong})

    def test_omitted_distribution_and_skipped_tests(self):
        manifest = self.manifest()
        with self.assertRaisesRegex(ValueError, "wheel and sdist"):
            log = self.log(dict(manifest, artifacts=manifest["artifacts"][:1]))
            release.check_manifest(log, self.ref, self.python, expected_lock_sha256=self.lock)
        manifest["artifacts"][0]["installed_tests"]["test_api"] = 0
        with self.assertRaisesRegex(ValueError, "missing installed tests"):
            release.check_manifest(self.log(manifest), self.ref, self.python, expected_lock_sha256=self.lock)

    def test_required_steps_match_the_checked_in_workflow(self):
        path = Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
        # Use the workflow's literal step labels so an unhandled rename fails in CI.
        # Read both jobs as one, so the step that stages Python counts once.
        labels = dict.fromkeys(line.strip().removeprefix("- name: ") for line in path.read_text().splitlines()
                               if line.strip().startswith("- name: "))
        steps = [{"name": name, "number": number, "conclusion": "success"} for number, name in enumerate(labels, 1)]
        job = {"name": "CPU compatibility", "conclusion": "success", "steps": steps}
        required_by_job = release.workflow_required_steps(path.read_text())
        required = tuple(dict.fromkeys(required_by_job[job["name"]] + required_by_job["Installed package"]))

        def check(entries):
            return release.installation_log(job | {"steps": entries}, required_steps=required)

        install, = (s for s in steps if s["name"] in release.INSTALL)
        expected = f"CPU compatibility/{install['number']}_{install['name']}.txt"
        self.assertEqual(check(steps), expected)

        controls, = (s for s in steps if s["name"] in release.CPU_CONTROLS)
        others = [s for s in steps if s is not controls]
        old = controls | {"name": "Record the two public 31-sample CPU controls"}
        for changed in (others, others + [old], steps + [old], steps + [install]):
            with self.assertRaisesRegex(ValueError, "exactly one step"):
                check(changed)
        for status in ("skipped", "failure"):
            with self.assertRaisesRegex(ValueError, "did not pass"):
                check(others + [controls | {"conclusion": status}])
        self.assertEqual(check(steps), expected)

    def test_historical_installation_step_name(self):
        old = "Check both clean installations without networking"
        required = (release.BUILD, old)
        job = {"name": "CPU compatibility", "conclusion": "success",
               "steps": [{"name": name, "number": number, "conclusion": "success"}
                         for number, name in enumerate(required, 1)]}
        entry = release.installation_log(job, required_steps=required)
        self.assertEqual(entry, f"CPU compatibility/2_{old}.txt")
        self.assertFalse(entry.endswith(f"_{release.TIE_INSTALL}.txt"))

    def test_malformed_commit_and_missing_git_object(self):
        import io
        from contextlib import redirect_stderr
        from unittest.mock import patch

        for ref in ("C" * 40, "c" * 39, "main"):
            with patch("sys.argv", ["release.py", "--ref", ref]), redirect_stderr(io.StringIO()) as error:
                with self.assertRaises(SystemExit):
                    release.main()
            self.assertIn("full lowercase commit SHA", error.getvalue())
        # A passing run at an absent commit, so check_run reaches the real Git read.
        absent = "0" * 40
        run = {"head_sha": absent, "head_branch": "main", "event": "push",
               "path": ".github/workflows/ci.yml", "id": 42, "run_attempt": 1,
               "repository": {"full_name": release.REPO}, "head_repository": {"full_name": release.REPO},
               "html_url": "https://example.test/runs/42", "status": "completed", "conclusion": "success"}
        jobs = {"total_count": len(release.PYTHONS), "jobs": [{"name": name} for name in release.PYTHONS]}
        replies = [json.dumps(reply).encode() for reply in (run, jobs)]
        with patch("sys.argv", ["release.py", "--ref", absent, "--run", "42"]), \
                patch.object(release, "github", side_effect=replies), \
                redirect_stderr(io.StringIO()) as error:
            self.assertEqual(release.main(), 2)
        self.assertIn("BLOCKED", error.getvalue())
        self.assertIn(f"{absent}:uv.lock", error.getvalue())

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
