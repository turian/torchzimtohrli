"""Exercise promotion offline with both archive formats and the checked-out modules."""

import hashlib
import io
import json
import re
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.publish import verify_pair
from scripts.stage import check_stage
from tools import check_dist as dist


def digest(data):
    return hashlib.sha256(data).hexdigest()


COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dist.ROOT, text=True).strip()


def candidate(
    *, private=None, commit=COMMIT, corrupt=None, extra=False, changed_module=False, wrong_lock=False,
    unconditional_metrics=None, missing_extra=None, archive_version=None,
):
    modules = {f"{m}.py": (dist.ROOT / "src" / dist.NAME / f"{m}.py").read_bytes() for m in dist.MODULES}
    if changed_module:
        modules["metric.py"] += b"\n# changed\n"
    metadata = {"name": dist.NAME, "version": dist.VERSION}
    rows = []
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w") as outer:
        for name in dist.ARCHIVES:
            metrics_req = (
                "torchmetrics>=1.9" if name == unconditional_metrics
                else "torchmetrics>=1.9 ; extra == 'metrics'"
            )
            extras_line = "" if name == missing_extra else "Provides-Extra: metrics\n"
            version = (
                archive_version[1]
                if archive_version is not None and name == archive_version[0]
                else dist.VERSION
            )
            fields = (
                f"Name: {dist.NAME}\nVersion: {version}\n"
                f"{extras_line}"
                f"Requires-Dist: torch>=2.4.0\n"
                f"Requires-Dist: {metrics_req}\n"
            ).encode()
            if name == private:
                fields += b"Classifier: Private :: Do Not Upload\n"
            data = io.BytesIO()
            if name.endswith(".whl"):
                with zipfile.ZipFile(data, "w") as wheel:
                    wheel.writestr(f"{dist.INFO}/METADATA", fields)
                    for path, content in modules.items():
                        wheel.writestr(f"{dist.NAME}/{path}", content)
            else:
                files = {f"src/{dist.NAME}/{path}": content for path, content in modules.items()}
                files["PKG-INFO"] = fields
                with tarfile.open(fileobj=data, mode="w:gz") as source:
                    for path, content in files.items():
                        member = tarfile.TarInfo(f"{dist.PREFIX}/{path}")
                        member.size = len(content)
                        source.addfile(member, io.BytesIO(content))
            rows.append(dict(filename=name, sha256=digest(data.getvalue()), metadata=metadata,
                             module_sha256={k: digest(v) for k, v in modules.items()}))
            outer.writestr(name, b"changed" if name == corrupt else data.getvalue())
        manifest = json.dumps({
            "schema": dist.SCHEMA, "commit": commit, "artifacts": rows,
            "uv_lock_sha256": "0" * 64 if wrong_lock else digest((dist.ROOT / "uv.lock").read_bytes()),
        }).encode()
        outer.writestr("manifest.json", manifest)
        if extra:
            outer.writestr("extra.whl", b"")
    return bundle, digest(manifest), tuple(row["sha256"] for row in rows)


class Promotion(unittest.TestCase):
    def test_stage_originals_for_preflight(self):
        bundle, pin, hashes = candidate()
        with tempfile.TemporaryDirectory() as directory, zipfile.ZipFile(bundle) as originals:
            root = Path(directory)
            originals.extractall(root)
            self.assertEqual(check_stage(root, pin, COMMIT), hashes)
            handoff = io.BytesIO()
            with zipfile.ZipFile(handoff, "w") as artifact:
                for path in root.iterdir():
                    self.assertEqual(path.read_bytes(), originals.read(path.name))
                    artifact.write(path, path.name)
            self.assertEqual(verify_pair(handoff, pin, COMMIT), hashes)

            with self.assertRaisesRegex(ValueError, "checkout differs"):
                check_stage(root, pin, "0" * 40)
            with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
                check_stage(root, "0" * 64, COMMIT)
            for name in dist.ARCHIVES:
                (root / name).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "archive SHA-256"):
                    check_stage(root, pin, COMMIT)
                (root / name).write_bytes(originals.read(name))
            (root / "private.log").touch()
            with self.assertRaisesRegex(ValueError, "expected only"):
                check_stage(root, pin, COMMIT)

    def test_only_the_reviewed_pair(self):
        self.assertEqual(dist.VERSION, "0.9.3")
        bundle, pin, hashes = candidate()
        self.assertEqual(verify_pair(bundle, pin, COMMIT), hashes)
        with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
            verify_pair(bundle, "0" * 64, COMMIT)
        for change, reason in [
            ({"commit": "0" * 40}, "manifest source"),
            ({"wrong_lock": True}, "lock differs"),
            ({"changed_module": True}, "differs from reviewed source"),
            ({"extra": True}, "expected only"),
            *[({"corrupt": name}, "archive SHA-256") for name in dist.ARCHIVES],
            *[({"private": name}, "private distribution") for name in dist.ARCHIVES],
            *[({"unconditional_metrics": name}, "invalid release requirements") for name in dist.ARCHIVES],
            *[({"missing_extra": name}, "invalid release requirements") for name in dist.ARCHIVES],
            *[
                ({"archive_version": (name, wrong)}, "invalid release metadata")
                for name in dist.ARCHIVES
                for wrong in ("0.9.2", "0.9.4")
            ],
        ]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, reason):
                changed, changed_pin, _ = candidate(**change)
                verify_pair(changed, changed_pin, COMMIT)
        self.assertEqual(verify_pair(bundle, pin, COMMIT), hashes)

    def test_served_retry_window_exceeds_fastly_negative_cache(self):
        workflow = (dist.ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
        _, sep, served = workflow.partition("\n  served:\n")
        self.assertTrue(sep, "missing served job in publish.yml")
        match = re.search(r"delays=\(([^)]+)\)", served)
        self.assertIsNotNone(match, "missing stepped backoff delays array in served job")
        delays = [int(value) for value in match.group(1).split()]
        self.assertGreaterEqual(len(delays), 2)
        self.assertEqual(delays[-1], 0, "final served attempt should not sleep afterwards")
        sleeps = delays[:-1]
        self.assertTrue(all(step > 0 for step in sleeps))
        self.assertEqual(sleeps, sorted(sleeps), "backoff delays should be non-decreasing")
        self.assertGreaterEqual(sum(sleeps), 180)
        self.assertIn('elif [[ "$code" != 404 ]]; then exit 1; fi', served)
        self.assertIn('test "$code" = 200', served)
        self.assertIn("jq -e '.urls | length == 2' index.json", served)
