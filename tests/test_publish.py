"""Exercise promotion offline with both archive formats and the checked-out modules."""

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import unittest
import zipfile
from email.message import Message
from pathlib import Path

from scripts.publish import (
    require_optional_metrics,
    STAGING_WORKFLOW,
    expected_staging_artifact_name,
    verify_pair,
    verify_staging_provenance,
)
from scripts.stage import check_stage
from tools import check_dist as dist
from metrics_requirement_cases import ACCEPTED, REJECTED


def digest(data):
    return hashlib.sha256(data).hexdigest()


COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dist.ROOT, text=True).strip()


def candidate(
    *, private=None, commit=COMMIT, corrupt=None, extra=False, changed_module=False, wrong_lock=False,
    unconditional_metrics=None, missing_extra=None, archive_version=None, unsafe_torch=None,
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
                f"Requires-Dist: torch>=2.4.0 ; python_full_version < '3.15'\n"
                f"Requires-Dist: torch>=2.15 ; python_full_version >= '3.15'\n"
                f"Requires-Dist: {metrics_req}\n"
            ).encode()
            if name == unsafe_torch:
                fields = fields.replace(b"torch>=2.15", b"torch>=2.14.1")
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
        self.assertEqual(dist.VERSION, "0.9.10")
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
            *[({"unsafe_torch": name}, "invalid release requirements") for name in dist.ARCHIVES],
            *[({"missing_extra": name}, "invalid release requirements") for name in dist.ARCHIVES],
            *[
                ({"archive_version": (name, wrong)}, "invalid release metadata")
                for name in dist.ARCHIVES
                for wrong in ("0.9.8", "0.9.9", "0.9.11")
            ],
        ]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, reason):
                changed, changed_pin, _ = candidate(**change)
                verify_pair(changed, changed_pin, COMMIT)
        self.assertEqual(verify_pair(bundle, pin, COMMIT), hashes)

    def test_shared_metrics_requirement_cases(self):
        def fields(requirement):
            message = Message()
            message["Provides-Extra"] = "metrics"
            for line in (
                "torch>=2.4.0 ; python_full_version < '3.15'",
                "torch>=2.15 ; python_full_version >= '3.15'",
                requirement,
            ):
                message["Requires-Dist"] = line
            return message

        for line in ACCEPTED:
            with self.subTest(accepted=line):
                require_optional_metrics(fields(line), "archive")
        for line in REJECTED:
            with self.subTest(rejected=line), self.assertRaisesRegex(ValueError, "invalid release requirements"):
                require_optional_metrics(fields(line), "archive")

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
        self.assertIn('test "$code" = 200', served)
        self.assertIn("jq -e '.urls | length == 2' index.json", served)

    def run_served(self, answers, *, changed_wheel=False):
        """Run the served script against a fake PyPI. Repeat the last answer once the rest are used."""
        workflow = (dist.ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
        served = workflow.partition("\n  served:\n")[2]
        script = textwrap.dedent(served.partition("        run: |\n")[2])
        files = {name: f"bytes of {name}".encode() for name in dist.ARCHIVES}
        index = {"urls": [
            {"filename": name, "digests": {"sha256": digest(data)}, "yanked": False,
             "url": f"https://files.pythonhosted.org/{name}"}
            for name, data in files.items()
        ]}
        sdist, wheel = (next(n for n in files if n.endswith(end)) for end in (".tar.gz", ".whl"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "answers").write_text("\n".join(answers) + "\n")
            (root / "full.json").write_text(json.dumps(index))
            (root / "partial.json").write_text(json.dumps({"urls": index["urls"][:1]}))
            for name, data in files.items():
                (root / f"served-{name}").write_bytes(
                    b"changed" if changed_wheel and name == wheel else data
                )
            (root / "bin").mkdir()
            stubs = {
                "curl": '''
                    [[ " $* " == *" --max-time "* ]] || { echo "curl has no time limit" >&2; exit 99; }
                    while (( $# )); do
                      case "$1" in
                        -o) out=$2; shift ;;
                        https://*) url=$1 ;;
                      esac
                      shift
                    done
                    if [[ "$url" == https://files.pythonhosted.org/* ]]; then
                      cp "served-${url##*/}" "$out"; exit
                    fi
                    answer=$(head -n 1 answers)
                    if (( $(wc -l < answers) > 1 )); then
                      tail -n +2 answers > rest; mv rest answers
                    fi
                    case "$answer" in
                      timeout) printf 000; exit 28 ;;
                      full|partial) cp "$answer.json" "$out"; printf 200 ;;
                      *) echo '<html>' > "$out"; printf '%s' "$answer" ;;
                    esac
                ''',
                "sleep": 'echo "$1" >> sleeps',
            }
            for name, body in stubs.items():
                stub = root / "bin" / name
                stub.write_text("#!/usr/bin/env bash\n" + textwrap.dedent(body))
                stub.chmod(0o755)
            (root / "sleeps").touch()
            # GitHub runs `shell: bash` steps with these options.
            result = subprocess.run(
                ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
                cwd=root, capture_output=True, text=True, timeout=60,
                env={"PATH": f"{root / 'bin'}{os.pathsep}{os.environ['PATH']}",
                     "SDIST": digest(files[sdist]), "WHEEL": digest(files[wheel])},
            )
            sleeps = [int(value) for value in (root / "sleeps").read_text().split()]
        return result, sleeps

    @unittest.skipUnless(sys.platform == "linux", "the publishing script needs GNU sha256sum")
    def test_served_check_retries_temporary_errors_and_rejects_wrong_results(self):
        workflow = (dist.ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
        delays = [int(v) for v in re.search(r"delays=\(([^)]+)\)", workflow).group(1).split()][:-1]
        for answers in (["full"], ["503", "full"], ["timeout", "404", "502", "partial", "full"]):
            with self.subTest(answers=answers):
                result, sleeps = self.run_served(answers)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(sleeps, delays[: len(answers) - 1])
        # An outage, a missing release or a missing file outlasts the window and fails.
        for answer in ("503", "404", "timeout", "partial"):
            with self.subTest(answer=answer):
                result, sleeps = self.run_served([answer])
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(sleeps, delays)
        # Any other status fails at once, and changed bytes are never accepted.
        result, sleeps = self.run_served(["403", "full"])
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(sleeps, [])
        self.assertNotEqual(self.run_served(["full"], changed_wheel=True)[0].returncode, 0)

    def test_staging_provenance_binds_workflow_path_run_attempt_and_artifact_name(self):
        repo = "turian/torchzimtohrli"
        artifact_id = 4242
        run_id = 98765
        run_attempt = 2
        artifact_name = expected_staging_artifact_name(run_attempt)
        self.assertEqual(artifact_name, f"{dist.NAME}-{dist.VERSION}-{run_attempt}")

        artifact = {
            "id": artifact_id,
            "name": artifact_name,
            "expired": False,
            "workflow_run": {
                "id": run_id,
                "repository_id": 101,
                "head_repository_id": 101,
                "head_branch": "main",
                "head_sha": COMMIT,
            },
        }
        run = {
            "id": run_id,
            "path": STAGING_WORKFLOW,
            "run_attempt": run_attempt,
            "repository": {"id": 101, "full_name": repo},
            "head_repository": {"id": 101, "full_name": repo},
            "head_sha": COMMIT,
            "head_branch": "main",
            "event": "workflow_dispatch",
            "status": "completed",
            "conclusion": "success",
        }
        attempt_run = dict(run)

        verified = verify_staging_provenance(
            artifact, run, attempt_run, repository=repo, commit=COMMIT, artifact_id=str(artifact_id)
        )
        self.assertEqual(
            verified,
            {
                "artifact_id": artifact_id,
                "artifact_name": artifact_name,
                "run_id": run_id,
                "run_attempt": run_attempt,
                "workflow_path": STAGING_WORKFLOW,
            },
        )

        # Planted negative controls: wrong workflow path, mismatched run_attempt, wrong artifact name,
        # and other staging provenance tampering.
        negative_cases = [
            ("wrong run workflow path", artifact, run | {"path": ".github/workflows/ci.yml"}, attempt_run, "workflow path"),
            ("wrong attempt workflow path", artifact, run, attempt_run | {"path": ".github/workflows/ci.yml"}, "workflow path"),
            ("mismatched attempt_run run_attempt", artifact, run, attempt_run | {"run_attempt": 1}, "run_attempt mismatch"),
            ("stale attempt-1 artifact name for attempt-2 run", artifact | {"name": expected_staging_artifact_name(1)}, run, attempt_run, "artifact name"),
            ("wrong version artifact name", artifact | {"name": f"{dist.NAME}-0.9.7-{run_attempt}"}, run, attempt_run, "artifact name"),
            ("unrelated artifact name", artifact | {"name": "qualified-assets"}, run, attempt_run, "artifact name"),
            ("missing attempt suffix in artifact name", artifact | {"name": f"{dist.NAME}-{dist.VERSION}"}, run, attempt_run, "artifact name"),
            ("boolean run_attempt", artifact, run | {"run_attempt": True}, attempt_run, "invalid run_attempt"),
            ("zero run_attempt", artifact, run | {"run_attempt": 0}, attempt_run, "invalid run_attempt"),
            ("failed attempt conclusion", artifact, run, attempt_run | {"conclusion": "failure"}, "did not succeed"),
            ("push event instead of workflow_dispatch", artifact, run | {"event": "push"}, attempt_run | {"event": "push"}, "did not succeed"),
            ("expired artifact", artifact | {"expired": True}, run, attempt_run, "expired"),
            ("mismatched artifact ID", artifact | {"id": artifact_id + 1}, run, attempt_run, "artifact ID"),
            ("wrong repository", artifact, run | {"repository": {"id": 101, "full_name": "other/repo"}}, attempt_run, "repository"),
            ("wrong head_repository", artifact, run | {"head_repository": {"id": 101, "full_name": "other/repo"}}, attempt_run, "repository"),
            ("wrong repository_id on artifact", artifact | {"workflow_run": artifact["workflow_run"] | {"repository_id": 202}}, run, attempt_run, "repository ID"),
            ("mismatched run ID", artifact, run | {"id": run_id + 1}, attempt_run | {"id": run_id + 1}, "ID differs"),
        ]
        for label, bad_art, bad_run, bad_attempt, reason in negative_cases:
            with self.subTest(case=label), self.assertRaisesRegex(ValueError, reason):
                verify_staging_provenance(
                    bad_art, bad_run, bad_attempt, repository=repo, commit=COMMIT, artifact_id=str(artifact_id)
                )

    def test_release_workflows_name_only_this_version(self):
        for name in ("publish.yml", "stage.yml"):
            text = (dist.ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
            # A comment such as "# v7.0.1" gives the version of an action.
            versions = re.findall(rf"(?:(?<!# )\bv|{dist.NAME}[-/ ])(\d+\.\d+\.\d+)", text)
            with self.subTest(workflow=name):
                self.assertEqual(set(versions), {dist.VERSION})

    def test_publish_workflow_preflight_binds_stage_workflow_attempt_and_artifact_name(self):
        publish_wf = (dist.ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
        stage_wf = (dist.ROOT / ".github/workflows/stage.yml").read_text(encoding="utf-8")
        self.assertIn(f"name: {dist.NAME}-{dist.VERSION}-${{{{ github.run_attempt }}}}", stage_wf)

        preflight, sep, _ = publish_wf.partition("\n  publish:\n")
        self.assertTrue(sep, "missing publish job in publish.yml")
        self.assertIn('.path == ".github/workflows/stage.yml"', preflight)
        self.assertIn('.event == "workflow_dispatch"', preflight)
        self.assertIn("/actions/runs/$run/attempts/$attempt", preflight)
        self.assertIn(f'--arg expected "{dist.NAME}-{dist.VERSION}-$attempt"', preflight)
        self.assertIn('.name == $expected', preflight)
        self.assertIn('"$RUNNER_TEMP/artifact.json"', preflight)
        self.assertIn('"$RUNNER_TEMP/run.json"', preflight)
        self.assertIn('"$RUNNER_TEMP/attempt.json"', preflight)
        self.assertIn("python -m scripts.publish", preflight)
