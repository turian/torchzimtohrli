"""Inspect the retained trio without installing it or importing the package."""

import hashlib
import json
import os
import re
import tempfile
import tomllib
import zipfile
from email.parser import BytesHeaderParser
from pathlib import Path

from tools import check_dist as dist


STAGING_WORKFLOW = ".github/workflows/stage.yml"
_TORCH_REQ = re.compile(r"""torch\s*>=\s*2\.4\.0\s*;\s*python_full_version\s*<\s*(['"])3\.15\1""")
_TORCH_315_REQ = re.compile(r"""torch\s*>=\s*2\.15\s*;\s*python_full_version\s*>=\s*(['"])3\.15\1""")
_METRICS_REQ = re.compile(
    r"""torchmetrics\s*>=\s*1\.9\s*;\s*(?:extra\s*==\s*['"]metrics['"]|\(\s*extra\s*==\s*['"]metrics['"]\s*\))"""
)


def _positive_int(value, label):
    if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*", value):
        return int(value)
    if type(value) is int and value >= 1:
        return value
    raise ValueError(f"invalid {label}: {value!r}")


def expected_staging_artifact_name(run_attempt):
    attempt = _positive_int(run_attempt, "run_attempt")
    return f"{dist.NAME}-{dist.VERSION}-{attempt}"


def verify_staging_provenance(artifact, run, attempt_run, *, repository, commit, artifact_id):
    """Bind the staged artifact to stage.yml, its exact run_attempt, and expected name."""
    expected_id = _positive_int(artifact_id, "artifact_id")
    if not isinstance(artifact, dict):
        raise ValueError("staging artifact metadata must be a mapping")
    if type(artifact.get("id")) is not int or artifact["id"] != expected_id:
        raise ValueError("staging artifact ID mismatch")
    if artifact.get("expired") is not False:
        raise ValueError("staging artifact is expired")
    wf_run = artifact.get("workflow_run")
    if not isinstance(wf_run, dict):
        raise ValueError("staging artifact missing workflow_run provenance")
    run_id = _positive_int(wf_run.get("id"), "workflow_run.id")
    if wf_run.get("head_sha") != commit or wf_run.get("head_branch") != "main":
        raise ValueError("staging artifact commit or branch differs")

    if not isinstance(run, dict) or not isinstance(attempt_run, dict):
        raise ValueError("staging run and attempt metadata must be mappings")
    run_attempt = _positive_int(run.get("run_attempt"), "run_attempt")

    for label, entry in (("run", run), ("attempt", attempt_run)):
        if type(entry.get("id")) is not int or entry["id"] != run_id:
            raise ValueError(f"staging {label} ID differs from artifact workflow_run")
        if entry.get("path") != STAGING_WORKFLOW:
            raise ValueError(f"staging {label} workflow path must be {STAGING_WORKFLOW}")
        if type(entry.get("run_attempt")) is not int or entry["run_attempt"] != run_attempt:
            raise ValueError(f"staging {label} run_attempt mismatch")
        repo_info = entry.get("repository")
        head_repo_info = entry.get("head_repository")
        if (
            not isinstance(repo_info, dict)
            or not isinstance(head_repo_info, dict)
            or repo_info.get("full_name") != repository
            or head_repo_info.get("full_name") != repository
        ):
            raise ValueError(f"staging {label} repository differs")
        if (
            entry.get("head_sha") != commit
            or entry.get("head_branch") != "main"
            or entry.get("event") != "workflow_dispatch"
            or entry.get("status") != "completed"
            or entry.get("conclusion") != "success"
        ):
            raise ValueError(f"staging {label} did not succeed on workflow_dispatch for main")

    if (
        "repository_id" in wf_run
        and "id" in run["repository"]
        and wf_run["repository_id"] != run["repository"]["id"]
    ) or (
        "head_repository_id" in wf_run
        and "id" in run["head_repository"]
        and wf_run["head_repository_id"] != run["head_repository"]["id"]
    ):
        raise ValueError("staging artifact repository ID differs from run")

    expected_name = expected_staging_artifact_name(run_attempt)
    if artifact.get("name") != expected_name:
        raise ValueError(
            f"staging artifact name {artifact.get('name')!r} does not match expected {expected_name!r}"
        )
    return {
        "artifact_id": expected_id,
        "artifact_name": expected_name,
        "run_id": run_id,
        "run_attempt": run_attempt,
        "workflow_path": STAGING_WORKFLOW,
    }


def require_public(classifiers):
    if any(re.match(r"\s*private\s*::", value, re.I) for value in classifiers):
        raise ValueError("private distribution classifier")


def require_optional_metrics(fields, name):
    reqs = [value.strip() for value in fields.get_all("Requires-Dist", [])]
    if (
        fields.get_all("Provides-Extra", []) != ["metrics"]
        or len(reqs) != 3
        or not any(_TORCH_REQ.fullmatch(r) for r in reqs)
        or not any(_TORCH_315_REQ.fullmatch(r) for r in reqs)
        or not any(_METRICS_REQ.fullmatch(r) for r in reqs)
    ):
        raise ValueError(f"invalid release requirements in {name}")


def check_project(commit):
    project = tomllib.loads(dist._reviewed_blob(commit, "pyproject.toml").decode())["project"]
    require_public(project.get("classifiers", []))


def verify_directory(root, pin, commit):
    manifest = dist.verify_manifest(root / "manifest.json", pin)
    if manifest["commit"] != commit or manifest["uv_lock_sha256"] != hashlib.sha256(
        dist._reviewed_blob(commit, "uv.lock")
    ).hexdigest():
        raise ValueError("manifest source or lock differs from release")
    dist._check_reviewed_modules(commit, manifest["artifacts"])
    for name in dist.ARCHIVES:
        wheel = name.endswith(".whl")
        files = dist._archive_files((root / name).read_bytes(), wheel=wheel)
        key = f"{dist.INFO}/METADATA" if wheel else "PKG-INFO"
        fields = BytesHeaderParser().parsebytes(files[key])
        if fields.defects or fields.get_all("Name") != [dist.NAME] or fields.get_all("Version") != [dist.VERSION]:
            raise ValueError(f"invalid release metadata in {name}")
        require_public(fields.get_all("Classifier", []))
        require_optional_metrics(fields, name)
    return tuple(row["sha256"] for row in manifest["artifacts"])


def verify_pair(bundle, pin, commit):
    names = ("manifest.json", *dist.ARCHIVES)
    with tempfile.TemporaryDirectory() as directory, zipfile.ZipFile(bundle) as archive:
        if sorted(archive.namelist()) != sorted(names):
            raise ValueError("expected only the retained manifest, sdist and wheel")
        root = Path(directory)
        for name in names:
            (root / name).write_bytes(archive.read(name))
        return verify_directory(root, pin, commit)


if __name__ == "__main__":
    commit = os.environ["GITHUB_SHA"]
    pin = os.environ["MANIFEST_SHA256"]
    temp = Path(os.environ["RUNNER_TEMP"])
    provenance = verify_staging_provenance(
        json.loads((temp / "artifact.json").read_text(encoding="utf-8")),
        json.loads((temp / "run.json").read_text(encoding="utf-8")),
        json.loads((temp / "attempt.json").read_text(encoding="utf-8")),
        repository=os.environ["GITHUB_REPOSITORY"],
        commit=commit,
        artifact_id=os.environ["ARTIFACT_ID"],
    )
    check_project(commit)
    sdist, wheel = verify_pair(temp / "pair.zip", pin, commit)
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"sdist={sdist}\nwheel={wheel}", file=output)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
        print(
            f"Review artifact {provenance['artifact_id']} (`{provenance['artifact_name']}`, "
            f"run {provenance['run_id']} attempt {provenance['run_attempt']} of "
            f"`{provenance['workflow_path']}`) at `{commit}` before approval.",
            file=summary,
        )
        print(f"\n- Manifest `{pin}`\n- Sdist `{sdist}`\n- Wheel `{wheel}`", file=summary)
