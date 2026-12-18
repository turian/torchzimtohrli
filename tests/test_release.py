"""Bind the offline installation log to the archive manifest for that job."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest

from scripts import release


LOCK = hashlib.sha256(b"reviewed lock").hexdigest()


def installation_log(manifest, lines):
    raw = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    digest = hashlib.sha256(raw.encode()).hexdigest()
    lines = [*lines, digest + "  manifest.json", *raw.splitlines()]
    return "".join(f"2026-12-15T00:00:00Z {line}\n" for line in lines).encode()


@pytest.fixture
def manifest():
    ref = "a" * 40
    python = "3.13.18"
    module = "b" * 64
    sdist, = release.FILES - {release.WHEEL}
    artifacts = [
        {"filename": name, "sha256": hashlib.sha256(name.encode()).hexdigest(),
         "module_sha256": {"_alignment.py": module},
         "installed_tests": {"test_api": 2, "test_metric": 3, "test_wav": 1}}
        for name in (sdist, release.WHEEL)
    ]
    return {
        "schema": "torchzimtohrli-distributions-v1", "commit": ref, "artifacts": artifacts,
        "uv_lock_sha256": LOCK,
        "build": {"python": python, "packages": {"torch": "2.14.1+cpu"}},
    }


def test_manifest_rejects_missing_or_stale_lock_digest(manifest):
    del manifest["uv_lock_sha256"]

    def check(fields):
        # Give each variant a valid detached digest, including the stale lock.
        return release.check_manifest(
            installation_log(manifest | fields, []), manifest["commit"], manifest["build"]["python"],
            expected_lock_sha256=LOCK,
        )

    receipt = check({"uv_lock_sha256": LOCK})
    assert receipt["archives"][release.WHEEL] == manifest["artifacts"][1]["sha256"]
    for fields in ({}, {"uv_lock_sha256": hashlib.sha256(b"other lock").hexdigest()}):
        with pytest.raises(ValueError, match="uv_lock_sha256"):
            check(fields)


def test_manifest_rejects_wrong_version_archive_names(manifest):
    assert release.WHEEL == "torchzimtohrli-0.9.3-py3-none-any.whl"
    assert release.FILES == {
        "torchzimtohrli-0.9.3.tar.gz",
        "torchzimtohrli-0.9.3-py3-none-any.whl",
    }
    ref, python = manifest["commit"], manifest["build"]["python"]
    sdist, wheel = manifest["artifacts"]
    valid_receipt = release.check_manifest(
        installation_log(manifest, []), ref, python, expected_lock_sha256=LOCK
    )
    assert valid_receipt["archives"] == {
        sdist["filename"]: sdist["sha256"],
        wheel["filename"]: wheel["sha256"],
    }
    for wrong in ("0.9.2", "0.9.4"):
        bad_sdist = sdist | {"filename": f"torchzimtohrli-{wrong}.tar.gz"}
        bad_wheel = wheel | {"filename": f"torchzimtohrli-{wrong}-py3-none-any.whl"}
        for bad_artifacts in ([bad_sdist, bad_wheel], [bad_sdist, wheel], [sdist, bad_wheel]):
            log = installation_log(manifest | {"artifacts": bad_artifacts}, [])
            with pytest.raises(ValueError, match="wheel and sdist required"):
                release.check_manifest(log, ref, python, expected_lock_sha256=LOCK)


def test_installed_gradient_binds_the_short_cpu_probe_to_the_wheel(manifest):
    ref, python = manifest["commit"], manifest["build"]["python"]
    sdist, wheel = manifest["artifacts"]
    row = {
        "protocol": "directional-f32-v3", "case": "signs-96", "device": "cpu",
        "commit": ref, "wheel_sha256": wheel["sha256"], "python": python, "torch": "2.14.1+cpu",
        "direction_sha256": "af9e0bca34fb027d42931072f757d030c5adb4db8548e2c66cd2b946b95aa3ff",
        "verdict": "PASS", "directional_verdict": "AGREEMENT",
        "finest": {"h": 2**-11, "projection": 0.00386, "slope": 0.00390625, "budget": 0.0005078125},
        "decrease": 0.000069,
    }

    def check(*rows, required=True):
        log = installation_log(manifest, ["INSTALLED_GRADIENT " + json.dumps(r) for r in rows])
        return release.check_manifest(log, ref, python, expected_lock_sha256=LOCK,
                                      gradient_replay=required)["installed_gradient"]

    assert release.requires_installed_gradient("HEAD")
    assert check(row) == row
    for rows in ((), (row, row)):
        with pytest.raises(ValueError, match="exactly one INSTALLED_GRADIENT"):
            check(*rows)
    for key, wrong in {
        "commit": "b" * 40, "wheel_sha256": sdist["sha256"], "direction_sha256": "c" * 64,
        "protocol": "directional-f32-v2", "case": "signs-1137", "device": "cuda",
        "python": "3.12.16", "torch": "2.15.0+cpu", "verdict": "BLOCKED",
        "directional_verdict": "UNRESOLVED", "finest": row["finest"] | {"projection": 0},
        "decrease": 0,
    }.items():
        with pytest.raises(ValueError, match=key):
            check(row | {key: wrong})
    for field, value in [("slope", False), ("projection", float("nan")), ("budget", 1.0), ("h", 0.0)]:
        with pytest.raises(ValueError, match="finest"):
            check(row | {"finest": row["finest"] | {field: value}})
    assert check(required=False) is None  # Before the installed probe.
    with pytest.raises(ValueError, match="unexpected INSTALLED_GRADIENT"):
        check(row, required=False)
    python = manifest["build"]["python"] = "3.12.16"
    assert check() is None
    with pytest.raises(ValueError, match="unexpected INSTALLED_GRADIENT"):
        check(row)


def test_installed_replay_matches_both_archives_and_restores_the_wheel(manifest):
    ref, python = manifest["commit"], manifest["build"]["python"]
    artifacts = manifest["artifacts"]
    module = artifacts[0]["module_sha256"]["_alignment.py"]
    obs = {
        "schema": "installed-tie-v1", "version": "0.9.3", "device": "cpu", "python": python,
        "torch": "2.14.1+cpu", "module": "torchzimtohrli/_alignment.py", "module_sha256": module,
    }
    source, wheel = [
        {"run": "original", "commit": ref, "archive_name": item["filename"],
         "archive_sha256": item["sha256"], "observation": obs}
        for item in artifacts
    ]
    changed = wheel | {"run": "changed", "archive_sha256": "c" * 64,
                       "observation": obs | {"module_sha256": "d" * 64}}
    restored = wheel | {"run": "restored"}

    def check(*rows):
        log = installation_log(manifest, ["INSTALLED_TIE " + json.dumps(row) for row in rows])
        return release.check_manifest(log, ref, python, expected_lock_sha256=LOCK, tie_replay=True)

    original = check(source, wheel, changed, restored)
    assert original["installed_tie_checked"]
    assert original["installed_tests"][release.WHEEL] == artifacts[1]["installed_tests"]
    with pytest.raises(ValueError, match="missing installed replay"):
        check(wheel, changed, restored)
    with pytest.raises(ValueError, match="duplicate installed replay"):
        check(source, wheel, changed, restored, wheel)
    with pytest.raises(ValueError, match="identity differs"):
        check(source, wheel | {"commit": "e" * 40}, changed, restored)
    for wrong_version in ("0.9.2", "0.9.4"):
        with pytest.raises(ValueError, match="identity differs"):
            check(
                source, wheel | {"observation": obs | {"version": wrong_version}}, changed, restored
            )
    with pytest.raises(ValueError, match="digest mismatch"):
        check(source | {"archive_sha256": wheel["archive_sha256"]}, wheel, changed, restored)
    with pytest.raises(ValueError, match="digest mismatch"):
        check(source, wheel, changed | {"observation": obs}, restored)
    with pytest.raises(ValueError, match="restored wheel observation"):
        check(source, wheel, changed, restored | {"observation": obs | {"rows": []}})
    assert check(source, wheel, changed, restored) == original

    python = "3.12.16"
    manifest["build"]["python"] = obs["python"] = python
    assert check(source, wheel)["installed_tie_checked"]


def test_combined_job_log_keeps_the_two_installs_separate():
    install = f"CPU compatibility/10_{release.TIE_INSTALL}.txt"
    extra = f"CPU compatibility/12_{release.TORCH_215}.txt"
    with zipfile.ZipFile(io.BytesIO(), "w") as logs:
        logs.writestr("1_CPU compatibility.txt", (
            'ts ##[group]Run python_path="..."\nts INSTALLED_GRADIENT {}\n'
            'ts ##[group]Run work="$RUNNER_TEMP/torch-compat"\nts INSTALLED_WHEEL {}\n'
        ))
        primary = release.step_log(logs, install)
        assert b"INSTALLED_GRADIENT " in primary and b"INSTALLED_WHEEL " not in primary
        assert b"INSTALLED_WHEEL " in release.step_log(logs, extra)
        with pytest.raises(ValueError, match="one job log"):
            release.step_log(logs, install.replace("CPU compatibility", "CPU on Python 3.12.16"))
        logs.writestr(install, b"")
        assert release.step_log(logs, install) == b""


def test_torch_215_runs_only_on_the_primary_interpreter():
    workflow = Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
    steps = [
        {"name": line.strip().removeprefix("- name: "), "number": i, "conclusion": "success"}
        for i, line in enumerate(workflow.read_text().splitlines(), 1)
        if line.strip().startswith("- name: ")
    ]
    extra, = (step for step in steps if step["name"] == release.TORCH_215)
    job = {"name": "CPU compatibility", "conclusion": "success", "steps": steps}
    entry = release.installation_log(job, torch_215=True)
    assert entry.endswith(f"_{release.TIE_INSTALL}.txt")
    extra["conclusion"] = "skipped"
    with pytest.raises(ValueError, match="Torch 2.15 CPU did not pass"):
        release.installation_log(job, torch_215=True)
    release.installation_log(job | {"name": "CPU on Python 3.12.16"}, torch_215=True)
    steps.remove(extra)
    with pytest.raises(ValueError, match="exactly one step"):
        release.installation_log(job, torch_215=True)
    assert release.installation_log(job, torch_215=False) == entry  # Historical workflow.
