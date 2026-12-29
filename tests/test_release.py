"""Bind the offline installation log to the archive manifest for that job."""

import hashlib
import io
import json
import re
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
    assert release.WHEEL == "torchzimtohrli-0.9.10-py3-none-any.whl"
    assert release.FILES == {
        "torchzimtohrli-0.9.10.tar.gz",
        "torchzimtohrli-0.9.10-py3-none-any.whl",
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
    for wrong in ("0.9.8", "0.9.9", "0.9.11"):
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
        "protocol": "directional-f32-v4", "case": "signs-96", "device": "cpu",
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
    # Well-typed, finite values that break one agreement criterion each:
    # agreement, the budget formula and resolution of the slope above the budget.
    unresolved = {"slope": 0.0019, "projection": 0.0019, "budget": 2 * 2**-12 + 0.005 * 0.0019}
    for wrong in ({"projection": 0.00480}, {"budget": 0.0005}, unresolved):
        with pytest.raises(ValueError, match="finest"):
            check(row | {"finest": row["finest"] | wrong})
    with pytest.raises(ValueError, match="decrease"):
        check(row | {"decrease": 8 * 2**-23})
    assert check(required=False) is None  # Before the installed probe.
    with pytest.raises(ValueError, match="unexpected INSTALLED_GRADIENT"):
        check(row, required=False)
    python = manifest["build"]["python"] = "3.12.16"
    assert check() is None
    with pytest.raises(ValueError, match="unexpected INSTALLED_GRADIENT"):
        check(row)


def _tie_row(case, digest, axial, path=None):
    actual_path = [[0, 0], [1, 1], [2, 2]] if path is None else path
    return {
        "case": case,
        "shape": [3, 128],
        "reference_sha256": digest,
        "estimate_sha256": digest,
        "path": actual_path,
        "diagnostic_path": actual_path,
        "length": len(actual_path),
        "terminal": actual_path[-1],
        "successors": [0.0, axial, axial],
        "similarity": 1.0,
        "distance": 0.0,
    }


def _tie_observation(python, module_sha256, *, changed=False, public_distance=0.004815340042114258):
    zero_path = [[0, 0], [1, 1], [2, 1]] if changed else [[0, 0], [1, 1], [2, 2]]
    zero = _tie_row("zero-features-3x128", release._ZERO_FEATURES_SHA256, 0.0, path=zero_path)
    unique = _tie_row("unique-features-3x128", release._UNIQUE_FEATURES_SHA256, 1.0)
    wave = {
        "case": "first-31",
        "sample_rate": 48_000,
        "reference_sha256": release._FIRST_31_REF_SHA256,
        "estimate_sha256": release._FIRST_31_EST_SHA256,
        "public_distance": public_distance,
        "diagnostic_distance": public_distance,
    }
    return {
        "schema": "installed-tie-v1",
        "version": release.VERSION,
        "device": "cpu",
        "python": python,
        "torch": "2.14.1+cpu",
        "module": "torchzimtohrli/_alignment.py",
        "module_sha256": module_sha256,
        "rows": [zero, unique],
        "waveform": wave,
    }


def test_installed_replay_matches_both_archives_and_restores_the_wheel(manifest):
    ref, python = manifest["commit"], manifest["build"]["python"]
    artifacts = manifest["artifacts"]
    module = artifacts[0]["module_sha256"]["_alignment.py"]
    obs = _tie_observation(python, module)
    changed_obs = _tie_observation(python, "d" * 64, changed=True)
    source, wheel = [
        {"run": "original", "commit": ref, "archive_name": item["filename"],
         "archive_sha256": item["sha256"], "observation": obs}
        for item in artifacts
    ]
    changed = wheel | {"run": "changed", "archive_sha256": "c" * 64, "observation": changed_obs}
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
    for wrong_version in ("0.9.8", "0.9.9", "0.9.11"):
        with pytest.raises(ValueError, match="identity differs"):
            check(
                source, wheel | {"observation": obs | {"version": wrong_version}}, changed, restored
            )
    with pytest.raises(ValueError, match="digest mismatch"):
        check(source | {"archive_sha256": wheel["archive_sha256"]}, wheel, changed, restored)
    with pytest.raises(ValueError, match="digest mismatch"):
        check(source, wheel, changed | {"observation": obs}, restored)
    # Planted negative control: restored observation differs from original while still schema-valid.
    restored_diff = _tie_observation(python, module, public_distance=0.005)
    with pytest.raises(ValueError, match="original sdist and wheel observations differ"):
        check(source | {"observation": restored_diff}, wheel, changed, restored)
    with pytest.raises(ValueError, match="restored wheel observation"):
        check(source, wheel, changed, restored | {"observation": restored_diff})
    assert check(source, wheel, changed, restored) == original

    # Planted negative control: empty obs fixture (no rows, no waveform).
    empty_obs = {k: v for k, v in obs.items() if k not in ("rows", "waveform")}
    empty_changed = {k: v for k, v in changed_obs.items() if k not in ("rows", "waveform")}
    with pytest.raises(ValueError, match="schema invalid"):
        check(
            source | {"observation": empty_obs},
            wheel | {"observation": empty_obs},
            changed | {"observation": empty_changed},
            restored | {"observation": empty_obs},
        )

    # Planted negative controls: empty rows, missing/wrong successor costs, bad waveform, bad path.
    zero_row, unique_row = obs["rows"]
    bad_observations = [
        (obs | {"rows": []}, "two alignment rows"),
        (obs | {"rows": [zero_row]}, "two alignment rows"),
        (obs | {"rows": [unique_row, zero_row]}, "row identity differs"),
        (obs | {"rows": [{k: v for k, v in zero_row.items() if k != "successors"}, unique_row]}, "row schema invalid"),
        (obs | {"rows": [zero_row, unique_row | {"successors": [0.0, 0.0, 0.0]}]}, "successor costs invalid"),
        (obs | {"rows": [zero_row | {"successors": [False, False, False]}, unique_row]}, "successor costs invalid"),
        (obs | {"rows": [zero_row | {"diagnostic_path": [[0, 0], [1, 1], [2, 1]]}, unique_row]}, "alignment path invalid"),
        (obs | {"rows": [zero_row | {"path": [[0, 0], [True, 1], [2, 2]], "diagnostic_path": [[0, 0], [True, 1], [2, 2]]}, unique_row]}, "alignment path invalid"),
        (obs | {"rows": [zero_row | {"distance": False}, unique_row]}, "distance/similarity invalid"),
        (obs | {"waveform": {}}, "waveform schema invalid"),
        (obs | {"waveform": obs["waveform"] | {"public_distance": 0.5}}, "waveform observation invalid"),
        (obs | {"waveform": obs["waveform"] | {"public_distance": 0.0, "diagnostic_distance": 0.0}}, "waveform observation invalid"),
        (obs | {"waveform": obs["waveform"] | {"reference_sha256": "0" * 64}}, "waveform observation invalid"),
    ]
    for bad_obs, match in bad_observations:
        with pytest.raises(ValueError, match=match):
            check(source, wheel | {"observation": bad_obs}, changed, restored)

    # Planted negative control: mutated wheel digests change, but alignment output stays unchanged.
    undetected_mutation = obs | {"module_sha256": "d" * 64}
    with pytest.raises(ValueError, match="did not change alignment output"):
        check(source, wheel, changed | {"observation": undetected_mutation}, restored)

    # Planted negative control: mutated wheel alters waveform instead of only the alignment tie.
    drifted_wave_changed = _tie_observation(python, "d" * 64, changed=True, public_distance=0.01)
    with pytest.raises(ValueError, match="altered non-tie observations"):
        check(source, wheel, changed | {"observation": drifted_wave_changed}, restored)

    python = "3.12.16"
    manifest["build"]["python"] = python
    obs_312 = _tie_observation(python, module)
    source_312 = source | {"observation": obs_312}
    wheel_312 = wheel | {"observation": obs_312}
    assert check(source_312, wheel_312)["installed_tie_checked"]
    with pytest.raises(ValueError, match="original sdist and wheel observations differ"):
        check(source_312, wheel_312 | {"observation": _tie_observation(python, module, public_distance=0.005)})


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


def test_workflow_required_steps_and_planted_step_controls():
    workflow_text = (Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml").read_text()
    required_by_job = release.workflow_required_steps(workflow_text)

    # The two jobs of one Python version share only the step that stages it.
    stage = "Stage pinned Python and dependencies"
    for source, package in release.INSTALLED.items():
        assert set(required_by_job[source]) & set(required_by_job[package]) == {stage}
    assert release.INSTALLED["CPU on Python 3.12.16"] == "Installed package on Python 3.12.16"

    def both(source):
        return tuple(dict.fromkeys(required_by_job[source] + required_by_job[release.INSTALLED[source]]))

    primary_steps = both("CPU compatibility")
    for must_have in (
        "Stage pinned Python and dependencies",
        "Record the short and full directional checks",
        "Check all tracked Markdown links",
        "Check the software citation and update policy",
        "Test the source tree without TorchMetrics",
        "Test the source tree",
        "Record CPU recurrence drift on the pinned diagnostic inputs",
        release.BUILD,
        release.TIE_INSTALL,
        "Record the two public 31-sample CPU controls and cosine sensitivity",
        release.TORCH_213,
        release.TORCH_215,
        "Stage the independent alignment checker",
        "Compare the installed wheel, wrong move and restoration with Rust",
    ):
        assert must_have in primary_steps

    secondary_steps = both("CPU on Python 3.12.16")
    assert "Check all tracked Markdown links" not in secondary_steps
    assert "Test the source tree without TorchMetrics" in secondary_steps
    assert release.TORCH_215 not in secondary_steps
    assert "Stage the independent alignment checker" not in secondary_steps
    assert "Compare the installed wheel, wrong move and restoration with Rust" not in secondary_steps

    all_steps = [
        {"name": step_name, "number": i, "conclusion": "success"}
        for i, step_name in enumerate(primary_steps, 1)
    ]
    job = {"name": "CPU compatibility", "conclusion": "success", "steps": all_steps}
    entry = release.installation_log(job, required_steps=primary_steps)
    assert entry.endswith(f"_{release.TIE_INSTALL}.txt")

    # Planted negative controls: missing, skipped, and renamed qualification steps.
    for target in (
        "Test the source tree without TorchMetrics",
        "Stage the independent alignment checker",
        "Compare the installed wheel, wrong move and restoration with Rust",
        release.TORCH_215,
    ):
        missing = [s for s in all_steps if s["name"] != target]
        with pytest.raises(ValueError, match="expected exactly one step"):
            release.installation_log(job | {"steps": missing}, required_steps=primary_steps)
        skipped = [
            (s | {"conclusion": "skipped"}) if s["name"] == target else s
            for s in all_steps
        ]
        with pytest.raises(ValueError, match="did not pass"):
            release.installation_log(job | {"steps": skipped}, required_steps=primary_steps)
        renamed = [
            (s | {"name": f"{target} (renamed)"}) if s["name"] == target else s
            for s in all_steps
        ]
        with pytest.raises(ValueError, match="expected exactly one step"):
            release.installation_log(job | {"steps": renamed}, required_steps=primary_steps)

    # Planted negative control: renaming controls step to an older historical label fails against ci.yml.
    historical_controls = [
        (s | {"name": "Record the two public 31-sample CPU controls"})
        if s["name"] == "Record the two public 31-sample CPU controls and cosine sensitivity"
        else s
        for s in all_steps
    ]
    with pytest.raises(ValueError, match="expected exactly one step"):
        release.installation_log(job | {"steps": historical_controls}, required_steps=primary_steps)

    # Non-primary job still requires unconditional steps like Torch-only source tests,
    # while allowing 3.13-only steps to be skipped.
    py312_steps = [
        s | {"conclusion": "success" if s["name"] in secondary_steps else "skipped"}
        for s in all_steps
    ]
    py312_job = {"name": "CPU on Python 3.12.16", "conclusion": "success", "steps": py312_steps}
    assert release.installation_log(py312_job, required_steps=secondary_steps).endswith(
        f"_{release.TIE_INSTALL}.txt"
    )
    py312_missing_no_tm = [s for s in py312_steps if s["name"] != "Test the source tree without TorchMetrics"]
    with pytest.raises(ValueError, match="expected exactly one step"):
        release.installation_log(py312_job | {"steps": py312_missing_no_tm}, required_steps=secondary_steps)

    # Unsupported if: expressions in ci.yml fail closed.
    bad_cond_workflow = workflow_text.replace(
        "if: matrix.python == '3.13.18'", "if: always()", 1
    )
    with pytest.raises(ValueError, match="unsupported ci.yml step condition"):
        release.workflow_required_steps(bad_cond_workflow)


def test_workflow_cannot_remove_qualification_by_changing_the_source():
    workflow = (release.ROOT / ".github/workflows/ci.yml").read_text()
    rust = "Compare the installed wheel, wrong move and restoration with Rust"
    torch_only = "Test the source tree without TorchMetrics"
    for label in (rust, torch_only, release.COSINE_CONTROL, release.TORCH_213):
        before, found, after = workflow.partition(f"      - name: {label}\n")
        assert found
        _, next_name, remaining = after.partition("\n      - name:")
        shortened = before + (next_name + remaining if next_name else "")
        with pytest.raises(ValueError, match="missing qualification steps"):
            release.workflow_required_steps(shortened)
        for value in ("true", "${{ always() }}"):
            with pytest.raises(ValueError, match="continue-on-error"):
                release.workflow_required_steps(before + found + f"        continue-on-error: {value}\n" + after)
        assert release.workflow_required_steps(before + found + "        continue-on-error: false\n" + after)
        with pytest.raises(ValueError, match="missing qualification steps"):
            release.workflow_required_steps(workflow.replace(f"- name: {label}\n", f"- name: {label} (renamed)\n"))

    # Nor may a whole job fail, wherever the job says so.
    for job in ("cpu", "loops", "installed"):
        for value in ("true", "'true'", "${{ matrix.python == '3.15.2' }}"):
            with pytest.raises(ValueError, match="whole job"):
                release.workflow_required_steps(
                    workflow.replace(f"\n  {job}:\n", f"\n  {job}:\n    continue-on-error: {value}\n"))
        assert release.workflow_required_steps(
            workflow.replace(f"\n  {job}:\n", f"\n  {job}:\n    continue-on-error: false\n"))
    with pytest.raises(ValueError, match="whole job"):
        release.workflow_required_steps(workflow + "    continue-on-error: true\n")

    # The primary interpreter still sees the step, the secondary ones lose it.
    gated = workflow.replace(f"- name: {torch_only}", f"- name: {torch_only}\n        if: matrix.python == '3.13.18'")
    with pytest.raises(ValueError, match="CPU on Python 3.12.16: missing qualification steps"):
        release.workflow_required_steps(gated)


def _with_one_job(workflow_text):
    """Return the workflow as it was before a second job checked the archives."""
    head, _, tail = workflow_text.partition("\n  # Each system compiles the C sample loops")
    return head + tail[tail.index("      - name: " + release.BUILD):]


def test_workflow_splits_the_source_and_package_checks():
    text = (release.ROOT / ".github/workflows/ci.yml").read_text()
    split, single = release.workflow_required_steps(text), release.workflow_required_steps(_with_one_job(text))
    assert sorted(split) == sorted([*release.PYTHONS, *release.INSTALLED.values(), *release.LOOPS])
    systems = re.findall(r"^          - os: (.+)$", text, re.MULTILINE)
    assert [f"C loops for {system}" for system in systems] == list(release.LOOPS)
    assert sorted(single) == sorted(release.PYTHONS)
    for source, package in release.INSTALLED.items():
        assert set(split[source]) | set(split[package]) == {*single[source], release.COLLECT}
        assert release.TIE_INSTALL in split[package] and release.TIE_INSTALL not in split[source]
    matrices = [line for line in text.splitlines() if line.startswith("        python: ")]
    assert len(matrices) == 2 and len(set(matrices)) == 1

    # A second installation, a job without its steps and a renamed job are refused.
    install = f"      - name: {release.TIE_INSTALL}\n        run: true\n"
    clean = "      - name: Check that the tests left the checkout clean\n"
    with pytest.raises(ValueError, match="exactly one installation step"):
        release.workflow_required_steps(text.replace(clean, install + clean))
    head, _, tail = text.partition("\n  installed:\n")
    with pytest.raises(ValueError, match="missing jobs.installed.steps"):
        release.workflow_required_steps(head + "\n  installed:\n" + tail.replace("    steps:\n", "    other:\n"))
    with pytest.raises(ValueError, match="missing required build step"):
        release.workflow_required_steps(head + "\n  renamed:\n" + tail)
    # So are package jobs that do not collect the C loops, and C loops that nobody tests.
    with pytest.raises(ValueError, match="or do neither"):
        release.workflow_required_steps(text.replace(release.COLLECT, "Collect nothing"))
    with pytest.raises(ValueError, match="missing required step"):
        release.workflow_required_steps(text.replace(release.COMPILE, "Compile this system's file"))


def test_check_run_derives_torch_215_and_steps_from_reviewed_ci_yml(monkeypatch):
    workflow_text = (Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml").read_text()
    required_by_job = release.workflow_required_steps(workflow_text)
    ref = "a" * 40
    lock_bytes = b'[[package]]\nname = "torchmetrics"\nversion = "1.9.0"\n'
    lock_sha = hashlib.sha256(lock_bytes).hexdigest()
    module_sha = "b" * 64
    sdist, = release.FILES - {release.WHEEL}
    sdist_sha = hashlib.sha256(sdist.encode()).hexdigest()
    wheel_sha = hashlib.sha256(release.WHEEL.encode()).hexdigest()

    def build_fixture(*, omit_torch_215_in_jobs=False, ci_text=workflow_text, mutate_steps=None,
                      required_by_job=required_by_job, mutate_jobs=None):
        jobs_list = []
        pythons = release.PYTHONS | {release.INSTALLED[name]: python for name, python in release.PYTHONS.items()}
        pythons |= dict.fromkeys(release.LOOPS)
        logs_buf = io.BytesIO()
        with zipfile.ZipFile(logs_buf, "w") as logs:
            for job_name, req in required_by_job.items():
                python = pythons[job_name]
                primary = "Installed package" if job_name.startswith("Installed package") else "CPU compatibility"
                if job_name in release.LOOPS:
                    primary = job_name
                steps = []
                for idx, step_name in enumerate(required_by_job[primary], 1):
                    if omit_torch_215_in_jobs and step_name == release.TORCH_215:
                        continue
                    conclusion = "success" if step_name in req else "skipped"
                    steps.append({"name": step_name, "number": idx, "conclusion": conclusion})
                if mutate_steps is not None:
                    steps = mutate_steps(job_name, steps)
                jobs_list.append({"name": job_name, "conclusion": "success", "steps": steps})
                if release.TIE_INSTALL not in req:
                    continue

                manifest_obj = {
                    "schema": "torchzimtohrli-distributions-v1",
                    "commit": ref,
                    "uv_lock_sha256": lock_sha,
                    "build": {"python": python, "packages": {"torch": "2.14.1+cpu"}},
                    "artifacts": [
                        {
                            "filename": sdist,
                            "sha256": sdist_sha,
                            "module_sha256": {"_alignment.py": module_sha},
                            "installed_tests": {"test_api": 2, "test_metric": 3, "test_wav": 1},
                        },
                        {
                            "filename": release.WHEEL,
                            "sha256": wheel_sha,
                            "module_sha256": {"_alignment.py": module_sha},
                            "installed_tests": {"test_api": 2, "test_metric": 3, "test_wav": 1},
                        },
                    ],
                }
                obs = _tie_observation(python, module_sha)
                tie_rows = [
                    {"run": "original", "commit": ref, "archive_name": sdist,
                     "archive_sha256": sdist_sha, "observation": obs},
                    {"run": "original", "commit": ref, "archive_name": release.WHEEL,
                     "archive_sha256": wheel_sha, "observation": obs},
                ]
                extra_lines = []
                if python == "3.13.18":
                    tie_rows.extend([
                        {"run": "changed", "commit": ref, "archive_name": release.WHEEL,
                         "archive_sha256": "c" * 64, "observation": _tie_observation(python, "d" * 64, changed=True)},
                        {"run": "restored", "commit": ref, "archive_name": release.WHEEL,
                         "archive_sha256": wheel_sha, "observation": obs},
                    ])
                    grad_row = {
                        "protocol": "directional-f32-v4", "case": "signs-96", "device": "cpu",
                        "commit": ref, "wheel_sha256": wheel_sha, "python": python, "torch": "2.14.1+cpu",
                        "direction_sha256": "af9e0bca34fb027d42931072f757d030c5adb4db8548e2c66cd2b946b95aa3ff",
                        "verdict": "PASS", "directional_verdict": "AGREEMENT",
                        "finest": {"h": 2**-11, "projection": 0.00386, "slope": 0.00390625, "budget": 0.0005078125},
                        "decrease": 0.000069,
                    }
                    extra_lines.append("INSTALLED_GRADIENT " + json.dumps(grad_row))
                log_lines = [*extra_lines, *("INSTALLED_TIE " + json.dumps(r) for r in tie_rows)]
                install_bytes = installation_log(manifest_obj, log_lines)
                install_step = next(s for s in steps if s["name"] == release.TIE_INSTALL)
                logs.writestr(f"{job_name}/{install_step['number']}_{release.TIE_INSTALL}.txt", install_bytes)
                if python == "3.13.18" and not omit_torch_215_in_jobs:
                    compat_step = next(s for s in steps if s["name"] == release.TORCH_215)
                    manifest_sha = hashlib.sha256(
                        (json.dumps(manifest_obj, indent=2, sort_keys=True) + "\n").encode()
                    ).hexdigest()
                    compat_row = {
                        "commit": ref, "python": python, "torch": "2.15.0+cpu",
                        "manifest_sha256": manifest_sha, "wheel_sha256": wheel_sha,
                        "installed_tests": {"test_api": 2, "test_metric": 3, "test_wav": 1},
                        "torchmetrics": "1.9.0", "module_count": 1,
                    }
                    logs.writestr(
                        f"{job_name}/{compat_step['number']}_{release.TORCH_215}.txt",
                        f"2026-12-15T00:00:00Z INSTALLED_WHEEL {json.dumps(compat_row)}\n".encode(),
                    )
        if mutate_jobs is not None:
            jobs_list = mutate_jobs(jobs_list)
        jobs_payload = json.dumps({"total_count": len(jobs_list), "jobs": jobs_list}).encode()
        blobs = {
            "uv.lock": lock_bytes,
            ".github/workflows/ci.yml": ci_text.encode(),
            "tools/check_dist.py": b"INSTALLED_GRADIENT",
        }
        return jobs_payload, logs_buf.getvalue(), blobs

    run = {
        "head_sha": ref, "head_branch": "main", "event": "push",
        "path": ".github/workflows/ci.yml", "id": 99, "run_attempt": 1,
        "repository": {"full_name": release.REPO}, "head_repository": {"full_name": release.REPO},
        "html_url": "https://example.test/runs/99", "status": "completed", "conclusion": "success",
    }

    def execute(**kwargs):
        jobs_payload, logs_payload, blobs = build_fixture(**kwargs)
        monkeypatch.setattr(
            release,
            "github",
            lambda path: jobs_payload if path.endswith("/jobs") else logs_payload,
        )
        monkeypatch.setattr(release, "source_blob", lambda _ref, path: blobs[path])
        return release.check_run(run, ref)

    assert execute() == 0

    # A commit from before the split still passes with its four jobs, and neither layout passes with the other's.
    single = _with_one_job(workflow_text)
    one_job = {"required_by_job": release.workflow_required_steps(single)}
    assert execute(ci_text=single, **one_job) == 0
    for wrong in (one_job, {"ci_text": single},
                  {"mutate_jobs": lambda jobs: jobs[:-1]}, {"mutate_jobs": lambda jobs: [*jobs, jobs[-1]]},
                  {"mutate_jobs": lambda jobs: [*jobs[:-1], jobs[-1] | {"name": "Installed package on Python 3.11.0"}]}):
        with pytest.raises(ValueError, match="Python job matrix"):
            execute(**wrong)
    with pytest.raises(ValueError, match="CPU on Python 3.15.2: completed job required"):
        execute(mutate_jobs=lambda jobs: [
            job | {"conclusion": "failure"} if job["name"] == "CPU on Python 3.15.2" else job for job in jobs])

    # One historical revision ran the Torch 2.15 step before it logged a receipt.
    # There we still require the step to pass, but we do not read its log.
    def without_compatibility_log():
        jobs_payload, logs_payload, blobs = build_fixture()
        kept = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(logs_payload)) as old, zipfile.ZipFile(kept, "w") as new:
            for name in old.namelist():
                if not name.endswith(f"_{release.TORCH_215}.txt"):
                    new.writestr(name, old.read(name))
        monkeypatch.setattr(
            release, "github", lambda path: jobs_payload if path.endswith("/jobs") else kept.getvalue()
        )
        monkeypatch.setattr(release, "source_blob", lambda _ref, path: blobs[path])
        return release.check_run(run, ref)

    with pytest.raises(ValueError, match="expected one job log"):
        without_compatibility_log()
    with monkeypatch.context() as patch:
        patch.setattr(release, "TORCH_215_STEP_ONLY", ref)
        assert without_compatibility_log() == 0
        with pytest.raises(ValueError, match="expected exactly one step"):
            execute(omit_torch_215_in_jobs=True)

    # Planted negative control: submitted run omits Torch 2.15 from all jobs while ci.yml requires it.
    with pytest.raises(ValueError, match="expected exactly one step"):
        execute(omit_torch_215_in_jobs=True)

    # Planted negative control: skipped Rust alignment comparison step.
    with pytest.raises(ValueError, match="did not pass"):
        execute(
            mutate_steps=lambda name, steps: [
                (s | {"conclusion": "skipped"})
                if name == "Installed package" and s["name"] == "Compare the installed wheel, wrong move and restoration with Rust"
                else s
                for s in steps
            ]
        )

    # Planted negative control: missing Torch-only source test on a secondary Python version.
    with pytest.raises(ValueError, match="expected exactly one step"):
        execute(
            mutate_steps=lambda name, steps: [
                s for s in steps
                if not (name == "CPU on Python 3.14.10" and s["name"] == "Test the source tree without TorchMetrics")
            ]
        )

    # Historical ci.yml genuinely omitting the Torch 2.15 step passes without Torch 2.15 job steps.
    head, _, tail = workflow_text.partition(f"      - name: {release.TORCH_215}\n")
    _, _, after_215 = tail.partition("      - name: Stage the independent alignment checker\n")
    historical_ci = head + "      - name: Stage the independent alignment checker\n" + after_215
    with pytest.raises(ValueError, match="missing qualification steps"):
        execute(omit_torch_215_in_jobs=True, ci_text=historical_ci)
    monkeypatch.setattr(release, "_predates_baseline", lambda commit: commit == ref)
    assert execute(omit_torch_215_in_jobs=True, ci_text=historical_ci) == 0


def test_only_a_historical_workflow_may_use_the_older_install_step_name(monkeypatch):
    workflow = Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
    old = "Check both clean installations without networking"
    renamed = workflow.read_text().replace(release.TIE_INSTALL, old)
    ref = "a" * 40
    monkeypatch.setattr(release, "_predates_baseline", lambda commit: False)
    with pytest.raises(ValueError, match="missing qualification steps"):
        release.workflow_required_steps(renamed, ref=ref)
    monkeypatch.setattr(release, "_predates_baseline", lambda commit: commit == ref)
    required = release.workflow_required_steps(renamed, ref=ref)
    assert all(old in required[name] for name in release.INSTALLED.values())


def test_torch_215_runs_only_on_the_primary_interpreter():
    workflow = Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
    required = release.workflow_required_steps(workflow.read_text())
    primary = required["Installed package"]
    steps = [
        {"name": line.strip().removeprefix("- name: "), "number": i, "conclusion": "success"}
        for i, line in enumerate(workflow.read_text().partition("\n  installed:\n")[2].splitlines(), 1)
        if line.strip().startswith("- name: ")
    ]
    extra, = (step for step in steps if step["name"] == release.TORCH_215)
    job = {"name": "Installed package", "conclusion": "success", "steps": steps}
    entry = release.installation_log(job, required_steps=primary)
    assert entry.endswith(f"_{release.TIE_INSTALL}.txt")
    extra["conclusion"] = "skipped"
    with pytest.raises(ValueError, match="Torch 2.15 CPU did not pass"):
        release.installation_log(job, required_steps=primary)
    secondary = "Installed package on Python 3.12.16"
    release.installation_log(job | {"name": secondary}, required_steps=required[secondary])
    steps.remove(extra)
    with pytest.raises(ValueError, match="exactly one step"):
        release.installation_log(job, required_steps=primary)
    for invalid in ((), primary + primary, (release.BUILD,)):
        with pytest.raises(ValueError, match="required_steps"):
            release.installation_log(job, required_steps=invalid)


@pytest.mark.parametrize("name", ["ci", "platform-smoke"])
def test_every_main_commit_keeps_its_own_run(name):
    # GitHub cancels a waiting run when a newer one joins its concurrency group,
    # and a release needs the push run of its exact commit.
    workflow = (release.ROOT / f".github/workflows/{name}.yml").read_text()
    group = "${{ github.workflow }}-${{ github.ref == 'refs/heads/main' && github.sha || github.ref }}"
    assert f'\nconcurrency:\n  group: "{group}"\n' in workflow
