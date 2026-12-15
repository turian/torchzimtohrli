"""Bind the offline installation log to the archive manifest for that job."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts import release


def test_installed_replay_matches_both_archives_and_restores_the_wheel():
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
    manifest = {
        "schema": "torchzimtohrli-distributions-v1", "commit": ref, "artifacts": artifacts,
        "build": {"python": python, "packages": {"torch": "2.14.1+cpu"}},
    }
    obs = {
        "schema": "installed-tie-v1", "version": "0.9.0", "device": "cpu", "python": python,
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
        raw = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        lines = ["INSTALLED_TIE " + json.dumps(row) for row in rows]
        lines.append(hashlib.sha256(raw.encode()).hexdigest() + "  manifest.json")
        log = "".join(f"2026-12-15T00:00:00Z {line}\n" for line in lines + raw.splitlines())
        return release.check_manifest(log.encode(), ref, python, tie_replay=True)

    original = check(source, wheel, changed, restored)
    assert original["installed_tie_checked"]
    assert original["installed_tests"][release.WHEEL] == artifacts[1]["installed_tests"]
    with pytest.raises(ValueError, match="missing installed replay"):
        check(wheel, changed, restored)
    with pytest.raises(ValueError, match="duplicate installed replay"):
        check(source, wheel, changed, restored, wheel)
    with pytest.raises(ValueError, match="identity differs"):
        check(source, wheel | {"commit": "e" * 40}, changed, restored)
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
