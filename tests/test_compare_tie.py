"""Challenge the installed-wheel replay with checkers that must not be believed."""

import hashlib
import json
import subprocess
import sys

import pytest

from scripts import compare_tie, release

MODULES = {"original": "0" * 64, "changed": "1" * 64, "restored": "0" * 64}


def _observations():
    return {
        (run, release.WHEEL): {"module_sha256": digest} for run, digest in MODULES.items()
    }


def _checker(tmp_path, verdict, **report):
    """A stand-in checker whose ``verdict`` expression may read its arguments."""
    path = tmp_path / "checker"
    path.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "pin = sys.argv[1]\n"
        f"passed = {verdict}\n"
        "report = {'verdict': 'PASS' if passed else 'FAIL', 'scope': 'supplied-features',\n"
        "          'rows': 2, 'module_sha256': pin}\n"
        "if not passed:\n"
        "    report |= {'only_tie_change': True, 'field': 'path', 'index': 2}\n"
        f"report |= {report!r}\n"
        "print(json.dumps(report))\n"
        "sys.exit(0 if passed else 1)\n"
    )
    path.chmod(0o755)
    return path


def test_replay_rejects_a_checker_that_always_passes(tmp_path):
    compare_tie.replay(_checker(tmp_path, f"pin != {MODULES['changed']!r}"), _observations())
    with pytest.raises(ValueError, match="identify the wrong move"):
        compare_tie.replay(_checker(tmp_path, "True"), _observations())


@pytest.mark.parametrize("report", [
    {"scope": "waveform"}, {"rows": 1}, {"module_sha256": "2" * 64},
])
def test_replay_rejects_a_report_about_something_else(tmp_path, report):
    checker = _checker(tmp_path, f"pin != {MODULES['changed']!r}", **report)
    with pytest.raises(ValueError, match="another scope or module"):
        compare_tie.replay(checker, _observations())


def test_replay_requires_the_pinned_verifier_and_records_its_toolchain(
    tmp_path, monkeypatch, capsys,
):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", *args], text=True,
        ).strip()

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "verifier")
    tools = tmp_path / "tools"
    tools.mkdir()
    rustc = tools / "rustc"
    rustc.write_text("#!/bin/sh\necho rustc 0.0.0-stand-in\n")
    rustc.chmod(0o755)
    monkeypatch.setenv("PATH", str(tools), prepend=":")
    checker = tmp_path / "target/debug/tie"

    with pytest.raises(ValueError, match="pinned verifier revision"):
        compare_tie.check_verifier(checker)
    monkeypatch.setattr(compare_tie, "VERIFIER_REVISION", git("rev-parse", "HEAD"))
    compare_tie.check_verifier(checker)
    assert "Rust toolchain rustc 0.0.0-stand-in" in capsys.readouterr().out


def test_workflow_checks_out_the_pinned_verifier():
    workflow = (release.ROOT / ".github/workflows/ci.yml").read_text()
    assert f"ref: {compare_tie.VERIFIER_REVISION}\n" in workflow


def test_replay_binds_the_manifest_to_the_installation_log():
    raw = json.dumps({"commit": "a" * 40}).encode()
    line = f"{hashlib.sha256(raw).hexdigest()}  manifest.json"
    compare_tie.check_manifest_digest(raw, ["other", line])
    with pytest.raises(ValueError, match="installation log"):
        compare_tie.check_manifest_digest(raw + b" ", ["other", line])
