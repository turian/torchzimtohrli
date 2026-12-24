"""The custom-CUDA release checks: one table, its documentation, the probe and the Go dispatcher.

Nothing here rents a GPU.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tools import cuda_audit, modal_cuda
from tools.gpu_release import probe

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE = (REPO_ROOT / "docs" / "release.md").read_text()
TABLE = json.loads(probe.TABLE.read_text())
# Written out here so that dropping or renaming a check needs a change to this list too.
CHECKS = {
    "architecture-sweep": "Multi-architecture SASS/CUBIN sweep",
    "older-driver": "Older-driver / newer-NVRTC compatibility",
    "sanitizer": "Sanitizer checks",
    "multi-gpu": "Multi-GPU device and stream isolation",
}


def _row(check):
    gpus = ", ".join(f"`{gpu}`" for gpu in check["gpus"])
    gpus += "".join(f", `{gpu}` (advisory)" for gpu in check["advisory_gpus"])
    if check["blocked"]:
        runs = "BLOCKED"
    elif check["processes"]:
        runs = "probe processes " + ", ".join(f"`{p['name']}`" for p in check["processes"])
    else:
        runs = f"`{check['launcher']}`"
    return f"| {check['title']} | `{check['id']}` | {gpus} | {runs} |"


def _functions(path):
    return {node.name for node in ast.parse((REPO_ROOT / path).read_text()).body
            if isinstance(node, ast.FunctionDef)}


def _verify_mapping(table, release):
    """Raise unless the four documented checks, the table and the tests agree one to one."""
    assert {check["id"]: check["title"] for check in table["checks"]} == CHECKS
    assert len(table["checks"]) == len(CHECKS)
    section = release.split("### Custom CUDA verification matrix", 1)[1].split("\n## ", 1)[0]
    documented = re.findall(r"(?m)^\d+\. \*\*(.+?)\.\*\*", section)
    assert documented == [check["title"] for check in table["checks"]]
    rows = [line for line in section.splitlines() if line.startswith("| ") and "`" in line]
    assert rows == [_row(check) for check in table["checks"]]
    for check in table["checks"]:
        for process in check["processes"]:
            defined = set().union(*(_functions(path) for path in process["files"]))
            assert set(process["required"]) <= defined, f"{check['id']}/{process['name']}"


def test_the_four_checks_map_one_to_one():
    _verify_mapping(TABLE, RELEASE)


@pytest.mark.parametrize("index", range(len(CHECKS)))
def test_a_dropped_or_renamed_check_fails(index):
    title = TABLE["checks"][index]["title"]
    dropped = {**TABLE, "checks": TABLE["checks"][:index] + TABLE["checks"][index + 1:]}
    renamed = json.loads(json.dumps(TABLE))
    renamed["checks"][index]["id"] = "other"
    row = _row(TABLE["checks"][index])
    for table, release in (
        (dropped, RELEASE),
        (renamed, RELEASE),
        (TABLE, RELEASE.replace(f"**{title}.**", "**Other.**")),
        (TABLE, RELEASE.replace(row + "\n", "")),
    ):
        with pytest.raises(AssertionError):
            _verify_mapping(table, release)


def test_a_renamed_required_test_fails():
    table = json.loads(json.dumps(TABLE))
    table["checks"][0]["processes"][0]["required"] = ["test_renamed_away"]
    with pytest.raises(AssertionError):
        _verify_mapping(table, RELEASE)


def test_the_sweep_covers_the_launcher_devices_and_default_tests():
    sweep, _, sanitizer, multigpu = TABLE["checks"]
    assert sorted(sweep["gpus"] + sweep["advisory_gpus"]) == sorted(modal_cuda.GPUS)
    files = [path for process in sweep["processes"] for path in process["files"]]
    assert sorted(files) == sorted(modal_cuda.TESTS)
    assert set(sanitizer["gpus"]) <= set(cuda_audit.GPUS)
    assert set(multigpu["gpus"]) <= set(modal_cuda.CHOICES)


@pytest.mark.parametrize(("body", "expected"), (
    ("def test_needed():\n    pass\n", "passed"),
    ("import pytest\ndef test_needed():\n    pytest.skip('no device')\n", "skipped"),
    ("def test_needed():\n    assert False\n", "failed"),
    ("def test_renamed():\n    pass\n", "missing"),
    ("import pytest\n@pytest.mark.parametrize('x', [0, 1])\ndef test_needed(x):\n"
     "    if x:\n        pytest.skip('one variant')\n", "skipped"),
))
def test_a_probe_process_passes_only_if_the_required_test_ran(tmp_path, body, expected):
    (tmp_path / "test_planted.py").write_text(body + "def test_other():\n    pass\n")
    spec = {"name": "planted", "files": ["test_planted.py"], "select": "", "required": ["test_needed"]}
    result = probe.run_process(spec, tmp_path)
    assert result["required"] == {"test_needed": expected}
    assert result["ok"] == (expected == "passed")


def test_the_probe_runs_both_processes_and_refuses_a_blocked_check(monkeypatch, capsys):
    seen = []

    def fake(spec, root):
        seen.append(spec["name"])
        return {"name": spec["name"], "ok": spec["name"] != "cupti"}

    monkeypatch.setattr(probe, "run_process", fake)
    assert probe.main(["--check", "multi-gpu"]) == 1
    assert seen == ["cupti", "isolation"]
    record = capsys.readouterr().out.split("GPU_PROBE ", 1)[1]
    assert json.loads(record)["ok"] is False
    assert probe.main(["--check", "older-driver"]) == 2
    assert probe.main(["--check", "renamed"]) == 2
    assert seen == ["cupti", "isolation"]


def test_the_launcher_runs_the_probe_in_one_sandbox(monkeypatch, tmp_path):
    calls = []
    sandbox = SimpleNamespace(
        object_id="fake", terminate=lambda: calls.append("terminated"),
        exec=lambda *command: calls.append(command) or SimpleNamespace(stdout=[], wait=lambda: 0))
    image = SimpleNamespace()
    image.env = image.pip_install = image.add_local_file = lambda *a, **k: image
    class Running:
        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

    fake = SimpleNamespace(
        __version__="fake", enable_output=Running,
        App=lambda name: SimpleNamespace(run=Running, app_id="fake"),
        Image=SimpleNamespace(from_registry=lambda name: image),
        Sandbox=SimpleNamespace(create=lambda *a, **k: sandbox))
    monkeypatch.setitem(sys.modules, "modal", fake)
    args = SimpleNamespace(gpu="L40S:2", commit="0" * 40, exports="", probe="multi-gpu")
    assert modal_cuda.modal_run(args, tmp_path / "source.tar.gz", ["--check", "multi-gpu"]) == 0
    (shell, flag, script, name, *arguments), end = calls
    assert script.endswith('exec python -u tools/gpu_release/probe.py "$@"')
    assert "EXPECTED_GPU=" in script and "-m pytest" not in script
    assert arguments == ["--check", "multi-gpu"] and end == "terminated"


@pytest.mark.parametrize("flags", (["--gpu", "none"], ["--platform", "hf"], ["--", "tests/test_cuda.py"]))
def test_the_launcher_refuses_a_probe_it_cannot_run(flags, monkeypatch):
    monkeypatch.setattr(modal_cuda, "stage", lambda *_: pytest.fail("staged"))
    monkeypatch.setattr(sys, "argv", ["modal_cuda.py", "--commit", "0" * 40, "--probe", "multi-gpu", *flags])
    with pytest.raises(SystemExit) as refusal:
        modal_cuda.main()
    assert refusal.value.code == 2


def test_the_go_dispatcher():
    """Hosted CI has Go; a devbox without it skips, and `make dispatch-test` runs these there."""
    go = shutil.which("go")
    if go is None:
        if os.environ.get("GITHUB_ACTIONS"):
            pytest.fail("hosted CI must run the dispatcher tests")
        pytest.skip("Go is not installed")
    subprocess.run([go, "test", "./..."], cwd=REPO_ROOT / "tools" / "gpu_release", check=True,
                   env={**os.environ, "GOTOOLCHAIN": "local", "GOFLAGS": "-mod=readonly"})
