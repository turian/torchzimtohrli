"""Check the spend safeguards of our Modal launchers against a stand-in for Modal."""

from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from tools import cuda_audit, modal_cuda, modal_fsd50k, multigpu_audit

ARCHIVE, MANIFEST = Path("source.tar.gz"), Path("subset.json")


def _fake_modal(monkeypatch, output):
    """Record the image steps, the sandbox requests and what each sandbox was told."""
    log = SimpleNamespace(image=[], created=[], executed=[], terminated=0, apps=[])

    class Image:
        def from_registry(self, name):
            log.image.append(("from_registry", name))
            return self

        def __getattr__(self, step):
            def record(*args, **kwargs):
                log.image.append((step, *args, *kwargs.values()))
                return self

            return record

    class Sandbox:
        object_id = "sb"

        def exec(self, *argv):
            log.executed.append(argv)
            return SimpleNamespace(stdout=output, wait=lambda: 7)

        def terminate(self):
            log.terminated += 1

    class App:
        app_id = "ap"

        def __init__(self, name):
            log.apps.append(name)

        def run(self):
            return nullcontext()

    def create(*args, **kwargs):
        log.created.append((args, kwargs))
        return Sandbox()

    modal = SimpleNamespace(
        __version__="1.7.0", Image=Image(), App=App, enable_output=nullcontext,
        Sandbox=SimpleNamespace(create=create),
    )
    monkeypatch.setitem(sys.modules, "modal", modal)
    return log


def _audit():
    args = Namespace(gpu="L4", timeout=600, commit="c" * 40, skip_cpp=True)
    return cuda_audit.modal_run(args, ARCHIVE)


def _fsd50k():
    args = Namespace(commit="c" * 40, manifest=MANIFEST)
    return modal_fsd50k.run(args, ARCHIVE, ["--limit", "two words"])


LAUNCHERS = {
    "cuda_audit": (
        _audit, "torchzimtohrli-cuda-audit", 600,
        "exec python -u tools/cuda_audit.py --worker --pyohrli-dir /opt/pyohrli --skip-cpp",
        "CUDA_AUDIT_MODAL app=ap sandbox=sb modal=1.7.0 gpu=L4 image={image} commit={commit}",
    ),
    "modal_fsd50k": (
        _fsd50k, "torchzimtohrli-fsd50k-observer", 900,
        "exec python -u tools/verification/observe_fsd50k.py /inputs/manifest.json "
        "--pyohrli-dir /opt/pyohrli --limit 'two words'",
        "app=ap sandbox=sb commit={commit} image={image}",
    ),
}


@pytest.mark.parametrize("launcher", LAUNCHERS)
def test_one_bounded_sandbox_runs_the_commit_and_is_terminated(launcher, monkeypatch, capsys):
    run, app, timeout, command, banner = LAUNCHERS[launcher]
    log = _fake_modal(monkeypatch, ["line\n"])
    assert run() == 7
    assert log.apps == [app] and log.terminated == 1
    ((args, kwargs),) = log.created
    assert args == ("sleep", str(timeout))
    assert {k: v for k, v in kwargs.items() if k not in ("app", "image")} == {
        "gpu": "L4", "cpu": (4, 4), "memory": (16384, 16384), "timeout": timeout,
    }
    assert log.executed == [("sh", "-c", (
        "set -eu; exec 2>&1; mkdir -p /tmp/repo; cd /tmp/repo; tar xzf /inputs/source.tar.gz; "
        "python -m pip install -q --no-deps --no-build-isolation --no-index -e .; " + command
    ))]
    assert capsys.readouterr().out == banner.format(image=cuda_audit.IMAGE, commit="c" * 40) + "\nline\n"
    steps = [step for step, *_ in log.image]
    assert steps == ["from_registry", "env", "run_commands", "pip_install", "run_commands", "add_local_file"] + (
        ["add_local_file"] if launcher == "modal_fsd50k" else [])
    assert log.image[0][1] == cuda_audit.IMAGE
    assert log.image[1][1] == {"PIP_BREAK_SYSTEM_PACKAGES": "1", "DEBIAN_FRONTEND": "noninteractive"}
    assert ("cuda-sanitizer-13-0" in log.image[2][1]) == (launcher == "cuda_audit")
    assert log.image[3][1:] == cuda_audit.PACKAGES
    assert log.image[4][1] == cuda_audit._BUILD_PYOHRLI_CMD
    assert log.image[5][1:] == (ARCHIVE, "/inputs/source.tar.gz")
    if launcher == "modal_fsd50k":
        assert log.image[6][1:] == (MANIFEST, "/inputs/manifest.json")


@pytest.mark.parametrize("launcher", LAUNCHERS)
def test_an_interrupted_run_still_terminates_the_sandbox(launcher, monkeypatch):
    def interrupted():
        yield "line\n"
        raise KeyboardInterrupt

    log = _fake_modal(monkeypatch, interrupted())
    with pytest.raises(KeyboardInterrupt):
        LAUNCHERS[launcher][0]()
    assert log.terminated == 1


def test_multigpu_audit_runs_the_archived_script_and_merges_its_errors(monkeypatch, capsys):
    log = _fake_modal(monkeypatch, ["line\n"])
    monkeypatch.setattr(multigpu_audit, "worktree_dirty", lambda: True)
    monkeypatch.setattr(modal_cuda, "stage", lambda *_: Path(__file__))
    commit = "c" * 40
    monkeypatch.setattr(sys, "argv", ["multigpu_audit.py", "--commit", commit, "--cells", "p0_3", "--run"])
    assert multigpu_audit.main() == 7
    assert log.terminated == 1 and log.created[0][1]["gpu"] == "L4:2" and log.created[0][1]["timeout"] == 480
    # Nothing but the commit's archive reaches the sandbox.
    assert [step[2] for step in log.image if step[0].startswith("add_local")] == ["/inputs/source.tar.gz"]
    ((_, _, script, *worker),) = log.executed
    assert script.startswith("set -eu; exec 2>&1; ")
    assert script.endswith('exec python -u tools/multigpu_audit.py "$@"')
    assert worker == ["worker", "--worker", "--cells", "p0_3"]
    assert f"commit={commit} worktree_dirty=true" in capsys.readouterr().out


@pytest.mark.parametrize("flags", (["--gpu", "H100:8"], ["--gpu", "L4"], ["--timeout", "901"], ["--timeout", "0"]))
def test_multigpu_audit_refuses_unbounded_spend(flags, monkeypatch):
    monkeypatch.setattr(modal_cuda, "stage", lambda *_: pytest.fail("staged"))
    monkeypatch.setattr(sys, "argv", ["multigpu_audit.py", "--commit", "0" * 40, *flags])
    with pytest.raises(SystemExit) as refusal:
        multigpu_audit.main()
    assert refusal.value.code == 2
