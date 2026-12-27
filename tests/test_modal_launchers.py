"""Check the spend safeguards of our Modal launchers against a stand-in for Modal."""

from argparse import Namespace
from contextlib import contextmanager, nullcontext
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tools import cuda_audit, modal_cuda, modal_fsd50k, multigpu_audit
from tools.pyohrli_fuzz import modal_fuzz

ARCHIVE, MANIFEST = Path("source.tar.gz"), Path("subset.json")


def _fake_modal(monkeypatch, output):
    """Record the image steps, the sandbox requests and what each sandbox was told."""
    log = SimpleNamespace(image=[], created=[], executed=[], terminated=0, apps=[])

    class Image:
        def from_registry(self, name, **_):
            log.image.append(("from_registry", name))
            return self

        def __getattr__(self, step):
            def record(*args, **kwargs):
                log.image.append((step, *args, *kwargs.values()))
                return self

            return record

    class Sandbox:
        object_id = "sb"

        def exec(self, *argv, **_):
            log.executed.append(argv)
            return SimpleNamespace(stdout=output, wait=lambda: 7)

        def terminate(self):
            log.terminated += 1

    class App:
        app_id = "ap"

        def __init__(self, name):
            log.apps.append(name)

        @contextmanager
        def run(self):
            # modal 1.7.0 swallows Ctrl-C: runner.py, _run_app, `except KeyboardInterrupt`.
            try:
                yield
            except KeyboardInterrupt:
                pass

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


RUNS = {name: launcher[0] for name, launcher in LAUNCHERS.items()} | {
    "modal_cuda": lambda: modal_cuda.modal_run(Namespace(gpu="T4", commit="c" * 40, exports=""), ARCHIVE, ["t"]),
    "multigpu_audit": lambda: multigpu_audit.modal_run(
        Namespace(gpu="L4:2", timeout=60, cells="p0_3", run_pytest=None, check_dist=False), ARCHIVE, "commit=c"),
    "modal_fuzz": lambda: modal_fuzz.run_modal(modal_fuzz.parse_args([]), Path("staged"), "c" * 40),
}


@pytest.mark.parametrize("launcher", RUNS)
def test_an_interrupted_run_terminates_the_sandbox_and_does_not_pass(launcher, monkeypatch):
    def interrupted():
        yield "line\n"
        raise KeyboardInterrupt

    log = _fake_modal(monkeypatch, interrupted())
    with pytest.raises(KeyboardInterrupt):
        RUNS[launcher]()
    assert log.terminated == 1


@pytest.mark.parametrize("launcher", RUNS)
def test_an_interrupt_before_the_sandbox_exists_does_not_pass(launcher, monkeypatch):
    def create(*_, **__):
        raise KeyboardInterrupt

    _fake_modal(monkeypatch, [])
    monkeypatch.setattr(sys.modules["modal"].Sandbox, "create", create)
    with pytest.raises(KeyboardInterrupt):
        RUNS[launcher]()


def test_both_platforms_export_the_probes_before_the_worker_uses_them(monkeypatch):
    log = _fake_modal(monkeypatch, ["line\n"])
    RUNS["modal_cuda"]()
    ((_, _, modal_script, *_),) = log.executed
    job = modal_cuda.hf_command(Namespace(flavor="t4-small", commit="c" * 40, exports=""), ["t"])
    for script in (modal_script, job[job.index("-c") + 1]):
        assert script.endswith(modal_cuda.WORKER)
        assert modal_cuda.PROBES in script.removesuffix(modal_cuda.WORKER)
    # The worker runs each probe by name, so an unset name would run nothing and pass.
    show = "import os; print(os.environ['ENVIRONMENT_PROBE'] + os.environ['PYTEST_PROBE'], end='')"
    command = ["sh", "-c", modal_cuda.PROBES + shlex.join([sys.executable, "-c", show])]
    assert subprocess.run(command, capture_output=True, text=True).stdout == modal_cuda.ENVIRONMENT + modal_cuda.PYTEST
    assert all(f'"${name}"' in modal_cuda.WORKER for name in ("ENVIRONMENT_PROBE", "PYTEST_PROBE"))


def test_fuzz_launcher_limits_what_the_sandbox_can_use(monkeypatch):
    log = _fake_modal(monkeypatch, ["line\n"])
    assert RUNS["modal_fuzz"]() == 7
    ((_, kwargs),) = log.created
    assert (kwargs["cpu"], kwargs["memory"]) == ((16, 16), (32768, 32768))


@pytest.mark.parametrize("tests, code", ((["skips"], 1), (["passes", "skips"], 0), (["passes", "fails"], 1), ([], 5)))
def test_a_run_that_only_skips_does_not_pass(tests, code, tmp_path, monkeypatch):
    bodies = {"passes": "pass", "skips": "pytest.skip('no GPU')", "fails": "assert False"}
    path = tmp_path / "test_selected.py"
    path.write_text("import pytest\n" + "".join(f"def test_{name}(): {bodies[name]}\n" for name in tests))
    pytest_step = modal_cuda.WORKER.rsplit("; ", 1)[1].replace("python", shlex.quote(sys.executable), 1)
    command = ["sh", "-c", modal_cuda.PROBES + pytest_step, "worker", str(path)]
    assert subprocess.run(command, cwd=tmp_path, capture_output=True).returncode == code
    monkeypatch.setattr(multigpu_audit, "_verify_two_distinct_gpus", dict)
    assert multigpu_audit.run_worker([], run_pytest=str(path)) == bool(code)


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


FSD50K_STUDY = Path(__file__).parents[1] / "experiments/real-audio/fsd50k_modal.py"


@pytest.mark.parametrize("flags", (
    ["--run"], ["--run", "--protocol", "https://example.org/"], ["--check", "--max-cost", "26"], ["--check", "--max-cost", "0"], []))
def test_the_fsd50k_study_needs_a_published_protocol_and_a_bounded_cost(flags, monkeypatch):
    study = runpy.run_path(str(FSD50K_STUDY))
    monkeypatch.setattr(modal_cuda, "stage", lambda *_: pytest.fail("staged"))
    monkeypatch.setattr(sys, "argv", [str(FSD50K_STUDY), "--commit", "0" * 40, *flags])
    with pytest.raises(SystemExit) as refusal:
        study["main"]()
    assert refusal.value.code == 2


def test_the_fsd50k_study_stops_before_it_passes_its_cost_limit():
    budget = runpy.run_path(str(FSD50K_STUDY))["Budget"](1.0)
    budget.add(3600, 0.5 / 3600)
    budget.check(0.4)
    with pytest.raises(SystemExit, match="stopped"):
        budget.check(0.5)
