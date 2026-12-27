"""Check what the shrinking Google search observes, with a stand-in for Google's program."""
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

# CI runs the suite with and without TorchMetrics. These checks need only one of the two runs.
pytest.importorskip("torchmetrics")
HARNESS = Path(__file__).resolve().parents[1] / "tools/pyohrli_fuzz"
SOUND = dict(family="broadband_noise", seed=5, amp=0.5, freq_hz=440.0, shift=3, noise=0.2, samples=1129)
RECIPES = {
    "short": SOUND | {"samples": 563},
    "boundary": SOUND,
    "unequal": SOUND | {"estimate_samples": 1700},
    "channels": SOUND | {"channels": 3},
    "views": SOUND | {"channels": 2, "layout": "every_other_sample"},
    "spectra": {"seed": 3, "steps": [6, 4], "frames": 2, "scale": 1.0, "nudges": 2},
}


@pytest.fixture(scope="module")
def tools():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(HARNESS)
        import modal_fuzz
        import shrink

        yield SimpleNamespace(shrink=shrink, launcher=modal_fuzz)


class Google:
    """Return the scorer's own stages, with an optional planted change of the score."""

    def __init__(self, shrink, change=0.0):
        self.shrink, self.change = shrink, change

    def answer(self, reference, estimate):
        row = self.shrink.stages(reference, estimate, "torch")[0]
        score = self.shrink.saved_cases.number(row["score"]) + self.change
        return SimpleNamespace(dist_f32_hex=self.shrink.float32_to_hex(score),
                               path_len=row["path_length"], path_sha256=row["path_sha256"])

    def eval_f32_files(self, reference, estimate, samples, *, est_samples, verify_distance):
        clips = [torch.from_numpy(np.fromfile(path, dtype="<f4")) for path in (reference, estimate)]
        assert [len(clip) for clip in clips] == [samples, est_samples]
        return self.answer(*(self.shrink.frames(clip, "torch") for clip in clips))

    def eval_spectra_files(self, reference, estimate, *steps):
        return self.answer(*(torch.from_numpy(np.fromfile(path, dtype="<f4").reshape(1, n, 128))
                             for path, n in zip((reference, estimate), steps, strict=True)))


@pytest.mark.parametrize("surface", RECIPES)
def test_each_surface_is_observed_and_a_wrong_score_is_noticed(tools, tmp_path, surface):
    out = io.StringIO()
    observer = tools.shrink.Observer(Google(tools.shrink), tmp_path, ["cpu/torch"], out)
    record = observer.compare(surface, RECIPES[surface])
    assert "error" not in record
    assert not tools.shrink.differs(record, 1e-6)
    assert json.loads(out.getvalue()) == record
    # A saved recipe rebuilds the same samples.
    assert observer.compare(surface, json.loads(json.dumps(record["recipe"]))) == record
    observer.worker.change = 1e-4
    assert tools.shrink.differs(observer.compare(surface, RECIPES[surface]), 1e-6)


def test_an_error_is_saved_by_type_and_counts_as_a_difference(tools, tmp_path):
    out = io.StringIO()
    observer = tools.shrink.Observer(None, tmp_path, ["cpu/torch"], out)
    record = observer.compare("short", RECIPES["short"])
    assert record["error"] == "AttributeError" and tools.shrink.differs(record, 1e-6)
    assert json.loads(out.getvalue()) == record


def test_every_layout_is_not_contiguous_and_holds_the_signal(tools):
    signal = np.random.default_rng(1).uniform(-1, 1, (3, 50)).astype(np.float32)
    signal[:] = signal[:1]  # The repeated layout holds one channel.
    for layout in tools.shrink.LAYOUTS:
        viewed = tools.shrink.view(signal, layout, "cpu")
        assert not viewed.is_contiguous()
        assert np.array_equal(viewed.numpy(), signal)


def test_the_launcher_searches_every_changed_copy_and_saves_all_observations(tools, tmp_path):
    launcher = tools.launcher
    for name in ("tie", "window"):
        (tmp_path / "changed" / name / "torchzimtohrli").mkdir(parents=True)
    args = launcher.parse_args(["--mode", "shrink", "--output", str(tmp_path / "out"),
                                "--mutants", str(tmp_path / "changed")])
    names = launcher.mutant_names(args.mutants)
    assert names == ["tie", "window"]
    script = launcher.build_shrink_script(args, "a" * 40, names)
    assert script.count("shrink.py") == 3
    assert all(f"PYTHONPATH=/inputs/mutants/{name} " in script for name in names)
    sandbox = SimpleNamespace(exec=lambda *command: SimpleNamespace(
        stdout=io.StringIO(command[1]), wait=lambda: int("window" in command[1])))
    launcher.fetch_observations(sandbox, args.output, ["scorer", *names])
    assert sorted(path.name for path in args.output.iterdir()) == ["scorer.jsonl", "tie.jsonl"]
    assert (args.output / "tie.jsonl").stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("arguments", (["--mode", "shrink"], ["--output", "x"], ["--mutants", "x"]))
def test_the_launcher_refuses_incomplete_search_options(tools, arguments):
    with pytest.raises(ValueError):
        tools.launcher.validate_cli_args(tools.launcher.parse_args(arguments))


def test_a_failed_search_leaves_no_old_observations(tools, tmp_path, monkeypatch):
    launcher, output = tools.launcher, tmp_path / "out"
    failed = SimpleNamespace(exec=lambda *command: SimpleNamespace(stdout=io.StringIO(), wait=lambda: 1))

    def search(args, *_, **__):
        launcher.fetch_observations(failed, args.output, ["scorer"])
        return 1

    staged = SimpleNamespace(staged_source_sha256="", repo_sha256="", harness_sha256="",
                             includes_git_metadata=False, overlaid_files=())
    monkeypatch.setattr(launcher, "validate_cli_args", lambda args: "a" * 40)
    monkeypatch.setattr(launcher, "stage_inputs", lambda *_, **__: staged)
    monkeypatch.setattr(launcher, "run_modal", search)
    output.mkdir()
    (output / "scorer.jsonl").write_text("old")
    arguments = ["--mode", "shrink", "--output", str(output)]
    assert launcher.main(arguments) == 0  # A dry run searches nothing and removes nothing.
    assert (output / "scorer.jsonl").read_text() == "old"
    assert launcher.main([*arguments, "--run"]) == 1
    assert not list(output.iterdir())


def test_a_failed_campaign_leaves_no_old_report(tools, tmp_path):
    import fuzz_driver

    report = tmp_path / "report.json"
    report.write_text("old")
    with pytest.raises(OSError):
        fuzz_driver.main(["--worker-bin", str(tmp_path / "missing"), "--output-json", str(report)])
    assert report.read_text() == ""
