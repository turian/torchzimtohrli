"""Check what the shrinking Google search observes, with a stand-in for Google's program."""
import io
import hashlib
import json
import os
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
    """Return the scorer's own stages, with optional planted changes.

    `flips` says for which reference clips Google takes another path. We may then plant a false proof:
    `apart` moves Google's spectrogram, and `aligned` changes its score and path on ours.
    """
    ready_info = SimpleNamespace(compiler_version="stand-in")

    def __init__(self, shrink, change=0.0, flips=None, apart=0.0, aligned=(0.0, None), again=0.0, again_path=None):
        self.shrink, self.change, self.flips, self.apart = shrink, change, flips, apart
        self.aligned, self.again, self.again_path = aligned, again, again_path

    def answer(self, reference, estimate, change, path=None):
        row = self.shrink.stages(reference, estimate, "torch")[0]
        word = self.shrink.float32_to_hex(self.shrink.saved_cases.number(row["score"]) + change)
        return SimpleNamespace(dist_f32_hex=word, distance=self.shrink.saved_cases.number(word),
                               path_len=row["path_length"], path_sha256=path or row["path_sha256"])

    def eval_f32_files(self, reference, estimate, samples, *, est_samples=None, verify_distance=False, again=0.0):
        clips = [torch.from_numpy(np.fromfile(path, dtype="<f4")) for path in (reference, estimate)]
        assert [len(clip) for clip in clips] == [samples, est_samples or samples]
        self.sides = [self.shrink.frames(clip, "torch") for clip in clips]
        return self.answer(*self.sides, self.change + again, "0" * 64 if self.flips and self.flips(clips[0]) else None)

    def analyze_f32_files(self, reference, estimate, samples, est_samples):
        given = self.eval_f32_files(reference, estimate, samples, est_samples=est_samples, again=self.again)
        given.path_sha256 = self.again_path or given.path_sha256
        for path, side in zip((reference, estimate), self.sides):
            (side.numpy() + np.float32(self.apart)).tofile(f"{path}.spectrogram")
        return given

    def eval_spectra_files(self, reference, estimate, *steps):
        change, path = self.aligned if self.flips else (self.change, None)
        return self.answer(*(torch.from_numpy(np.fromfile(file, dtype="<f4").reshape(1, n, 128))
                             for file, n in zip((reference, estimate), steps, strict=True)), change, path)


# Each of these fails to prove a near tie.
FALSE_PROOFS = {
    "another path": {"aligned": (0.0, "1" * 64)}, "another score": {"aligned": (2e-6, None)},
    "wrong spectrogram": {"apart": 2e-3}, "nonfinite spectrogram": {"apart": float("nan")}, "unrepeated score": {"again": 2e-6},
    "unrepeated path": {"again_path": "2" * 64},
}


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


def observe(tools, tmp_path, surface, **planted):
    out = io.StringIO()
    observer = tools.shrink.Observer(Google(tools.shrink, **planted), tmp_path, ["cpu/torch"], out)
    record = observer.compare(surface, RECIPES[surface])
    assert "error" not in record
    return observer, record, [json.loads(line) for line in out.getvalue().splitlines()]


def everywhere(clip):
    return True


@pytest.mark.parametrize("surface", ["short", "boundary", "unequal", "channels", "views"])
def test_a_proven_near_tie_is_set_aside_with_its_proof(tools, tmp_path, surface):
    observer, record, saved = observe(tools, tmp_path, surface, flips=everywhere, change=3e-4, apart=5e-4)
    assert not tools.shrink.differs(record, 1e-6)
    assert saved == [] and observer.cases == 0
    # The last line is the only record of it, and holds what the verifier needs to judge the proof.
    observer.worker.unexpected_restart_count = 0
    observer.finish()
    footer = json.loads(observer.out.getvalue())
    assert footer == {"complete": True, "cases": 0, "near_ties": [record], "worker_restarts": 0}
    assert [proof["channel"] for proof in record["near_ties"]] == list(range(record["shapes"][0][0]))
    assert record["channels_sha256"] == [
        hashlib.sha256(np.array([len(a), len(b)], "<u8").tobytes() + a.tobytes() + b.tobytes()).hexdigest()
        for a, b in zip(*tools.shrink.waveforms(RECIPES[surface]))]
    for proof, row, google in zip(record["near_ties"], record["torch"]["cpu/torch"], record["google"], strict=True):
        assert proof["google_again"] == google and google["path_sha256"] == "0" * 64
        assert proof["google_from_our_spectrograms"] == {key: row[key] for key in google}
        assert proof["spectrogram_difference"] == pytest.approx(5e-4, rel=0.01)


@pytest.mark.parametrize("planted", FALSE_PROOFS.values(), ids=FALSE_PROOFS)
def test_a_false_proof_leaves_a_difference(tools, tmp_path, planted):
    observer, record, saved = observe(tools, tmp_path, "boundary", flips=everywhere, **planted)
    assert tools.shrink.differs(record, 1e-6) and saved == [record] and not observer.near_ties


def test_a_near_tie_hides_no_other_difference(tools, tmp_path):
    first = torch.from_numpy(tools.shrink.waveforms(RECIPES["channels"])[0][0].copy())
    # The other channels keep our path but not our score.
    observer, record, saved = observe(tools, tmp_path, "channels", flips=lambda clip: torch.equal(clip, first), change=1e-4)
    assert [proof["channel"] for proof in record["near_ties"]] == [0]
    assert tools.shrink.differs(record, 1e-6) and saved == [record] and not observer.near_ties
    # A looser threshold continues the search but still saves the difference.
    assert not tools.shrink.differs(observer.compare("channels", RECIPES["channels"], threshold=1e-3), 1e-3)
    assert observer.cases == 2 and not observer.near_ties


def test_each_kind_sets_aside_near_ties_on_three_inputs(tools, tmp_path):
    observer, _, _ = observe(tools, tmp_path, "channels", flips=everywhere)

    def aside(surface, **changes):
        before = observer.cases, len(observer.near_ties)
        record = observer.compare(surface, RECIPES[surface] | changes)
        near = len(observer.near_ties) > before[1]
        assert near == (observer.cases == before[0]) == (not tools.shrink.differs(record, 1e-6))
        return near

    assert aside("channels", seed=6) and aside("channels", seed=7)
    assert not aside("channels", seed=8)
    # An earlier input may come back, also with fewer channels. A new channel beside its own makes a new input.
    assert aside("channels", channels=2) and aside("channels", seed=5 + 7919, channels=2)
    assert not aside("channels", seed=5 + 7919)
    # Another kind has its own limit. Its clips have another length, so none of them came before.
    # A shared reference does not make them one input.
    assert all(aside("short", noise=noise) for noise in (0.1, 0.2, 0.3)) and not aside("short", noise=0.4)
    assert len({record["samples_sha256"][0] for record in observer.near_ties if record["surface"] == "short"}) == 1
    # The last line names every input that we set aside, because nothing else does.
    observer.worker.unexpected_restart_count = 0
    observer.finish()
    footer = json.loads(observer.out.getvalue().splitlines()[-1])
    assert footer["near_ties"] == observer.near_ties and len(observer.near_ties) == 8


@pytest.mark.parametrize("surface, wrong", [("boundary", 0), ("channels", 0), ("channels", 2)])
def test_a_near_tie_is_saved_if_our_two_public_calls_differ(tools, tmp_path, monkeypatch, surface, wrong):
    public = tools.shrink.public

    def differ(*arguments):
        rows = public(*arguments)
        rows[wrong]["details_score"] = "3f800000"
        return rows

    monkeypatch.setattr(tools.shrink, "public", differ)
    observer, record, saved = observe(tools, tmp_path, surface, flips=everywhere)
    assert record["near_ties"] and saved == [record] and not observer.near_ties


def test_a_near_tie_hides_no_accepted_unequal_lengths(tools, tmp_path, monkeypatch):
    monkeypatch.setattr(tools.shrink.Observer, "refusal", staticmethod(lambda *arguments: None))
    observer, record, saved = observe(tools, tmp_path, "unequal", flips=everywhere)
    assert record["near_ties"] and saved == [record] and not observer.near_ties
    assert tools.shrink.differs(record, 1e-6)


def test_a_supplied_spectrogram_has_no_near_tie(tools, tmp_path):
    """Both programs start from the same values there, so another path is a difference."""
    observer = tools.shrink.Observer(
        Google(tools.shrink, flips=everywhere, aligned=(0.0, "1" * 64)), tmp_path, ["cpu/torch"], io.StringIO())
    observer.excuses["spectra"] = SimpleNamespace(excuse=lambda *arguments: (True, {}))
    record = observer.compare("spectra", RECIPES["spectra"])
    assert "error" not in record and "near_ties" not in record and tools.shrink.differs(record, 1e-6)


@pytest.mark.parametrize("side", [0, 1])
def test_a_nonfinite_score_needs_no_proof(tools, tmp_path, side):
    import fuzz_driver

    scores = [fuzz_driver.EvalSnapshot(value, 2, "0" * 64) for value in (0.25, 0.25)]
    scores[side] = fuzz_driver.EvalSnapshot(float("nan"), 2, "0" * 64)
    clips = np.zeros((1, 564), dtype="<f4")
    # Without a worker, any call of Google's program would raise an error.
    assert fuzz_driver.NearTies(None, tmp_path).excuse(clips, clips, 0, *scores) == (False, {})


@pytest.mark.parametrize("behind", [False, True], ids=["alone", "before a real difference"])
def test_the_search_continues_past_a_near_tie(tools, tmp_path, behind):
    """The first input is a near tie. Behind it, a wrong score needs more than 1,000 samples."""
    st = pytest.importorskip("hypothesis").strategies
    seen = []

    class Later(Google):
        def eval_f32_files(self, reference, estimate, samples, **options):
            clip = Path(reference).read_bytes()
            if not seen:
                seen.append(clip)
            self.change = 1e-4 if behind and clip != seen[0] and samples > 1000 else 0.0
            return super().eval_f32_files(reference, estimate, samples, **options)

    google, out = Later(tools.shrink, flips=lambda clip: clip.numpy().tobytes() == seen[0]), io.StringIO()
    observer = tools.shrink.Observer(google, tmp_path, ["cpu/torch"], out)
    strategy = st.fixed_dictionaries({key: st.just(value) for key, value in SOUND.items()} | {"samples": st.integers(1, 1700)})
    found = tools.shrink.search(observer, "boundary", strategy, examples=30, seed=1, threshold=1e-6)
    saved = [json.loads(line) for line in out.getvalue().splitlines()]
    wrong = [record for record in saved if tools.shrink.differs(record, 1e-6)]
    assert found == bool(wrong) == behind
    if behind:
        assert wrong[-1]["recipe"]["samples"] == 1001
    else:
        assert len(saved) > 5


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
        launcher.fetch_observations(failed, args.output, ["scorer", "tie"])
        return 1

    staged = SimpleNamespace(staged_source_sha256="", repo_sha256="", harness_sha256="",
                             includes_git_metadata=False, overlaid_files=())
    monkeypatch.setattr(launcher, "validate_cli_args", lambda args: "a" * 40)
    monkeypatch.setattr(launcher, "stage_inputs", lambda *_, **__: staged)
    monkeypatch.setattr(launcher, "run_modal", search)
    output.mkdir()
    # We also search a changed copy of the scorer, here one with another tie rule.
    (tmp_path / "changed/tie/torchzimtohrli").mkdir(parents=True)
    old = [output / "scorer.jsonl", output / "tie.jsonl"]
    for path in old:
        path.write_text("old")
    arguments = ["--mode", "shrink", "--output", str(output), "--mutants", str(tmp_path / "changed")]
    assert launcher.main(arguments) == 0  # A dry run searches nothing and removes nothing.
    assert [path.read_text() for path in old] == ["old"] * 2
    assert launcher.main([*arguments, "--run"]) == 1
    assert not list(output.iterdir())


def test_a_failed_campaign_leaves_no_old_report(tools, tmp_path):
    import fuzz_driver

    report = tmp_path / "report.json"
    report.write_text("old")
    with pytest.raises(OSError):
        fuzz_driver.main(["--worker-bin", str(tmp_path / "missing"), "--output-json", str(report)])
    assert report.read_text() == ""
    # The worker itself is no report, also under another name.
    worker = tmp_path / "worker"
    worker.write_text("program")
    os.link(worker, tmp_path / "same")
    with pytest.raises(SystemExit):
        fuzz_driver.main(["--worker-bin", str(worker), "--output-json", str(tmp_path / "same")])
    assert worker.read_text() == "program"
