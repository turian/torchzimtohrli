"""Check that a saved Google comparison replays exactly, with a stand-in for Google's program."""
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from test_branch_campaign import keep_short
import test_shrink_search

# CI runs the suite with and without TorchMetrics. These checks need only one of the two runs.
pytest.importorskip("torchmetrics")
TOOLS = Path(__file__).resolve().parents[1] / "tools"


@pytest.fixture(scope="module")
def tools():
    with pytest.MonkeyPatch.context() as patch:
        for name in ("pyohrli_fuzz", "weekly"):
            patch.syspath_prepend(TOOLS / name)
        import branches
        import fuzz_driver
        import replay
        import saved_cases
        import shrink

        keep_short(patch, branches)
        yield SimpleNamespace(branches=branches, driver=fuzz_driver, replay=replay, saved=saved_cases, shrink=shrink)


STEREO = dict(family="repeated_segments", samples=2256, channels=2, seed=11, amp=0.8, freq_hz=1000.1, shift=3,
              noise_level=0.1, asymmetric_right_mode="degraded")


class Google:
    """Return the scorer's own result, with an optional planted change."""
    ready_info = SimpleNamespace(compiler_version="stand-in")

    def __init__(self, tools, change=0.0):
        self.tools, self.change = tools, change

    def eval_f32_files(self, reference, estimate, samples, *, verify_distance=False):
        pair = (np.fromfile(path, dtype="<f4") for path in (reference, estimate))
        value, length, path, _ = self.tools.branches.score(*pair)
        value = float(np.float32(value + self.change))
        return SimpleNamespace(dist_f32_hex=self.tools.driver.float32_to_hex(value), distance=value,
                               path_len=length, path_sha256=path)


def compare(tools, tmp_path, monkeypatch, change):
    """Run one stereo case through the older campaign's comparison and return what it saved."""
    path = tmp_path / "cases"
    monkeypatch.setenv(tools.saved.FILE, str(path))
    cases = tools.driver._start_cases("short", Google(tools), "commit")
    stats = tools.driver._new_stats(cases)
    pair = tools.driver._make_waveform_pair(**STEREO)
    tools.driver._evaluate_pair(Google(tools, change), tmp_path, *pair, case_label="short_0", family=STEREO["family"],
                                has_cuda=False, run_eager=True, abs_tol=1e-6, stats=stats, recipe=STEREO)
    summary = cases.finish()
    monkeypatch.delenv(tools.saved.FILE)
    return tools.saved.read(path.read_text()), summary


def test_a_failing_stereo_case_replays_and_passes_once_repaired(tools, tmp_path, monkeypatch, capsys):
    (record,), summary = compare(tools, tmp_path, monkeypatch, 2e-6)
    assert record["failed"] and record["recipe"] == STEREO and len(record["results"]) == 2
    assert summary["compared"] == 2 and summary["failed_inputs"] == 1
    assert tools.replay.replay_all([record]) == 1
    assert "identical to the saved one" in capsys.readouterr().out
    repaired_path = tmp_path / "repaired"
    repaired_path.mkdir()
    # Without the planted change, the same recipe passes.
    (repaired,), _ = compare(tools, repaired_path, monkeypatch, 0.0)
    assert not repaired["failed"]
    assert tools.replay.replay_all([repaired]) == 0


def test_a_replay_refuses_other_samples_and_an_empty_file(tools, tmp_path, monkeypatch, capsys):
    (record,), _ = compare(tools, tmp_path, monkeypatch, 0.0)
    record["recipe"] = {**STEREO, "seed": 12}
    assert tools.replay.replay_all([record]) == 2
    assert "rebuilt samples differ" in capsys.readouterr().out
    assert tools.replay.replay_all(tools.saved.read("no record here")) == 2


NAN = float("nan")


def nan_alone(tools, patch):
    """Return a nonfinite score only when one channel is scored by itself."""
    real = tools.driver._torch_eval_channel_with_path
    patch.setattr(tools.driver, "_torch_eval_channel_with_path",
                  lambda *a, **k: replace(real(*a, **k), distance=NAN))


def nan_in(reduction):
    def plant(tools, patch):
        from torchzimtohrli import _api
        real = _api.distance
        patch.setattr(_api, "distance", lambda *a, **k: real(*a, **k) * (NAN if k.get("reduction") == reduction else 1))
    return plant


def nan_in_batch(tools, patch):
    from torchzimtohrli import functional
    real = functional.zimtohrli
    patch.setattr(functional, "zimtohrli", lambda x, *a, **k: real(x, *a, **k) * (NAN if x.ndim > 1 else 1))


def nan_in_probe(side):
    def plant(tools, patch):
        real = tools.driver._classify_channel_divergence

        def classify(*args, **kwargs):
            result, snap = real(*args, **kwargs)
            probe = {"cpp_dist": 0.0, "torch_dist": 0.0, "abs_diff": NAN, side: NAN}
            return replace(result, probes=[probe]), snap
        patch.setattr(tools.driver, "_classify_channel_divergence", classify)
    return plant


@pytest.mark.parametrize("plant,change", [
    (lambda tools, patch: None, NAN), (nan_alone, 0.0), (nan_in("none"), 0.0), (nan_in("mean"), 0.0),
    (nan_in("rms"), 0.0), (nan_in_batch, 0.0), (nan_in_probe("cpp_dist"), 2e-6), (nan_in_probe("torch_dist"), 2e-6),
], ids=["google", "alone", "none", "mean", "rms", "batch", "google probe", "our probe"])
def test_any_nonfinite_score_withholds_the_input(tools, tmp_path, monkeypatch, plant, change):
    with monkeypatch.context() as patch:
        plant(tools, patch)
        records, summary = compare(tools, tmp_path, patch, change)
    assert records == [] and summary["withheld"] == summary["failed_inputs"] == 1
    assert str(STEREO["freq_hz"]) not in (tmp_path / "cases").read_text()


@pytest.mark.parametrize("distance,saved,withheld", [(NAN, 0, 1), (None, 0, 1), (1.0, 1, 0)],
                         ids=["nonfinite", "crash", "finite"])
def test_a_failure_while_shortening_reports_counts_and_hides_the_longer_case(
        tools, tmp_path, monkeypatch, distance, saved, withheld):
    calls = 0

    def google(ref, est):
        nonlocal calls
        calls += 1
        value, length, path, _ = tools.branches.score(ref, est)
        if calls > 60:
            if distance is None:
                raise RuntimeError("worker stopped")
            value = distance
        return SimpleNamespace(distance=value, path_len=length, path_sha256=path)

    path = tmp_path / "cases"
    monkeypatch.setenv(tools.saved.FILE, str(path))
    with pytest.raises((SystemExit, RuntimeError)):
        tools.branches.campaign(google, 20261224, 60)
    (summary,) = tools.saved.counts(path.read_text())
    assert calls == 61 and summary["compared"] == 60 + (distance is not None) and summary["withheld"] == withheld
    records = tools.saved.read(path.read_text())
    assert len(records) == saved and all(record["failed"] for record in records)


def judge(tools, tmp_path, monkeypatch, recipes=(dict(STEREO, channels=1),), excuse=True, **planted):
    """Compare each recipe in one stage, while Google takes another path on every input unless we plant `flips`."""
    path = tmp_path / "cases"
    path.unlink(missing_ok=True)
    monkeypatch.setenv(tools.saved.FILE, str(path))
    google = test_shrink_search.Google(tools.shrink, **{"flips": test_shrink_search.everywhere} | planted)
    with tools.driver._start_cases("short", google, "commit") as cases:
        stats, near_ties = tools.driver._new_stats(cases), tools.driver.NearTies(google, tmp_path)
        for recipe in recipes:
            tools.driver._evaluate_pair(
                google, tmp_path, *tools.driver._make_waveform_pair(**recipe), case_label="short_0", family="", has_cuda=False,
                run_eager=True, abs_tol=1e-6, stats=stats, recipe=recipe, near_ties=near_ties if excuse else None)
    summary = cases.summary
    return tools.saved.read(path.read_text()), (summary["failed_inputs"], summary["excused_tie_flips"], summary["withheld"]), summary


# A near tie may change the score by more than the threshold, or not at all.
@pytest.mark.parametrize("change", [0.0, 3e-4])
def test_a_campaign_excuses_only_one_proven_near_tie(tools, tmp_path, monkeypatch, capsys, change):
    mono = dict(STEREO, channels=1)
    (record,), counted, summary = judge(tools, tmp_path, monkeypatch, change=change)
    assert counted == (0, 1, 0) and not record["failed"] and record["recipe"] == mono
    # It is no measure of the stage's largest difference, and a replay still reports it.
    assert summary["largest_difference"] is None
    assert tools.replay.replay_all([record]) == 1
    capsys.readouterr()
    # A stereo input counts once.
    assert judge(tools, tmp_path, monkeypatch, [STEREO], change=change)[1] == (0, 2, 0)
    # Hypothesis may repeat an input. Another input fails, and so does the first one if we excuse none.
    assert judge(tools, tmp_path, monkeypatch, [mono, mono], change=change)[1] == (0, 2, 0)
    assert judge(tools, tmp_path, monkeypatch, [mono, dict(mono, seed=12, freq_hz=700.0)], change=change)[1] == (1, 1, 0)
    # Here the other input has the same reference.
    noise = [dict(mono, family="broadband_noise", noise_level=level) for level in (0.1, 0.2)]
    assert np.array_equal(*(tools.driver._make_waveform_pair(**recipe)[0] for recipe in noise))
    assert judge(tools, tmp_path, monkeypatch, noise, change=change)[1] == (1, 1, 0)
    assert judge(tools, tmp_path, monkeypatch, excuse=False, change=change)[1] == (1, 0, 0)


@pytest.mark.parametrize("planted", test_shrink_search.FALSE_PROOFS.values(), ids=test_shrink_search.FALSE_PROOFS)
def test_a_campaign_refuses_a_false_proof(tools, tmp_path, monkeypatch, planted):
    failed, excused, withheld = judge(tools, tmp_path, monkeypatch, **planted)[1]
    assert (failed, excused) == (1, 0) and withheld == (planted.get("apart") not in (None, 2e-3))


def test_a_campaign_excuses_no_wrong_score_on_the_same_path(tools, tmp_path, monkeypatch):
    # The proof itself would succeed.
    assert judge(tools, tmp_path, monkeypatch, flips=lambda clip: False, change=1e-4)[1] == (1, 0, 0)


@pytest.mark.parametrize("wrong", [0.01, 1e-7])
def test_a_campaign_excuses_no_public_score_that_the_proof_did_not_check(tools, tmp_path, monkeypatch, wrong):
    """Only the first public call is wrong. The later calls that give the path are right."""
    from torchzimtohrli import functional
    real, errors = functional.zimtohrli, iter([wrong])
    with monkeypatch.context() as patch:
        patch.setattr(functional, "zimtohrli", lambda *a, **k: real(*a, **k) + next(errors, 0.0))
        assert judge(tools, tmp_path, patch)[1] == (1, 0, 0)
    assert judge(tools, tmp_path, monkeypatch)[1] == (0, 1, 0)


@pytest.mark.parametrize("excused", [False, True])
@pytest.mark.parametrize("stage", ["short", "long"])
def test_both_random_stages_excuse_near_ties_only_if_asked(tools, monkeypatch, stage, excused):
    driver, asked = tools.driver, []

    def campaign(*arguments, tier, excuse_near_tie=False, **options):
        asked.append((tier, excuse_near_tie))
        raise RuntimeError("worker stopped")

    monkeypatch.setattr(driver, "run_hypothesis_campaign", campaign)
    monkeypatch.setattr(driver, "collect_environment", lambda path: {"cuda_fused_available": True})
    monkeypatch.setattr(driver, "run_tied_suite", lambda *arguments, **options: driver._new_stats())
    monkeypatch.setattr(driver, "PersistentPyohrliWorker", lambda command: nullcontext(Google(tools)))
    monkeypatch.setattr("torch.set_num_threads", lambda count: None)
    with pytest.raises(RuntimeError, match="worker stopped"):
        driver.main(["--worker-bin", "worker", "--mode", stage, *["--excuse-near-tie"] * excused])
    assert asked == [(stage, excused)]


@pytest.mark.parametrize("suite", ["adversarial", "tied", "short"])
def test_a_stage_that_stops_early_still_reports_its_counts(tools, tmp_path, monkeypatch, suite):
    path, calls = tmp_path / "cases", []

    def evaluate(*args, stats, **kwargs):
        calls.append(1)
        raise RuntimeError("worker stopped")

    monkeypatch.setenv(tools.saved.FILE, str(path))
    monkeypatch.setattr(tools.driver, "_evaluate_pair", evaluate)
    options = dict(has_cuda=False, abs_tol=1e-6)
    with pytest.raises(RuntimeError):
        if suite == "adversarial":
            tools.driver.run_adversarial_suite(Google(tools), tmp_path, **options)
        elif suite == "tied":
            tools.driver.run_tied_suite(Google(tools), tmp_path, seed=1, num_examples=0, **options)
        else:
            pytest.importorskip("hypothesis")
            tools.driver.run_hypothesis_campaign(Google(tools), tmp_path, tier="short", num_examples=2, seed=1,
                                                 eager_max_samples=0, eager_stride=0, **options)
    (summary,) = tools.saved.counts(path.read_text())
    assert calls and summary["stage"] == suite and summary["compared"] == 0


def excuse(tools, patch):
    """Make the tie-flip rule excuse every difference on another path."""
    real = tools.driver._classify_channel_divergence

    def classify(*args, **kwargs):
        result, snap = real(*args, **kwargs)
        return replace(result, classification="dtw_tie_flip"), snap
    patch.setattr(tools.driver, "_classify_channel_divergence", classify)


def test_a_replay_never_excuses_a_tie_flip(tools, tmp_path, monkeypatch, capsys):
    excuse(tools, monkeypatch)
    google = Google(tools, 1e-3)
    (record,), summary = compare(tools, tmp_path, monkeypatch, 1e-3)
    assert not record["failed"] and summary["excused_tie_flips"] == 2
    for worker in (None, google):
        assert tools.replay.replay_all([record], worker) == 1
    # A different path with an equal score fails too.
    for row in record["results"]:
        row["google"] = {**row["torch"], "path_sha256": "0" * 64}
    assert tools.replay.replay_all([record]) == 1
    assert "PASS" not in capsys.readouterr().out


@pytest.mark.parametrize("apart,change,status,label", [
    (9e-4, 0, 0, "PASS"), (2e-3, 0, 2, "NOT MEASURED"), (2e-3, 2e-6, 1, "FAIL"),
    # We saved older records without a spectrogram difference.
    (None, 0, 2, "NOT MEASURED"), (None, 2e-6, 1, "FAIL"),
])
def test_a_replay_does_not_pass_a_spectrogram_that_it_cannot_measure(tools, capsys, apart, change, status, label):
    def google(ref, est):
        value, length, path, _ = tools.branches.score(ref, est)
        return SimpleNamespace(distance=value + change, path_len=length, path_sha256=path, spectrogram_difference=apart or 0.0)

    cases = tools.saved.Cases("branches", "commit", None, None, None)
    tools.branches.compare(google, {"shape": "gain", "samples": 600, "gain": 0, "swap": False, "seed": 3}, cases)
    record = json.loads(json.dumps(cases.worst))
    if apart is None:
        del record["spectrogram_difference"]
    assert tools.replay.replay_all([record]) == status
    output = capsys.readouterr().out
    assert output.startswith(label) and ("0.002" in output) == (apart == 2e-3)
    assert ("saved without a spectrogram difference" in output) == (apart is None)


def test_known_tied_inputs_are_never_excused(tools, tmp_path, monkeypatch):
    excuse(tools, monkeypatch)
    monkeypatch.setattr(tools.driver, "KNOWN_TIED_SEEDS", tools.driver.KNOWN_TIED_SEEDS[:1])
    stats = tools.driver.run_tied_suite(Google(tools, 1e-3), tmp_path, seed=1, num_examples=1, has_cuda=False, abs_tol=1e-6)
    assert stats["comparisons"]["failed_inputs"] == 1 and stats["comparisons"]["excused_tie_flips"] == 2


def test_an_unreadable_record_is_reported_and_the_next_one_replays(tools, tmp_path, monkeypatch, capsys):
    (good,), _ = compare(tools, tmp_path, monkeypatch, 0.0)
    bad = [
        {**good, "schema": 0}, {**good, "generator": {"name": "other"}}, {"schema": 1}, [], {**good, "results": []},
        {**good, "recipe": {**STEREO, "samples": 10**12}}, {**good, "recipe": {**STEREO, "channels": 10**6}},
        {**good, "recipe": {**STEREO, "extra": 1}}, {**good, "versions": {}},
        {**good, "generator": {"name": "branch"}},
        *({**good, "spectrogram_difference": apart} for apart in (NAN, float("inf"))),
    ]
    lines = [tools.saved.SAVED + text for text in ["{cut", *map(json.dumps, bad), json.dumps(good)]]
    path = tmp_path / "log"
    path.write_text("\n".join(lines))
    assert tools.replay.replay_all(tools.saved.read(path.read_text())) == 2
    output = capsys.readouterr().out.splitlines()
    assert [line.split(" ")[0] for line in output] == ["NOT"] * (len(bad) + 1) + ["PASS"]
    assert sum("at most 816000 samples" in line for line in output) == 2


def test_a_missing_stage_fails(tools, tmp_path, monkeypatch):
    path = tmp_path / "cases"
    monkeypatch.setenv(tools.saved.FILE, str(path))
    path.write_text("".join(f'{tools.saved.COUNTED}{json.dumps({"stage": name, "compared": count, "withheld": 0, "interrupted": 0})}\n'
                            for name, count in (("short", 2), ("long", 0))))
    tools.saved.require_stages(["short"])
    with pytest.raises(SystemExit, match="Expected comparisons in short, long but got short"):
        tools.saved.require_stages(["short", "long"])
    for withheld, interrupted, message in ((1, 0, "Withheld inputs: 1. Investigate privately."),
                                           (0, 1, "Interrupted inputs: 1. The run did not finish.")):
        path.write_text(tools.saved.COUNTED + json.dumps(
            {"stage": "short", "compared": 2, "withheld": withheld, "interrupted": interrupted}))
        with pytest.raises(SystemExit, match=f"^{message}$"):
            tools.saved.require_stages(["short"])


def stand_in_worker(tmp_path, before="pass", after="pass"):
    """Write a program that answers like Google's worker, but with the unchanged package's own scores."""
    worker = tmp_path / "worker"
    # Isolated mode ignores a planted package.
    worker.write_text(f"""#!{sys.executable} -I
import sys
sys.path[:0] = {[str(TOOLS / "pyohrli_fuzz"), str(TOOLS / "weekly")]}
import numpy as np, os, struct, torch
from pathlib import Path
from branches import _api, score
from fuzz_driver import GOOGLE_ZIMTOHRLI_COMMIT, float32_to_hex
from saved_cases import samples_sha256
log = Path({str(tmp_path / "log")!r})
print("READY", "SSE2", "0x4000", "0x4000", "stand-in", GOOGLE_ZIMTOHRLI_COMMIT, sep="\\t", flush=True)
for line in sys.stdin:
    command, number, *paths = line.rstrip().split("\\t")
    if command == "SPECTRA":  # The answer to the last pair again.
        print("OK", number, *answer, sep="\\t", flush=True)
        continue
    if command not in ("EVAL", "ANALYZE"):
        print({{"QUIT": "BYE", "PING": "PONG"}}[command], number, sep="\\t", flush=True)
        if command == "QUIT":
            break
        continue
    pair = [np.fromfile(name, dtype="<f4") for name in paths[:2]]
    with log.open("a") as out:
        print(*samples_sha256(pair), file=out)
    count = len(log.read_text().splitlines())
    {before}
    value, length, path, _ = score(*pair)
    if command == "ANALYZE":
        with torch.no_grad():
            _, stages = _api._score(*(torch.from_numpy(x)[None, None] for x in pair), diagnostics=True, backend="torch")
        for name, side in zip(paths, (stages.reference, stages.estimate)):
            side.numpy().tofile(name + ".spectrogram")
    answer = float32_to_hex(value), struct.pack(">d", value).hex(), length, path, length
    print("OK", number, *answer, sep="\\t", flush=True)
    {after}
""")
    worker.chmod(0o700)
    return worker


@pytest.mark.parametrize("when,nth,examples", [("before", 15, 6), ("after", 13, 1)], ids=["before", "after"])
def test_the_short_stage_withholds_an_input_whose_comparison_ends_abnormally(tools, tmp_path, when, nth, examples):
    """Run the whole short mode, as the weekly job does. The tied stage takes the first 12 comparisons."""
    pytest.importorskip("hypothesis")
    worker = stand_in_worker(tmp_path, **{when: f"if count == {nth}: os._exit(1)"})
    cases = tmp_path / "cases"
    run = subprocess.run(
        [sys.executable, "-I", str(TOOLS / "pyohrli_fuzz/fuzz_driver.py"), "--worker-bin", str(worker), "--mode", "short",
         "--seed", "99", "--short-examples", str(examples), "--path-check-stride", "1"],
        env={**os.environ, tools.saved.FILE: str(cases)}, capture_output=True, text=True)
    assert run.returncode == 1
    text = cases.read_text()
    tied, short = tools.saved.counts(text)
    assert (tied["withheld"], short["withheld"]) == (0, 1) and short["compared"]
    stopped = tuple((tmp_path / "log").read_text().splitlines()[nth - 1].split())
    saved = [pair for record in tools.saved.read(text) for pair in zip(*record["samples_sha256"].values())]
    # With one example, the refused previous input is the only one that the tied stage saved.
    assert bool(saved) == (when == "before") and stopped not in saved


@pytest.mark.parametrize("option,failed", [([], 1), (["--excuse-near-tie"], 0)], ids=["not asked", "asked"])
def test_the_short_stage_excuses_a_proven_near_tie_only_if_asked(tools, tmp_path, option, failed):
    """Google takes another path on the one short input, but our path from our spectrograms."""
    pytest.importorskip("hypothesis")
    # The tied stage takes the first 12 comparisons.
    worker = stand_in_worker(
        tmp_path, before="ours = score; score = lambda *p: (*ours(*p)[:2], '0' * 64 if count > 12 else ours(*p)[2], None)",
        after="score = ours; answer = *answer[:3], score(*pair)[2], answer[4]")
    cases = tmp_path / "cases"
    run = subprocess.run(
        [sys.executable, "-I", str(TOOLS / "pyohrli_fuzz/fuzz_driver.py"), "--worker-bin", str(worker), "--mode", "short",
         "--seed", "99", "--short-examples", "1", "--path-check-stride", "1", *option],
        env={**os.environ, tools.saved.FILE: str(cases)}, capture_output=True, text=True)
    assert run.returncode == failed, run.stderr
    short = tools.saved.counts(cases.read_text())[-1]
    assert (short["failed_inputs"], short["excused_tie_flips"], short["withheld"]) == (failed, 1 - failed, 0)


@pytest.mark.parametrize("generator", ["waveform", "branch"])
def test_the_same_samples_stay_withheld(tools, tmp_path, monkeypatch, generator):
    """Score one input normally, then abnormally, then normally again."""
    path, google = tmp_path / "cases", Google(tools)
    monkeypatch.setenv(tools.saved.FILE, str(path))
    case = {"shape": "blocks", "samples": 1128, "gain": 0, "swap": False, "seed": 3}

    def score(answer):
        if generator == "branch":
            tools.branches.compare(answer, case, cases)
        else:
            worker = SimpleNamespace(eval_f32_files=lambda ref, est, *_, **__: answer(*(np.fromfile(p, "<f4") for p in (ref, est))))
            tools.driver._evaluate_pair(worker, tmp_path, *tools.driver._make_waveform_pair(**STEREO), case_label="short_0",
                                        family="", has_cuda=False, run_eager=True, abs_tol=1e-6, stats=stats, recipe=STEREO)

    def normal(ref, est):
        return tools.driver._eval_cpp_channel(google, tmp_path, ref, est, tag="stand_in")

    def abnormal(ref, est):
        raise RuntimeError("worker stopped")

    with tools.driver._start_cases("short", google, "commit") as cases:
        stats = tools.driver._new_stats(cases)
        score(normal)
        assert cases.worst
        with pytest.raises(RuntimeError):
            score(abnormal)
        score(normal)
    assert cases.summary["withheld"] == 1 and tools.saved.read(path.read_text()) == []


def test_the_branch_campaign_withholds_an_input_and_fails(tools, tmp_path, monkeypatch):
    """The first input has the largest difference. The worker restarts unexpectedly during the third."""
    path, inputs = tmp_path / "cases", []

    class Worker:
        unexpected_restart_count = 0

        def ping(self):
            self.unexpected_restart_count += len(inputs) == 3

    def google(ref, est):
        inputs.append(tools.saved.samples_sha256([ref, est]))
        value, length, path_sha256, _ = tools.branches.score(ref, est)
        return SimpleNamespace(distance=value + (len(inputs) == 1) * 2**-22, path_len=length, path_sha256=path_sha256)

    google.worker = Worker()
    monkeypatch.setenv(tools.saved.FILE, str(path))
    with pytest.raises(SystemExit, match="0 paths, 0 scores, 0 spectrograms, 1 withheld"):
        tools.branches.campaign(google, 20261224, 3)
    assert len(inputs) == 3 and tools.saved.read(path.read_text()) == []


def test_an_abnormal_end_also_refuses_the_previous_input(tools, capsys):
    """Three inputs differ from Google and are saved. The next one, in another stage, ends abnormally."""
    def google(ref, est):
        if len(ref) == 4:
            raise RuntimeError("worker stopped")
        _, length, path, _ = tools.branches.score(ref, est)
        return SimpleNamespace(distance=1.0, path_len=length, path_sha256=path)

    with pytest.raises(RuntimeError), tools.saved.published():
        for stage, lengths in (("short", (1, 2, 3)), ("long", (4,))):
            with tools.saved.Cases(stage, "commit", None, None, None) as cases:
                for samples in lengths:
                    tools.branches.compare(google, {"shape": "gain", "samples": samples, "gain": 0, "swap": False, "seed": 3}, cases)
    output = capsys.readouterr().out
    assert [record["recipe"]["samples"] for record in tools.saved.read(output)] == [1, 2]
    assert [(stage["failed_inputs"], stage["withheld"]) for stage in tools.saved.counts(output)] == [(3, 0), (0, 1)]
    assert tools.saved.REFUSED not in output


def test_a_withheld_input_fails_the_driver(tools, tmp_path, monkeypatch, capsys):
    """The repeated score of a one-channel input is nonfinite, which counts as no other failure."""
    recipe = {**STEREO, "channels": 1}
    nan_alone(tools, monkeypatch)
    monkeypatch.setattr(tools.driver, "tied_recipe", lambda seed: recipe)
    monkeypatch.setattr(tools.driver, "exact_tie", lambda *_: True)
    assert tools.driver.main(["--worker-bin", str(stand_in_worker(tmp_path)), "--mode", "tied"]) == 1
    output = capsys.readouterr()
    assert output.err.splitlines()[-1] == "Withheld inputs: 1. Investigate privately."
    assert str(recipe["freq_hz"]) not in output.out + output.err


def test_a_stopped_run_still_reports_the_counts_of_its_campaign(tmp_path):
    """Stop a run while its campaign is scoring in another process."""
    worker = stand_in_worker(tmp_path, before="if count == 3: import time; time.sleep(60)")
    script = f"""
import os, sys
from pathlib import Path
sys.path[:0] = [{str(TOOLS / "weekly")!r}]
import reference
os.environ["GITHUB_SHA"] = "local"
with reference.saved_cases.published():
    reference.campaign(Path({str(tmp_path)!r}), {str(worker)!r}, "tied", 1, 0, 0)
"""
    run = subprocess.Popen([sys.executable, "-I", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    log, deadline = tmp_path / "log", time.monotonic() + 60
    while not log.exists() or len(log.read_text().splitlines()) < 3:
        assert run.poll() is None and time.monotonic() < deadline
        time.sleep(0.1)
    run.send_signal(signal.SIGTERM)
    output, _ = run.communicate(timeout=40)
    assert run.returncode
    assert '"stage": "tied", "compared": 2' in output and '"withheld": 0, "interrupted": 1' in output


@pytest.mark.parametrize("before,code,line", [
    # The near-tie check takes the first two comparisons, because this worker follows our path.
    ("score = lambda *_: (0.5, 1, '0' * 64, None)", 1, "FAIL numerical difference in the near-tie check"),
    ("if count == 2: os._exit(1)", 2, "NOT MEASURED worker error in the near-tie check"),
    ("if count == 3: score = lambda *_: (0.5, 1, '0' * 64, None)", 1, "FAIL numerical difference in branches, fixed seed"),
    ("if count == 4: os._exit(1)", 2, "NOT MEASURED worker error in branches, fixed seed"),
    ("if count == 4: import time; time.sleep(60)", 2, "NOT MEASURED timeout in branches, fixed seed"),
    ("pass", 2, "NOT MEASURED incomplete coverage in branches, fixed seed"),
    (None, 2, "NOT MEASURED setup failure in branches, worker startup or shutdown"),
], ids=["difference in the check", "crash in the check", "difference", "crash", "hang", "too few", "no worker"])
def test_the_weekly_job_names_a_failed_branch_campaign(tools, tmp_path, monkeypatch, capsys, before, code, line):
    import reference

    worker = tmp_path / "missing" if before is None else stand_in_worker(tmp_path, before=before)
    monkeypatch.setattr(tools.driver, "PersistentPyohrliWorker",
                        partial(tools.driver.PersistentPyohrliWorker, eval_timeout_s=10))
    monkeypatch.setenv("GITHUB_SHA", "local")
    with pytest.raises(SystemExit) as stopped, tools.saved.published():
        reference.branch_campaigns(worker, tmp_path, {"fixed": 20261224}, count=3)
    assert stopped.value.code == code
    assert capsys.readouterr().err.splitlines()[-1] == line


def test_a_planted_tie_defect_is_found_replayed_and_gone_after_repair(tools, tmp_path, capsys):
    # This takes over a minute, so only the weekly job runs it.
    pytest.importorskip("hypothesis")
    worker = stand_in_worker(tmp_path)
    tools.replay.control(worker)
    assert "Planted defect found" in capsys.readouterr().out
    with pytest.raises(AssertionError, match="missed the planted defect"):
        tools.replay.control(worker, plant=lambda package: None)


def test_a_run_reports_its_records_when_it_fails_and_fails_when_it_compared_nothing(tools, capsys):
    with pytest.raises(SystemExit, match="No comparison"):
        with tools.saved.published():
            pass
    with pytest.raises(ZeroDivisionError):
        with tools.saved.published():
            tools.saved.write("kept")
            1 / 0
    assert capsys.readouterr().out == "kept\n"
