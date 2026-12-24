"""Check that a saved Google comparison replays exactly, with a stand-in for Google's program."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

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

        yield SimpleNamespace(branches=branches, driver=fuzz_driver, replay=replay, saved=saved_cases)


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


@pytest.mark.parametrize("distance,saved,withheld", [(NAN, 0, 1), (None, 0, 0), (1.0, 1, 0)],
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
    path.write_text("".join(f'{tools.saved.COUNTED}{json.dumps({"stage": name, "compared": count})}\n'
                            for name, count in (("short", 2), ("long", 0))))
    tools.saved.require_stages(["short"])
    with pytest.raises(SystemExit, match="Expected comparisons in short, long but got short"):
        tools.saved.require_stages(["short", "long"])


def test_a_planted_tie_defect_is_found_replayed_and_gone_after_repair(tools, tmp_path, capsys):
    # The stand-in scores with the unchanged package. Isolated mode ignores the planted one.
    worker = tmp_path / "worker"
    worker.write_text(f"""#!{sys.executable} -I
import sys
sys.path[:0] = {[str(TOOLS / "pyohrli_fuzz"), str(TOOLS / "weekly")]}
import numpy as np, struct
from branches import score
from fuzz_driver import GOOGLE_ZIMTOHRLI_COMMIT, float32_to_hex
print("READY", "SSE2", "0x4000", "0x4000", "stand-in", GOOGLE_ZIMTOHRLI_COMMIT, sep="\\t", flush=True)
for line in sys.stdin:
    command, number, *paths = line.rstrip().split("\\t")
    if command == "QUIT":
        print("BYE", number, sep="\\t", flush=True)
        break
    value, length, path, _ = score(*(np.fromfile(name, dtype="<f4") for name in paths[:2]))
    print("OK", number, float32_to_hex(value), struct.pack(">d", value).hex(), length, path, length, sep="\\t", flush=True)
""")
    worker.chmod(0o700)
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
