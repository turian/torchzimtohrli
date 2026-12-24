"""Check that a saved Google comparison replays exactly, with a stand-in for Google's program."""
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


def test_a_nonfinite_result_is_counted_but_never_saved(tools, tmp_path, monkeypatch):
    records, summary = compare(tools, tmp_path, monkeypatch, float("nan"))
    assert records == [] and summary["withheld"] == 1
    text = (tmp_path / "cases").read_text()
    assert str(STEREO["freq_hz"]) not in text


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
