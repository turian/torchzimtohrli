"""Check the weekly branch campaign with a stand-in for Google's worker."""
from functools import lru_cache
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


@lru_cache(maxsize=None)
def cached_score(score, *raw):
    return score(*(np.frombuffer(samples, dtype=np.float32).copy() for samples in raw))


def keep_short(patch, branches):
    """Keep the clips short and score each distinct input once."""
    recipe, score = branches.recipe, branches.score
    patch.setattr(branches, "score", lambda a, b: cached_score(score, a.tobytes(), b.tobytes()))
    patch.setattr(branches, "recipe", lambda seed, index: (
        lambda case: {**case, "samples": min(case["samples"], 1700)})(recipe(seed, index)))


@pytest.fixture(scope="module")
def branches():
    with pytest.MonkeyPatch.context() as patch:
        for name in ("pyohrli_fuzz", "weekly"):
            patch.syspath_prepend(TOOLS / name)
        import branches

        keep_short(patch, branches)
        yield branches


def stand_in(branches, change=lambda ref, distance, path: (distance, path)):
    def google(ref, est):
        distance, length, path, _ = branches.score(ref, est)
        distance, path = change(ref, distance, path)
        return SimpleNamespace(distance=distance, path_len=length, path_sha256=path)
    return google


def test_campaign_reaches_every_branch_and_shortens_the_worst_case(branches, capsys):
    # Plant a one-step difference that needs at least three frames.
    google = stand_in(branches, lambda ref, distance, path: (
        distance + 2**-24 * (len(ref) > 1128), path))
    worst, difference = branches.campaign(google, 20261224, 60)
    assert difference == 2**-24
    assert worst["samples"] == 1129 and worst["gain"] == 0
    assert "Worst branch case" in capsys.readouterr().out
    assert branches.compare(google, worst)[0] == difference


@pytest.mark.parametrize("change,message", [
    (lambda ref, distance, path: (distance + 2e-6 * (len(ref) == 1), path), r"\(0 paths, [1-9]"),
    (lambda ref, distance, path: (float("nan"), path), r"\(0 paths, [1-9]"),
    (lambda ref, distance, path: (distance, path if ref.any() else "0" * 64), r"\([1-9]\d* paths, 0"),
])
def test_campaign_rejects_a_planted_disagreement(branches, change, message, capsys):
    with pytest.raises(SystemExit, match=message):
        branches.campaign(stand_in(branches, change), 20261224, 60)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("change", [
    lambda distance, path: (distance, "0" * 64),
    lambda distance, path: (float("nan"), path),
    lambda distance, path: (distance + 2e-6, path),
])
def test_campaign_rejects_a_disagreement_found_only_while_shortening(branches, change, capsys):
    calls = 0

    def later(ref, distance, path):
        nonlocal calls
        calls += 1
        return (distance, path) if calls <= 60 else change(distance, path)

    with pytest.raises(SystemExit, match="while shortening"):
        branches.campaign(stand_in(branches, later), 20261224, 60)
    assert calls == 61
    # The passing main cases print counts, but no recipe follows.
    output = capsys.readouterr().out
    assert "branch examples 60" in output
    assert "Worst" not in output and "seed" not in output


def test_campaign_rejects_missing_coverage(branches):
    with pytest.raises(SystemExit, match="never reached"):
        branches.campaign(stand_in(branches), 20261224, 1)


class Worker:
    """A stand-in for Google's worker that answers with our own results on one clip.

    `path` replaces the path of the ordinary comparison. `aligned` changes Google's alignment of
    our spectrograms. `spectrograms` changes Google's own.
    """
    ready_info = SimpleNamespace(compiler_version="stand-in")

    def __init__(self, branches, pair, path="0" * 64, aligned=lambda *ours: ours, spectrograms=lambda *ours: ours, shift=0.0):
        self.pair, self.path, self.aligned, self.spectrograms, self.shift = pair, path, aligned, spectrograms, shift
        self.ours = branches.score(*pair)[:3]
        _, stages = branches._api._score(*(branches.torch.from_numpy(x)[None, None] for x in pair), diagnostics=True, backend="torch")
        self.sides = [side[0].numpy() for side in (stages.reference, stages.estimate)]

    def read(self, files, expected):
        for file, side in zip(files, expected):
            np.testing.assert_array_equal(np.fromfile(file, dtype="<f4"), side.ravel())

    def analyze_f32_files(self, reference, estimate, samples):
        self.read((reference, estimate), self.pair)
        for file, side in zip((reference, estimate), self.spectrograms(*(side.copy() for side in self.sides))):
            side.tofile(f"{file}.spectrogram")
        distance, length, path = self.ours
        return SimpleNamespace(distance=distance + self.shift, path_len=length, path_sha256=self.path or path)

    def eval_spectra_files(self, reference, estimate, *steps):
        self.read((reference, estimate), self.sides)
        assert steps == tuple(map(len, self.sides))
        distance, length, path = self.aligned(*self.ours)
        return SimpleNamespace(distance=distance, path_len=length, path_sha256=path)


# Both clips have sound before the end, so their frames differ.
SOUND = {"shape": "onset", "samples": 3400, "gain": -6, "swap": False, "seed": 358714395}


def move(amount, which=1):
    def change(*sides):
        sides[which][-1, -1] += amount
        return sides
    return change


def judge(branches, tmp_path, **planted):
    cases = branches.saved_cases.Cases("branches", *"abcd")
    google = branches.native(Worker(branches, branches.make(SOUND), **planted), tmp_path)
    _, same_path, hit = branches.compare(google, SOUND, cases)
    assert same_path == (planted.get("path", True) is None)
    return hit, cases


# A near tie may change the score by more than the threshold, or not at all.
@pytest.mark.parametrize("planted", [{}, {"shift": 3e-4}, {"spectrograms": move(9e-4)}])
def test_a_near_tie_is_excused_counted_and_saved(branches, tmp_path, planted):
    hit, cases = judge(branches, tmp_path, **planted)
    assert branches.NEAR_TIE in hit and cases.excused == 1 and cases.failures == cases.withheld == 0
    (record,) = cases.saved
    assert record["recipe"] == SOUND and not record["failed"]


@pytest.mark.parametrize("aligned,withheld", [
    # Our alignment is wrong: Google's takes another path from our own spectrograms.
    (lambda distance, length, path: (distance, length, "0" * 64), 0),
    # Our final score is wrong on the same path.
    (lambda distance, length, path: (distance + 2e-6, length, path), 0),
    (lambda distance, length, path: (float("nan"), length, path), 1),
])
def test_a_wrong_alignment_or_score_is_never_a_near_tie(branches, tmp_path, aligned, withheld):
    hit, cases = judge(branches, tmp_path, aligned=aligned)
    assert branches.NEAR_TIE not in hit and cases.excused == 0
    assert cases.failures == 1 and cases.withheld == withheld


@pytest.mark.parametrize("path", [None, "0" * 64], ids=["same path", "another path"])
@pytest.mark.parametrize("spectrograms,withheld", [
    (move(1.1e-3, 0), 0), (move(1.1e-3, 1), 0), (move(float("nan"), 0), 1), (move(float("nan"), 1), 1),
    # One frame late, or short of a frame.
    (lambda a, b: (a, np.concatenate((b[:1], b[:-1]))), 0), (lambda a, b: (a, b[:-1]), 1),
])
def test_a_wrong_spectrogram_always_fails(branches, tmp_path, path, spectrograms, withheld):
    hit, cases = judge(branches, tmp_path, path=path, spectrograms=spectrograms)
    assert branches.WRONG_SPECTROGRAM in hit and branches.NEAR_TIE not in hit
    assert (cases.failures, cases.excused, cases.withheld) == (1, 0, withheld)


def test_rounding_in_a_spectrogram_passes(branches, tmp_path):
    hit, cases = judge(branches, tmp_path, path=None, spectrograms=move(9e-4))
    assert branches.WRONG_SPECTROGRAM not in hit and cases.failures == cases.excused == cases.withheld == 0


def planted_calls(branches, calls, **answer):
    """Change the stand-in's answer on the given calls."""
    count, google = 0, stand_in(branches, lambda ref, distance, path: (distance + 2**-24 * (len(ref) > 1128), path))

    def planted(ref, est):
        nonlocal count
        count += 1
        given = google(ref, est)
        if count in calls:
            vars(given).update(answer)
        return given

    planted.near_tie = lambda expected, value, *_: (True, value)
    return planted


@pytest.mark.parametrize("calls,message", [({30}, None), ({30, 40}, r"\(1 paths, 0"), ({30, 61}, "while shortening"), ({61}, None)],
                         ids=["one", "two", "one more while shortening", "one while shortening"])
def test_a_campaign_excuses_one_near_tie_but_not_two(branches, capsys, calls, message):
    google = planted_calls(branches, calls, path_sha256="0" * 64)
    if message:
        with pytest.raises(SystemExit, match=message):
            branches.campaign(google, 20261224, 60)
    else:
        branches.campaign(google, 20261224, 60)
        assert "Worst branch case" in capsys.readouterr().out


@pytest.mark.parametrize("call,message", [(30, r"\(0 paths, 0 scores, 1 spectrograms, 0 withheld"), (61, "while shortening")])
def test_a_campaign_fails_on_one_wrong_spectrogram(branches, call, message):
    with pytest.raises(SystemExit, match=message):
        branches.campaign(planted_calls(branches, {call}, spectrogram_difference=2e-3), 20261224, 60)
