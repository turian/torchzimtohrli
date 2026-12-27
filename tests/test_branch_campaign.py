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



class NearTie:
    """A stand-in for Google's worker that takes another path on one clip.

    `aligned` answers Google's alignment of our spectrograms. `spectrogram` changes Google's own.
    """

    def __init__(self, branches, pair, aligned=lambda *ours: ours, spectrogram=lambda ours: ours, shift=0.0):
        self.branches, self.pair, self.aligned, self.spectrogram, self.shift = branches, pair, aligned, spectrogram, shift
        self.ready_info = SimpleNamespace(compiler_version="stand-in")
        _, stages = branches._api._score(*(branches.torch.from_numpy(x)[None, None] for x in pair), diagnostics=True, backend="torch")
        self.sides = [side[0].numpy() for side in (stages.reference, stages.estimate)]

    def read(self, files, expected):
        for file, side in zip(files, expected):
            np.testing.assert_array_equal(np.fromfile(file, dtype="<f4"), side.ravel())

    def eval_f32_files(self, reference, estimate, samples, *, verify_distance=False):
        self.read((reference, estimate), self.pair)
        distance, length, _ = self.branches.score(*self.pair)[:3]
        return SimpleNamespace(distance=distance + self.shift, path_len=length, path_sha256="0" * 64)

    def eval_spectra_files(self, reference, estimate, *steps):
        self.read((reference, estimate), self.sides)
        assert steps == tuple(map(len, self.sides))
        distance, length, path = self.aligned(*self.branches.score(*self.pair)[:3])
        return SimpleNamespace(distance=distance, path_len=length, path_sha256=path)

    def analyze_f32_files(self, reference, estimate, samples):
        answer = self.eval_f32_files(reference, estimate, samples)
        for file, side in zip((reference, estimate), (self.sides[0], self.spectrogram(self.sides[1].copy()))):
            side.tofile(f"{file}.spectrogram")
        return answer


# Both clips have sound before the end, so their frames differ.
SOUND = {"shape": "onset", "samples": 3400, "gain": -6, "swap": False, "seed": 358714395}


def move(amount):
    def change(side):
        side[-1, -1] += amount
        return side
    return change


def judge(branches, tmp_path, **planted):
    cases = branches.saved_cases.Cases("branches", *"abcd")
    google = branches.native(NearTie(branches, branches.make(SOUND), **planted), tmp_path)
    _, same_path, hit = branches.compare(google, SOUND, cases)
    assert not same_path
    return branches.NEAR_TIE in hit, cases


# A near tie may change the score by more than the threshold, or not at all.
@pytest.mark.parametrize("planted", [{}, {"shift": 3e-4}, {"spectrogram": move(9e-4)}])
def test_a_near_tie_is_excused_counted_and_saved(branches, tmp_path, planted):
    near, cases = judge(branches, tmp_path, **planted)
    assert near and cases.excused == 1 and cases.failures == cases.withheld == 0
    (record,) = cases.saved
    assert record["recipe"] == SOUND and not record["failed"]


@pytest.mark.parametrize("planted,withheld", [
    # Our alignment is wrong: Google's takes another path from our own spectrograms.
    ({"aligned": lambda distance, length, path: (distance, length, "0" * 64)}, 0),
    # Our final score is wrong on the same path.
    ({"aligned": lambda distance, length, path: (distance + 2e-6, length, path)}, 0),
    ({"aligned": lambda distance, length, path: (float("nan"), length, path)}, 1),
    # Our spectrogram is wrong in one value, one frame late or short of a frame.
    ({"spectrogram": move(1.1e-3)}, 0),
    ({"spectrogram": move(float("nan"))}, 0),
    ({"spectrogram": lambda side: np.concatenate((side[:1], side[:-1]))}, 0),
    ({"spectrogram": lambda side: side[:-1]}, 0),
])
def test_a_planted_mistake_is_never_excused_as_a_near_tie(branches, tmp_path, planted, withheld):
    near, cases = judge(branches, tmp_path, **planted)
    assert not near and cases.excused == 0
    assert cases.failures == 1 and cases.withheld == withheld


@pytest.mark.parametrize("calls,message", [({30}, None), ({30, 40}, r"\(1 paths, 0"), ({30, 61}, "while shortening"), ({61}, None)],
                         ids=["one", "two", "one more while shortening", "one while shortening"])
def test_a_campaign_excuses_one_near_tie_but_not_two(branches, capsys, calls, message):
    count, google = 0, stand_in(branches, lambda ref, distance, path: (distance + 2**-24 * (len(ref) > 1128), path))

    def other_path(ref, est):
        nonlocal count
        count += 1
        answer = google(ref, est)
        if count in calls:
            answer.path_sha256 = "0" * 64
        return answer

    other_path.near_tie = lambda *_: (True, [])
    if message:
        with pytest.raises(SystemExit, match=message):
            branches.campaign(other_path, 20261224, 60)
    else:
        branches.campaign(other_path, 20261224, 60)
        assert "Worst branch case" in capsys.readouterr().out
