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

    `aligned` answers Google's alignment of our spectrograms. `probed` answers clips moved by
    one unit in the last place.
    """

    def __init__(self, branches, target, aligned=lambda *ours: ours, probed=lambda *ours: ours, shift=0.0):
        self.branches, self.aligned, self.probed, self.shift = branches, aligned, probed, shift
        self.target, self.spectra = [x.tobytes() for x in target], None

    def reply(self, distance, length, path):
        return SimpleNamespace(distance=distance, path_len=length, path_sha256=path)

    def eval_f32_files(self, reference, estimate, samples, *, verify_distance=False):
        pair = [np.fromfile(path, dtype="<f4") for path in (reference, estimate)]
        ours = self.branches.score(*pair)[:3]
        if [x.tobytes() for x in pair] == self.target:
            return self.reply(ours[0] + self.shift, ours[1], "0" * 64)
        return self.reply(*(self.probed(*ours) if reference.name.startswith("ulp_") else ours))

    def eval_spectra_files(self, reference, estimate, steps, _):
        self.spectra = [np.fromfile(path, dtype="<f4").reshape(steps, 128) for path in (reference, estimate)]
        ours = self.branches.score(*(np.frombuffer(x, dtype=np.float32).copy() for x in self.target))[:3]
        return self.reply(*self.aligned(*ours))


SOUND = {"shape": "onset", "samples": 1700, "gain": -6, "swap": False, "seed": 358714395}


def judge(branches, tmp_path, **planted):
    worker = NearTie(branches, branches.make(SOUND), **planted)
    worker.ready_info = SimpleNamespace(compiler_version="stand-in")
    cases = branches.saved_cases.Cases("branches", *"abcd")
    _, same_path, hit = branches.compare(branches.native(worker, tmp_path), SOUND, cases)
    assert not same_path
    return branches.NEAR_TIE in hit, cases, worker


# A near tie may change the score by more than the threshold, or not at all.
@pytest.mark.parametrize("shift", [0.0, 3e-4])
def test_a_near_tie_is_excused_and_counted(branches, tmp_path, shift):
    near, cases, worker = judge(branches, tmp_path, shift=shift)
    assert near and cases.excused == 1 and cases.failures == cases.withheld == 0
    ref, est = (branches.torch.from_numpy(x)[None, None] for x in branches.make(SOUND))
    _, stages = branches._api._score(ref, est, diagnostics=True, backend="torch")
    for sent, side in zip(worker.spectra, (stages.reference, stages.estimate)):
        np.testing.assert_array_equal(sent, side[0].numpy())


@pytest.mark.parametrize("planted,withheld", [
    # Our alignment is wrong: Google's takes another path from our own spectrograms.
    ({"aligned": lambda distance, length, path: (distance, length, "0" * 64)}, 0),
    # Our final score is wrong on the same path.
    ({"aligned": lambda distance, length, path: (distance + 2e-6, length, path)}, 0),
    # The paths stay different after a last-place step, so this is no near tie.
    ({"probed": lambda distance, length, path: (distance, length, "1" * 64)}, 0),
    # The paths agree after a last-place step but the scores do not.
    ({"probed": lambda distance, length, path: (distance + 2e-6, length, path)}, 0),
    ({"probed": lambda distance, length, path: (float("nan"), length, path)}, 1),
    ({"aligned": lambda distance, length, path: (float("nan"), length, path)}, 1),
])
def test_a_planted_mistake_is_never_excused_as_a_near_tie(branches, tmp_path, planted, withheld):
    near, cases, _ = judge(branches, tmp_path, **planted)
    assert not near and cases.excused == 0
    assert cases.failures == 1 and cases.withheld == withheld


def test_a_campaign_excuses_one_near_tie_but_not_two(branches, capsys):
    def google_with(count):
        google = stand_in(branches)
        found = []

        def other_path(ref, est):
            answer = google(ref, est)
            if len(ref) > 1128 and ref.any() and est.any() and len(found) < count:
                found.append(answer)
                answer.path_sha256 = "0" * 64
            return answer
        other_path.near_tie = lambda *_: (True, [])
        return other_path

    branches.campaign(google_with(1), 20261224, 60)
    output = capsys.readouterr().out
    assert '"near tie": 1' in output and "Worst branch case" in output
    with pytest.raises(SystemExit, match="2 near ties, at most 1"):
        branches.campaign(google_with(2), 20261224, 60)
