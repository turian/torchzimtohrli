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
