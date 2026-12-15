"""Check the throughput denominator independently of the CUDA timer."""

import math

import pytest

from benchmarks.stream import summarize


@pytest.mark.parametrize("batch", [16, 32])
def test_pair_time_counts_stereo_once_across_all_batches(batch):
    rates = summarize([1.0, 3.0, 8.0], batch, 384_000)
    assert rates["pairs_per_second"] == batch / 4
    assert rates["audio_seconds_per_second"] == 2 * batch


@pytest.mark.parametrize("times", [[1, 2], [1, 2, 0], [1, 2, math.inf], [1, math.nan, 2]])
def test_reject_partial_or_invalid_timings(times):
    with pytest.raises(ValueError, match="three positive"):
        summarize(times, 16, 384_000)
