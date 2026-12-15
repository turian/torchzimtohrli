"""Check the staged worker's call sizes without allocating long waveforms."""

import pytest

from integrations.audio_factors import score_pairs as worker


@pytest.mark.parametrize(
    "channels,samples,count,sizes",
    [
        (2, 384_000, 16, [16]),
        (2, 384_000, 32, [32]),
        (2, 384_001, 16, [14, 2]),
        (2, 816_000, 32, [14, 14, 4]),
        (1, 816_000, 32, [28, 4]),
        (1, 384_001, 28, [28]),
    ],
)
def test_worker_batches_respect_duration_tier(channels, samples, count, sizes):
    # Distinct keys may point to the same waveform. Preserve every position.
    group = [(index, "reference", "estimate") for index in range(count)]
    batches = list(worker._batches({(channels, samples): group}))
    assert [len(batch) for batch in batches] == sizes
    assert [item for batch in batches for item in batch] == group


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("samples,lanes", [(1, 64), (384_000, 64), (384_001, 28), (816_000, 28)])
def test_every_supported_block_size_keeps_full_batches_and_an_ordered_tail(channels, samples, lanes):
    for count in range(1, 33):
        keys = list(range(count))
        batches = list(worker._batches({(channels, samples): keys}))
        assert [key for batch in batches for key in batch] == keys
        assert all(len(batch) * channels == lanes for batch in batches[:-1])
        assert 0 < len(batches[-1]) * channels <= lanes
