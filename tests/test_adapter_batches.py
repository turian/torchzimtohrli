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
