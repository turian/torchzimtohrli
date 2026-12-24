"""One reference scored against several estimates.

Google's compare command analyzes the reference once and lets each comparison
rescale it, so a later estimate's score depends on the earlier ones
(turian/verifyzimtohrli#185). We require each pair's score to be what that pair
scores alone. The clips are those of verifyzimtohrli's scripts/cli_reuse.rs.
"""

import struct

import torch

from torchzimtohrli._api import distance, distance_batch

SAMPLES = 9_600


def _f32(word: str) -> float:
    return struct.unpack(">f", bytes.fromhex(word))[0]


# google/zimtohrli bca3c9cd, static SSE2: each pair analyzed afresh, and the
# second estimate's value when compare.cc reuses the reference.
GOOGLE_ALONE = {"B": _f32("3c16c080"), "C": _f32("3c83d020")}
GOOGLE_REUSED = {"C": _f32("3c8b01a0"), "B": _f32("3c177fc0")}


def _clip(period: int, amplitude: int, noise: int, seed: int) -> torch.Tensor:
    """Return a triangle wave plus noise [1, SAMPLES], exact in float32."""
    state, half, values = seed, period // 2, []
    for n in range(SAMPLES):
        state = (state * 1_664_525 + 1_013_904_223) % 2**32
        # int() truncates toward zero, as Rust integer division does.
        triangle = int((2 * abs(n % period - half) - half) * amplitude / half)
        random = (state >> 16) - 32_768
        values.append((triangle + int(random * noise / 32_768)) / 32_768)
    return torch.tensor([values], dtype=torch.float32)


def test_shared_reference_scores_each_estimate_as_alone():
    a = _clip(96, 16_384, 0, 1)
    clips = {"A": a, "B": _clip(96, 1_024, 512, 2), "C": _clip(80, 8_192, 1_024, 3)}
    alone = {name: distance(a, clip, reduction="none") for name, clip in clips.items()}
    assert alone["B"] != alone["C"]
    original = a.clone()
    for order in ("BC", "CB", "BA"):
        estimate = torch.stack([clips[name] for name in order])
        together = distance_batch(a.expand(2, -1, -1), estimate, reduction="none")
        expected = torch.stack([alone[name] for name in order])
        torch.testing.assert_close(together, expected, rtol=0, atol=0)
    assert torch.equal(a, original)
    for name, value in GOOGLE_ALONE.items():
        assert abs(alone[name].item() - value) < 1e-6
        # The tolerance separates the right value from the reused-reference one.
        assert abs(alone[name].item() - GOOGLE_REUSED[name]) > 1e-5
