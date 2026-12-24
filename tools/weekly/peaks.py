"""Exhaust one input of the peak scaler at the measured ten-frame anchor."""
import math
import struct

import torch
from torchzimtohrli._perceptual import _DOWN, _UP, _factors


def valid_block(x, anchor, scale=_factors):
    peaks = torch.stack((x, torch.full_like(x, anchor)), dim=1)
    factors = scale(peaks)
    scaled = peaks * factors
    identity = ((x == 0) | (x == anchor))[:, None]
    low = torch.minimum(x, peaks[:, 1])[:, None]
    high = torch.maximum(x, peaks[:, 1])[:, None]
    return bool((torch.isfinite(factors) & (factors > 0) & (~identity | (factors == 1))
                 & (scaled >= low) & (scaled <= high)).all())


def narrowed(peaks):
    """Divide in binary32, which overflows for the smallest peak."""
    other = peaks.flip(1)
    return torch.pow(other / peaks, torch.where(peaks > other, _DOWN, _UP))


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def expected_block(x, anchor, scale=_factors):
    """Compare both scaled peaks with our own copy of the formula, in Python floats."""
    peaks = torch.stack((x, torch.full_like(x, anchor)), dim=1)
    down, up = f32(0.5828284197882053), f32(0.6310239126768997)
    wanted = []
    for pair in peaks.tolist():
        row = []
        for own, other in (pair, pair[::-1]):
            factor = 1.0 if own == 0 or other == 0 else f32(math.pow(other / own, down if own > other else up))
            row.append(f32(own * factor))
        wanted.append(row)
    return torch.equal(peaks * scale(peaks), torch.tensor(wanted, dtype=torch.float32))


def sample():
    """Return zero and several values from every positive finite binary32 exponent."""
    words = [(exponent << 23) | fraction for exponent in range(255)
             for fraction in (0, 1, 0x2AAAAA, 0x555555, 0x7FFFFF)]
    return torch.tensor(words, dtype=torch.int32).view(torch.float32)


def swapped(peaks):
    """Use each exponent for the other side of the comparison."""
    other = peaks.flip(1)
    active = (peaks > 0) & (other > 0)
    ratio = other.double() / peaks.double()
    factors = torch.pow(ratio, torch.where(peaks > other, _UP, _DOWN).double())
    return torch.where(active, factors, 1.0).float()


def main():
    torch.set_flush_denormal(False)
    stop = 0x7F800000
    block = 1 << 20
    # https://github.com/turian/verifyzimtohrli/issues/303#issuecomment-7890682815
    anchor = 54.322349548339844
    smallest = torch.tensor([1], dtype=torch.int32).view(torch.float32)
    if not valid_block(smallest, anchor) or valid_block(smallest, anchor, narrowed):
        raise AssertionError("Expected only the narrowed division to fail")
    print("Caught the planted binary32 division", flush=True)
    values = sample()
    if not expected_block(values, anchor):
        raise AssertionError("A scaled peak differs from the formula")
    for name, mistake in (("swapped exponents", swapped), ("missing scaling", torch.ones_like)):
        if expected_block(values, anchor, mistake):
            raise AssertionError(f"The value check accepted the planted mistake: {name}")
    print("Scaled peaks match on", len(values), "inputs, and both planted mistakes fail", flush=True)
    count = 0
    for start in range(0, stop, block):
        x = torch.arange(start, min(start + block, stop), dtype=torch.int32).view(torch.float32)
        if not valid_block(x, anchor):
            raise AssertionError(f"Scaling invariant failed in block {start}")
        count += x.numel()
        if count % (256 * block) == 0:
            print("Binary32 inputs", count, "of", stop, flush=True)
    if count != stop:
        raise AssertionError("Incomplete sweep")
    print("Peak pairs checked", count, "anchor", anchor)


if __name__ == "__main__":
    main()
