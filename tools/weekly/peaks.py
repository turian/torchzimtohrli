"""Exhaust one input of the peak scaler at the measured ten-frame anchor."""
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
