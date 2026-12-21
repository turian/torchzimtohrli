"""Exhaust one input of the peak scaler at the measured ten-frame anchor."""
import torch
from torchzimtohrli._perceptual import _factors


def main():
    torch.set_flush_denormal(False)
    stop = 0x7F800000
    block = 1 << 20
    # https://github.com/turian/verifyzimtohrli/issues/303#issuecomment-7890682815
    anchor = 54.322349548339844
    smallest = torch.tensor([1], dtype=torch.int32).view(torch.float32)
    if smallest.item() <= 0 or torch.isfinite(anchor / smallest).any():
        raise AssertionError("Expected the narrowed division control to overflow")
    count = 0
    for start in range(0, stop, block):
        x = torch.arange(start, min(start + block, stop), dtype=torch.int32).view(torch.float32)
        peaks = torch.stack((x, torch.full_like(x, anchor)), dim=1)
        factors = _factors(peaks)
        scaled = peaks * factors
        identity = ((x == 0) | (x == anchor))[:, None]
        low = torch.minimum(x, peaks[:, 1])[:, None]
        high = torch.maximum(x, peaks[:, 1])[:, None]
        valid = (torch.isfinite(factors) & (factors > 0) & (~identity | (factors == 1))
                 & (scaled >= low) & (scaled <= high))
        if not valid.all():
            raise AssertionError(f"Scaling invariant failed in block {start}")
        count += x.numel()
        if count % (256 * block) == 0:
            print("Binary32 inputs", count, "of", stop, flush=True)
    if count != stop:
        raise AssertionError("Incomplete sweep")
    print("Peak pairs checked", count, "anchor", anchor)


if __name__ == "__main__":
    main()
