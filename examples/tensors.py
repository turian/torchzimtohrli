"""Score predictions, accumulate waveform means and check a local derivative."""

import torch

from torchzimtohrli import Zimtohrli
from torchzimtohrli.functional import zimtohrli


def main(device: str = "cpu") -> None:
    t = torch.arange(192, dtype=torch.float32, device=device)
    target = (0.5 * torch.sin(2 * torch.pi * 440 * t / 48_000)).repeat(2, 1)
    preds = torch.stack((target[0], target[1].roll(23) * 0.6)).requires_grad_()
    values = zimtohrli(preds, target, fs=48_000)
    print("Raw distances", values.detach().tolist())
    assert values.shape == (2,) and values[0] < values[1]
    values[1].backward()
    assert torch.isfinite(preds.grad).all() and preds.grad[1].abs().max() > 0
    assert torch.count_nonzero(preds.grad[0]) == 0

    metric = Zimtohrli(fs=48_000).to(device)
    metric.update(preds[0], target[0])
    metric.update(preds[1], target[1])
    print("Mean distance", metric.compute().item())
    torch.testing.assert_close(metric.compute(), values.detach().mean())
    metric.reset()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    main(parser.parse_args().device)
