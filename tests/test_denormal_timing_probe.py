"""TEMPORARY measurement for CI runs. It asserts nothing about time."""

import platform
import time
import warnings
from pathlib import Path

import torch

from torchzimtohrli import distance_batch
from torchzimtohrli._filterbank import frame_energy
from torchzimtohrli._resonator import drive


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _subnormal_share(values: torch.Tensor) -> float:
    tiny = torch.finfo(torch.float32).smallest_normal
    return ((values != 0) & (values.abs() < tiny)).float().mean().item()


def test_report_impulse_and_noise_cpu_time():
    lanes, samples = 8, 48_000
    impulse = torch.zeros(lanes, 1, samples)
    impulse[:, 0, 0] = 1.0
    noise = torch.rand(lanes, 1, samples, generator=torch.Generator().manual_seed(3)) * 2 - 1
    seconds: dict[str, list[float]] = {}
    shares = {}
    for _ in range(2):
        for flush in (False, True):
            for name, x in (("impulse", impulse), ("noise", noise)):
                supported = torch.set_flush_denormal(flush)
                try:
                    with torch.no_grad():
                        start = time.process_time()
                        signal = drive(x[:, 0])
                        mid = time.process_time()
                        energy = frame_energy(signal)
                        end = time.process_time()
                        distance_batch(x, 0.5 * x)
                        total = time.process_time() - end
                finally:
                    torch.set_flush_denormal(False)
                key = f"{name}/flush={flush}"
                for stage, value in (("drive", mid - start), ("energy", end - mid), ("score", total)):
                    seconds.setdefault(f"{key}/{stage}", []).append(round(value, 3))
                shares[key] = (_subnormal_share(signal), _subnormal_share(energy))
    ratios = {
        f"{stage}/flush={flush}": min(seconds[f"impulse/flush={flush}/{stage}"])
        / min(seconds[f"noise/flush={flush}/{stage}"])
        for flush in (False, True)
        for stage in ("drive", "energy", "score")
    }
    warnings.warn(
        f"G3 denormal probe: model={_cpu_model()!r}, flush supported={supported}, "
        f"threads={torch.get_num_threads()}, cpu={torch.backends.cpu.get_cpu_capability()}, "
        f"torch={torch.__version__}, seconds={seconds}, subnormal shares (drive, energy)={shares}, "
        f"impulse/noise ratios={ {k: round(v, 3) for k, v in ratios.items()} }",
        UserWarning,
        stacklevel=1,
    )
