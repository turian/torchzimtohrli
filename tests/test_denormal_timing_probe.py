"""TEMPORARY measurement for one CI run. It asserts nothing about time."""

import time
import warnings

import torch

from torchzimtohrli import distance_batch


def test_report_impulse_and_noise_cpu_time():
    lanes, samples = 8, 48_000
    impulse = torch.zeros(lanes, 1, samples)
    impulse[:, 0, 0] = 1.0
    noise = torch.rand(lanes, 1, samples, generator=torch.Generator().manual_seed(3)) * 2 - 1
    seconds: dict[tuple[str, bool], list[float]] = {}
    for _ in range(2):
        for flush in (False, True):
            for name, x in (("impulse", impulse), ("noise", noise)):
                supported = torch.set_flush_denormal(flush)
                try:
                    with torch.no_grad():
                        start = time.process_time()
                        distance_batch(x, 0.5 * x)
                        elapsed = time.process_time() - start
                finally:
                    torch.set_flush_denormal(False)
                seconds.setdefault((name, flush), []).append(elapsed)
    report = {f"{name}/flush={flush}": [round(s, 3) for s in v] for (name, flush), v in seconds.items()}
    ratios = {
        flush: min(seconds[("impulse", flush)]) / min(seconds[("noise", flush)])
        for flush in (False, True)
    }
    warnings.warn(
        f"G3 denormal probe: flush supported={supported}, threads={torch.get_num_threads()}, "
        f"cpu={torch.backends.cpu.get_cpu_capability()}, seconds={report}, "
        f"impulse/noise ratio without flush={ratios[False]:.3f}, with flush={ratios[True]:.3f}",
        UserWarning,
        stacklevel=1,
    )
