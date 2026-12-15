"""Hosted controls using the installed CPU wheel and short synthetic stereo inputs."""

import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torchzimtohrli import _api, functional

guard = runpy.run_path(str(Path(__file__).with_name("odaq_device.py")))["guard"]
# Alternate whole trials, longer first. Each duration ends with a seven-row batch.
PAIRS = [{"channels": 2, "samples_per_channel": n} for n in [32, 31] * 15 for _ in range(7)]


def score(rows=14, samples=32):
    x = torch.linspace(-0.5, 0.5, samples).expand(rows, 2, samples)
    return functional.zimtohrli(x, -x, fs=48_000)


class DeviceTest(unittest.TestCase):
    @torch.inference_mode()
    def test_coverage(self):
        with self.assertRaisesRegex(ValueError, "incomplete ODAQ"), guard("cpu", PAIRS):
            score()
        with self.assertRaisesRegex(ValueError, "unexpected ODAQ batch"), guard("cpu", PAIRS):
            score(7)

    @torch.inference_mode()
    def test_devices(self):
        x = torch.zeros(14, 2, 32)
        with self.assertRaisesRegex(ValueError, "input device"), guard("cuda", PAIRS):
            score()
        with self.assertRaisesRegex(ValueError, "input device"), guard("cpu", PAIRS):
            functional.zimtohrli(x, x.to("meta"))

        forward, align = functional.zimtohrli, _api.align

        def wrong_output(*args, **kwargs):
            return forward(*args, **kwargs).to("meta")

        def wrong_path(*args, **kwargs):
            path, lengths = align(*args, **kwargs)
            return path.to("meta"), lengths

        with patch.object(functional, "zimtohrli", wrong_output):
            with self.assertRaisesRegex(ValueError, "output device"), guard("cpu", PAIRS):
                score()
        with patch.object(_api, "align", wrong_path):
            with self.assertRaisesRegex(ValueError, "NSIM operand device"), guard("cpu", PAIRS):
                score()

    @torch.inference_mode()
    def test_nsim_coverage(self):
        forward, nsim = functional.zimtohrli, _api.nsim

        def bypass(*args, **kwargs):
            with patch.object(_api, "nsim", nsim):
                return forward(*args, **kwargs)

        def duplicate(*args, **kwargs):
            forward(*args, **kwargs)
            return forward(*args, **kwargs)

        for mutation in (bypass, duplicate):
            with patch.object(functional, "zimtohrli", mutation):
                with self.assertRaisesRegex(ValueError, "one NSIM call"), guard("cpu", PAIRS):
                    score()
        self.assertIs(functional.zimtohrli, forward)
        self.assertIs(_api.nsim, nsim)

    def test_launcher_rejects_wrong_device_then_recovers(self):
        # Exercise the real installed launcher with two short synthetic durations.
        with TemporaryDirectory() as stage:
            root = Path(stage)
            pairs = []
            for i, pair in enumerate(PAIRS):
                pcm = bytes(8 * pair["samples_per_channel"])
                key = hashlib.sha256(pcm).hexdigest()
                (root / f"{key}.f32le").write_bytes(pcm)
                pairs.append(dict(pair, id=f"trial{i // 7}/case{i % 7}.wav", ratings=42, mos=50,
                                  reference_sha256=key, estimate_sha256=key))
            raw = json.dumps(dict(version="odaq-v1-bsu", sample_rate=48000, pairs=pairs)).encode()
            (root / "manifest.json").write_bytes(raw)
            pin = hashlib.sha256(raw).hexdigest()
            launcher = Path(__file__).with_name("verify-wheel.py")
            result = root / "scores"
            command = [sys.executable, "-IB", launcher, "/odaq.py", root, pin, result,
                       "--device", "cpu"]
            # Only the observer expects CUDA. A late identity rejection would leave scores.
            inputs = set(root.iterdir())
            failed = subprocess.run(command, env=dict(os.environ, ZIMT_ODAQ_DEVICE="cuda"),
                                    capture_output=True, text=True)
            self.assertEqual(failed.returncode, 2, failed.stderr)
            self.assertIn("ODAQ blocked: invalid manifest or scoring failure", failed.stderr)
            self.assertEqual(set(root.iterdir()), inputs)

            subprocess.run(command, env=dict(os.environ, ZIMT_ODAQ_DEVICE="cpu"), check=True)
            self.assertEqual(json.loads((root / "scores.installed.json").read_bytes()), {
                "schema": "installed-odaq-v1", "qualification": "UNMEASURED", "channels": 420,
                "manifest_sha256": pin, "wheel_sha256": os.environ["ZIMT_WHEEL_SHA256"],
                "device": "cpu", "predictions_sha256": hashlib.sha256(result.read_bytes()).hexdigest(),
            })


if __name__ == "__main__":
    unittest.main()
