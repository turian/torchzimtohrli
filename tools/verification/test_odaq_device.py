"""Hosted controls using the installed CPU wheel and short synthetic stereo inputs."""

import hashlib
try:
    from itertools import batched
except ImportError:
    from itertools import islice

    def batched(iterable, n):
        if n < 1:
            raise ValueError("n must be at least one")
        iterator = iter(iterable)
        while batch := tuple(islice(iterator, n)):
            yield batch
import json
import os
from pathlib import Path
import runpy
import stat
import struct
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


def interleaved_digest(pcm):
    """Hash channel-major stereo binary32 bytes as if they had been transposed."""
    half = len(pcm) // 2
    frames = b"".join(pcm[i : i + 4] + pcm[half + i : half + i + 4] for i in range(0, half, 4))
    return hashlib.sha256(frames).hexdigest()


def launcher_fixture(root, *, distinct=False):
    def store(n, sample):
        # Channel-major, with the channels differing after sample zero.
        channels = [0.0] * (2 * n)
        channels[1], channels[n + 2] = sample, -sample / 2
        pcm = struct.pack(f"<{2 * n}f", *channels)
        key = hashlib.sha256(pcm).hexdigest()
        (root / f"{key}.f32le").write_bytes(pcm)
        return key

    pairs = []
    for i, pair in enumerate(PAIRS):
        n = pair["samples_per_channel"]
        reference = store(n, -(i // 7 + 1) / 32 if distinct else 0)
        estimate = store(n, (i + 1) / 256) if distinct else reference
        pairs.append(dict(pair, id=f"trial{i // 7}/case{i % 7}.wav", ratings=42, mos=50,
                          reference_sha256=reference, estimate_sha256=estimate))
    raw = json.dumps(dict(version="odaq-v1-bsu", sample_rate=48000, pairs=pairs)).encode()
    (root / "manifest.json").write_bytes(raw)
    pin = hashlib.sha256(raw).hexdigest()
    launcher = Path(__file__).with_name("verify-wheel.py")
    # The verifier mounts the scorer at /odaq.py. Our distribution check names its own copy.
    command = [sys.executable, "-IB", launcher, os.environ.get("ZIMT_ODAQ_SCRIPT", "/odaq.py"),
               root, pin, root / "scores", "--device", "cpu"]
    return command, pin, pairs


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
            command, pin, _ = launcher_fixture(root)
            result = root / "scores"
            env = dict(os.environ, ZIMT_ODAQ_DEVICE="cpu")
            env.pop("ZIMT_OBSERVE_CALLS", None)
            # Only the observer expects CUDA. A late identity rejection would leave scores.
            inputs = set(root.iterdir())
            failed = subprocess.run(command, env=dict(env, ZIMT_ODAQ_DEVICE="cuda"),
                                    capture_output=True, text=True)
            self.assertEqual(failed.returncode, 2, failed.stderr)
            self.assertIn("ODAQ blocked: invalid manifest or scoring failure", failed.stderr)
            self.assertEqual(set(root.iterdir()), inputs)

            subprocess.run(command, env=env, check=True)
            self.assertFalse((root / "scores.calls.json").exists())
            self.assertEqual(json.loads((root / "scores.installed.json").read_bytes()), {
                "schema": "installed-odaq-v1", "qualification": "UNMEASURED", "channels": 420,
                "manifest_sha256": pin, "wheel_sha256": os.environ["ZIMT_WHEEL_SHA256"],
                "device": "cpu", "predictions_sha256": hashlib.sha256(result.read_bytes()).hexdigest(),
            })

    def test_launcher_observes_calls(self):
        with TemporaryDirectory() as stage:
            root = Path(stage)

            command, _, pairs = launcher_fixture(root, distinct=True)
            env = dict(os.environ, ZIMT_ODAQ_DEVICE="cpu", ZIMT_OBSERVE_CALLS="1")
            # With no umask, the launcher's own mode decides who can read the calls.
            subprocess.run(command, env=env, check=True, umask=0)
            self.assertEqual(stat.S_IMODE((root / "scores.calls.json").stat().st_mode), 0o600)
            calls = json.loads((root / "scores.calls.json").read_bytes())
            rows = json.loads((root / "scores").read_bytes())["rows"]
            # Compare the two exports from this run in public-call order.
            batches = []
            for n in (32, 31):
                indices = (i for i, pair in enumerate(pairs) if pair["samples_per_channel"] == n)
                batches.extend(batched(indices, 14))
            for call, batch in zip(calls, batches, strict=True):
                self.assertEqual(call, {
                    "fs": 48_000, "dtype": "torch.float32",
                    "preds": [pairs[i]["estimate_sha256"] for i in batch],
                    "target": [pairs[i]["reference_sha256"] for i in batch],
                    "distances": [rows[i]["distances"] for i in batch],
                })
                # A hash over interleaved channels must not pass for the channel-major one.
                for role in ("preds", "target"):
                    for recorded in call[role]:
                        pcm = (root / f"{recorded}.f32le").read_bytes()
                        self.assertNotEqual(interleaved_digest(pcm), recorded)
                for left, right in call["distances"]:
                    self.assertIsInstance(left, float)
                    self.assertIsInstance(right, float)


if __name__ == "__main__":
    unittest.main()
