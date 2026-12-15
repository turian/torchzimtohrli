"""Exercise CLI shapes and timing units without allocating waveforms."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from benchmarks import measure


def arguments(profile, batch, channels=2, case="checkpoint"):
    return [profile, "--case", case, "--batch", str(batch), "--channels", str(channels)]


class MeasurementWorkload(unittest.TestCase):
    def test_complete_stereo_checkpoints_count_programme_seconds_once(self):
        for batch in (1, 2, 8, 14, 16, 32):
            for profile in ("functional", "batch", "sequential", "google", "challenge"):
                with self.subTest(batch=batch, profile=profile):
                    args = measure.parse_args(arguments(profile, batch))
                    shape, seconds = measure.workload(args, {})
                    self.assertEqual(shape, (batch, 2, 384_000))
                    self.assertEqual(seconds, batch * 8)

    def test_unlisted_batch_and_too_many_workers_are_usage_errors(self):
        invalid = (arguments("google", 15), arguments("google", 16) + ["--workers", "17"])
        for argv in invalid:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                measure.parse_args(argv)
            self.assertEqual(exc.exception.code, 2)
        args = measure.parse_args(arguments("google", 16) + ["--workers", "16"])
        self.assertEqual(args.workers, 16)

    def test_stress_limit_applies_per_call_before_staging(self):
        for profile in ("functional", "batch"):
            for batch, channels in ((16, 2), (32, 1), (32, 2)):
                argv = arguments(profile, batch, channels, "stress")
                with redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(measure.main(argv), 2)
                report = json.loads(out.getvalue())
                self.assertEqual(report["shape"], [batch, channels, 480_000])
                self.assertEqual(report["status"], "BLOCKED")
                self.assertIn("28 channel pairs", report["reason"])
                self.assertNotIn("pair_sha256", report)
                self.assertNotIn("seconds", report)
            for batch, channels in ((14, 2), (16, 1)):
                args = measure.parse_args(arguments(profile, batch, channels, "stress"))
                self.assertEqual(measure.workload(args, {})[1], batch * 10)
        for profile in ("sequential", "google", "challenge"):
            args = measure.parse_args(arguments(profile, 32, case="stress"))
            self.assertEqual(measure.workload(args, {}), ((32, 2, 480_000), 320))
