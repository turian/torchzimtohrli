"""Check that a failed weekly comparison is named correctly and leaks no input."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("weekly_reference", ROOT / "tools/weekly/reference.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

SEED = 8123456789012345678
STAGE = "print('STAGE short: running', flush=True)\n"
CRASH = "class ProtocolError(RuntimeError): pass\n"
# Each stand-in driver leaks its seed, as a real traceback could.
CASES = {
    "numerical difference": (1, STAGE + "print('STAGE_DONE short cases=3 above_thresh=2')\nsys.exit(1)"),
    "timeout": (2, STAGE + "time.sleep(60)"),
    "setup failure": (2, "raise ValueError(sys.argv)"),
    "worker error": (2, STAGE + CRASH + "raise ProtocolError(sys.argv)"),
    "driver killed by a signal": (2, STAGE + "os.kill(os.getpid(), 9)"),
    "failed control or internal check": (2, STAGE + "raise AssertionError(sys.argv)"),
    "driver error": (2, STAGE + "raise KeyError(str(sys.argv))"),
}


class WeeklyReference(unittest.TestCase):
    def run_driver(self, body):
        with tempfile.TemporaryDirectory() as tmp:
            driver = Path(tmp) / "driver.py"
            driver.write_text("import json, os, sys, time\nprint(sys.argv, flush=True)\n" + body)
            cases = Path(tmp) / "cases"
            cases.touch()
            output = io.StringIO()
            with (mock.patch.object(reference, "DRIVER", driver), mock.patch.dict(reference.LIMITS, short=3),
                  mock.patch.dict(os.environ, {reference.saved_cases.FILE: str(cases), "GITHUB_SHA": "test"}),
                  redirect_stdout(output), redirect_stderr(output)):
                code = 0
                try:
                    reference.campaign(Path(tmp), Path("worker"), "short", SEED, 32, 3)
                except SystemExit as stopped:
                    code = stopped.code
        return code, output.getvalue()

    def test_names_each_failure(self):
        for kind, (expected, body) in CASES.items():
            with self.subTest(kind):
                code, output = self.run_driver(body)
                self.assertEqual(code, expected, output)
                self.assertIn(f"{kind} in ", output)
                self.assertNotIn(str(SEED), output)

    def test_restarted_worker_is_not_a_difference(self):
        report = {"worker_metrics": {"unexpected_restart_count": 1}}
        code, output = self.run_driver(
            STAGE + f"print('STAGE_DONE short cases=32 above_thresh=0')\njson.dump({report!r}, open(sys.argv[-1], 'w'))\nsys.exit(1)")
        self.assertEqual(code, 2, output)
        self.assertIn("worker error in short, stage short", output)

    def test_saved_failure_outranks_a_later_hang(self):
        saved = "open(os.environ['GOOGLE_CASES'], 'a').write('Saved comparison {\"failed\": %s}\\n')\n"
        for failed, expected in (("true", 1), ("false", 2)):
            code, output = self.run_driver(STAGE + saved % failed + "time.sleep(60)")
            self.assertEqual(code, expected, output)
            self.assertEqual("Difference found in short" in output, failed == "true", output)

    def test_difference_counts_after_its_input_is_refused(self):
        pair = {"reference": ["a"], "estimate": ["b"]}
        lines = ("Saved comparison " + json.dumps({"failed": True, "samples_sha256": pair}),
                 "Refused comparison hashes " + json.dumps([["a", "b"]]),
                 "Comparisons " + json.dumps({"failed_inputs": 1}))
        body = STAGE + CRASH + f"open(os.environ['GOOGLE_CASES'], 'a').write({chr(10).join(lines) + chr(10)!r})\n"
        code, output = self.run_driver(body + "raise ProtocolError(sys.argv)")
        self.assertEqual(code, 1, output)

    def test_driver_still_prints_what_we_read(self):
        source = (ROOT / "tools/pyohrli_fuzz/fuzz_driver.py").read_text()
        for text in ('print("STAGE adversarial: ', '"STAGE_DONE short"', "above_thresh={"):
            self.assertIn(text, source)


if __name__ == "__main__":
    unittest.main()
