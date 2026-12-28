"""Check that a failed weekly comparison is named correctly and leaks no input."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("weekly_reference", ROOT / "tools/weekly/reference.py")
reference = importlib.util.module_from_spec(spec)
# The script extends the import path and imports `saved_cases`. Other tests must see neither.
known = "saved_cases" in sys.modules
with mock.patch.object(sys, "path", sys.path[:]):
    spec.loader.exec_module(reference)
if not known:
    del sys.modules["saved_cases"]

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


def save(*lines):
    return f"open(os.environ['GOOGLE_CASES'], 'a').write({chr(10).join(lines) + chr(10)!r})\n"


def stage(name, *, failed=0, withheld=0, above=0):
    """Write what the driver leaves behind for one finished stage."""
    counts = {"stage": name, "failed_inputs": failed, "withheld": withheld}
    return (f"print('STAGE {name}: running', flush=True)\n" + save("Comparisons " + json.dumps(counts))
            + f"print('STAGE_DONE {name} cases=32 above_thresh={above}', flush=True)\n")


def finish(code, restarts=0, **stages):
    report = {"worker_metrics": {"unexpected_restart_count": restarts}, **stages}
    return f"json.dump({report!r}, open(sys.argv[-1], 'w'))\nsys.exit({code})"


def interrupt():
    time.sleep(1)
    raise KeyboardInterrupt


class WeeklyReference(unittest.TestCase):
    def run_driver(self, body, mode="short", **options):
        with tempfile.TemporaryDirectory() as tmp:
            driver = Path(tmp) / "driver.py"
            driver.write_text("import json, os, sys, time\nprint(sys.argv, flush=True)\n" + body)
            cases = Path(tmp) / "cases"
            cases.touch()
            output = io.StringIO()
            # The stand-ins end within milliseconds, so poll them more often than the weekly run does.
            clock = SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: time.sleep(0.05))
            with (mock.patch.object(reference, "DRIVER", driver), mock.patch.dict(reference.LIMITS, {mode: 3}),
                  mock.patch.object(reference, "time", clock),
                  mock.patch.dict(os.environ, {reference.saved_cases.FILE: str(cases), "GITHUB_SHA": "test"}),
                  redirect_stdout(output), redirect_stderr(output)):
                code = 0
                try:
                    reference.campaign(Path(tmp), Path("worker"), mode, SEED, 32, 3, **options)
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

    def test_excuses_a_near_tie_only_in_campaigns_with_a_fresh_seed(self):
        for fresh in (False, True):
            body = STAGE + f"assert ('--excuse-near-tie' in sys.argv) == {fresh}\nraise KeyError"
            code, output = self.run_driver(body, fresh=fresh)
            self.assertIn("NOT MEASURED driver error in short", output)
        build = mock.Mock(WORKER_BIN="worker")
        build.build_cpp_stage_command.return_value = build.build_worker_link_command.return_value = "true"
        with mock.patch.object(reference, "campaign", side_effect=[None, None, SystemExit("stop")]) as campaign:
            self.run_steps(reference.main, modal_fuzz=build, replay=mock.Mock())
        self.assertEqual([(call.args[2], call.kwargs) for call in campaign.call_args_list],
                         [("all", {}), ("short", {"fresh": True}), ("long", {"fresh": True})])

    def test_restarted_worker_is_not_a_difference(self):
        # The driver finishes its later stages after a restart or a withheld input.
        for restarts, kind in ((1, "worker error"), (0, "withheld input")):
            code, output = self.run_driver(
                stage("tied", withheld=1) + stage("short") + finish(1, restarts))
            self.assertEqual(code, 2, output)
            self.assertIn(f"NOT MEASURED {kind} in short, stage tied", output)

    def test_names_the_stage_that_differed(self):
        later = stage("short") + stage("long") + finish(1)
        record = save("Saved comparison " + json.dumps({"stage": "tied", "failed": True}))
        for body in (stage("tied", failed=1), stage("tied", above=1), "print('STAGE tied: running')\n" + record):
            code, output = self.run_driver(stage("adversarial") + body + later, "all")
            self.assertEqual(code, 1, output)
            self.assertIn("FAIL numerical difference in all, stage tied", output)

    def test_names_the_stage_that_crashed(self):
        code, output = self.run_driver(stage("tied") + STAGE + CRASH + "raise ProtocolError(sys.argv)")
        self.assertEqual(code, 2, output)
        self.assertIn("NOT MEASURED worker error in short, stage short", output)

    def test_half_written_line_is_ignored(self):
        whole = "Comparisons " + json.dumps({"stage": "short", "failed_inputs": 0, "withheld": 0}) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            saved = Path(tmp) / "cases"
            saved.write_text(whole + whole[:-9])
            self.assertEqual(reference.since(saved, 0), whole)
        body = STAGE + f"open(os.environ['GOOGLE_CASES'], 'a').write({whole + whole[:-9]!r})\ntime.sleep(60)"
        code, output = self.run_driver(body)
        self.assertEqual(code, 2, output)
        self.assertIn("NOT MEASURED timeout in short, stage short", output)

    def test_time_limits_fit_in_the_workflow(self):
        workflow = (ROOT / ".github/workflows/weekly.yml").read_text()
        (minutes,) = re.findall(r"timeout --kill-after=60s (\d+)m", workflow)
        self.assertLess(sum(reference.LIMITS[mode] for mode in ("all", "short", "long")), 60 * int(minutes))

    def test_worker_that_never_starts_is_a_setup_failure(self):
        """Use the real worker class, with programs that end at once, do not exist or stop later."""
        start = (f"sys.path.insert(0, {str(reference.HARNESS)!r})\nfrom protocol import PersistentPyohrliWorker\n"
                 "print('STAGE gates: running', flush=True)\n"
                 "with PersistentPyohrliWorker(%r, startup_timeout_s=1) as worker:\n    worker.ping()\n")
        once = ("import os, sys; from protocol import GOOGLE_ZIMTOHRLI_COMMIT as commit; "
                "open('started', 'x'); print('READY', 'SSE2', '0x4000', '0x4000', 'stand-in', commit, sep='\\t', flush=True); input()")
        for command, kind in (([sys.executable, "-c", "raise SystemExit(3)"], "setup failure"),
                              ([sys.executable, "-c", "import time; time.sleep(9)"], "setup failure"),
                              (["/no/such/worker"], "setup failure"),
                              ([sys.executable, "-c", once], "worker error")):
            with self.subTest(command):
                # The last program also fails to restart, which is not a failed first start.
                code, output = self.run_driver(
                    f"os.chdir(os.path.dirname(__file__))\nos.environ['PYTHONPATH'] = {str(reference.HARNESS)!r}\n" + start % command, "all")
                self.assertEqual(code, 2, output)
                self.assertIn(f"NOT MEASURED {kind} in all, stage gates", output)

    def test_incomplete_coverage(self):
        code, output = self.run_driver(stage("short") + finish(0, short={"cases": 31, "paths_checked": 31}))
        self.assertEqual(code, 2, output)
        self.assertIn("NOT MEASURED incomplete coverage in short, stage short", output)

    def test_truncated_report(self):
        for code in (0, 1):
            result, output = self.run_driver(STAGE + f"open(sys.argv[-1], 'w').write('{{')\nsys.exit({code})")
            self.assertEqual(result, 2, output)
            self.assertIn("NOT MEASURED driver error in short, stage short", output)

    def test_run_stopped_from_outside(self):
        for body, expected, line in (
                ("", 2, "NOT MEASURED run stopped in short, stage short"),
                (stage("tied", failed=1), 1, "FAIL numerical difference in short, stage tied")):
            with mock.patch.object(reference, "watch", side_effect=lambda *_: interrupt()):
                code, output = self.run_driver(body + STAGE + "time.sleep(60)")
            self.assertEqual(code, expected, output)
            self.assertIn(line, output)

    def test_names_failures_of_steps_in_this_process(self):
        count = "Comparisons " + json.dumps({"stage": "branches", "failed_inputs": 1, "withheld": 0}) + "\n"
        for error, text, expected, line in (
                (ValueError(SEED), "", 2, "driver error"), (ValueError(SEED), count, 1, "numerical difference"),
                (AssertionError(SEED), "", 2, "failed control or internal check"),
                (KeyboardInterrupt(SEED), "", 2, "run stopped"), (KeyboardInterrupt(SEED), count, 1, "numerical difference"),
                (SystemExit("Never reached"), "", 2, "incomplete coverage")):
            with self.subTest(line), tempfile.TemporaryDirectory() as tmp:
                cases, output = Path(tmp) / "cases", io.StringIO()
                cases.touch()
                with (mock.patch.dict(os.environ, {reference.saved_cases.FILE: str(cases)}), redirect_stderr(output),
                      self.assertRaises(SystemExit) as stopped, reference.named("outer"), reference.named("branches")):
                    cases.write_text(text)
                    raise error
                self.assertEqual(stopped.exception.code, expected)
                self.assertIn(f"{line} in branches\n", output.getvalue())
                self.assertNotIn("outer", output.getvalue())
                self.assertNotIn(str(SEED), output.getvalue())

    def run_steps(self, call, **modules):
        """Run a step of the weekly comparison with stand-in modules and return its exit and output."""
        with tempfile.TemporaryDirectory() as tmp:
            cases, output = Path(tmp) / "cases", io.StringIO()
            cases.touch()
            with (mock.patch.dict(os.environ, {reference.saved_cases.FILE: str(cases)}),
                  mock.patch.dict(sys.modules, modules), redirect_stdout(output), redirect_stderr(output),
                  self.assertRaises(SystemExit) as stopped):
                call()
        return stopped.exception.code, output.getvalue()

    def test_restarted_branch_worker_fails(self):
        worker = mock.MagicMock(unexpected_restart_count=1)
        worker.__enter__.return_value = worker
        driver = mock.Mock(PersistentPyohrliWorker=mock.Mock(return_value=worker))
        code, output = self.run_steps(lambda: reference.branch_campaigns("worker", "tmp", {"fixed": 1}),
                                      branches=mock.Mock(), fuzz_driver=driver)
        self.assertEqual(code, 2, output)
        self.assertIn("NOT MEASURED worker error in branches, fixed seed", output)

    def test_branch_campaigns_check_the_near_tie_first_and_excuse_none_in_the_fixed_one(self):
        worker, branches = mock.MagicMock(unexpected_restart_count=0), mock.Mock(NEAR_TIES_ALLOWED=1)
        worker.__enter__.return_value = worker
        driver = mock.Mock(PersistentPyohrliWorker=mock.Mock(return_value=worker))
        google = branches.native.return_value
        with (tempfile.NamedTemporaryFile() as cases, mock.patch.dict(os.environ, {reference.saved_cases.FILE: cases.name}),
              mock.patch.dict(sys.modules, branches=branches, fuzz_driver=driver)):
            reference.branch_campaigns("worker", "tmp", {"fixed": 1, "rotating": 2})
        self.assertEqual(branches.mock_calls, [
            mock.call.native(worker, "tmp"), mock.call.check_near_tie(google),
            mock.call.campaign(google, 1, 200, near_ties=0), mock.call.campaign(google, 2, 200, near_ties=1)])

    def test_names_failures_in_main_and_in_the_replay_control(self):
        build, replay = mock.Mock(WORKER_BIN="worker"), mock.Mock()
        build.build_cpp_stage_command.side_effect = ValueError()
        code, output = self.run_steps(reference.main, modal_fuzz=build, replay=replay)
        self.assertEqual(code, 2, output)
        self.assertIn("NOT MEASURED driver error in the weekly comparison", output)

        build.build_cpp_stage_command.side_effect = None
        build.build_worker_link_command.return_value = "true"
        build.build_cpp_stage_command.return_value = "true"
        replay.control.side_effect = AssertionError()
        with (mock.patch.object(reference, "campaign"), mock.patch.object(reference, "branch_campaigns"),
              mock.patch.object(reference.subprocess, "run", return_value=mock.Mock(returncode=0))):
            code, output = self.run_steps(reference.main, modal_fuzz=build, replay=replay)
        self.assertEqual(code, 2, output)
        self.assertIn("NOT MEASURED failed control or internal check in the replay control", output)

    def test_saved_failure_outranks_a_later_hang(self):
        saved = "open(os.environ['GOOGLE_CASES'], 'a').write('Saved comparison {\"stage\": \"short\", \"failed\": %s}\\n')\n"
        for failed, expected in (("true", 1), ("false", 2)):
            code, output = self.run_driver(STAGE + saved % failed + "time.sleep(60)")
            self.assertEqual(code, expected, output)
            self.assertEqual("Difference found in short" in output, failed == "true", output)

    def test_difference_counts_after_its_input_is_refused(self):
        pair = {"reference": ["a"], "estimate": ["b"]}
        lines = ("Saved comparison " + json.dumps({"stage": "short", "failed": True, "samples_sha256": pair}),
                 "Refused comparison hashes " + json.dumps([["a", "b"]]),
                 "Comparisons " + json.dumps({"stage": "short", "failed_inputs": 1, "withheld": 1}))
        body = STAGE + CRASH + save(*lines)
        code, output = self.run_driver(body + "raise ProtocolError(sys.argv)")
        self.assertEqual(code, 1, output)

    def test_driver_still_prints_what_we_read(self):
        source = (ROOT / "tools/pyohrli_fuzz/fuzz_driver.py").read_text()
        for text in ('print("STAGE adversarial: ', '"STAGE_DONE short"', "above_thresh={"):
            self.assertIn(text, source)


if __name__ == "__main__":
    unittest.main()
