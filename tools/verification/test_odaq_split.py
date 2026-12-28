"""Split runs of the installed CPU wheel on short synthetic stereo inputs."""

import hashlib
import json
import os
from pathlib import Path
import runpy
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
launcher_fixture = runpy.run_path(str(HERE / "test_odaq_device.py"))["launcher_fixture"]
SCORER = os.environ.get("ZIMT_ODAQ_SCRIPT", "/odaq.py")
EXACT = ("", ".installed.json", ".calls.json", ".paths", ".peaks")


def split(root, pin, output, *options, **env):
    return subprocess.run(
        [sys.executable, "-IB", HERE / "odaq_split.py", SCORER, root, pin, output, *options],
        env=dict(os.environ, **env), capture_output=True, text=True,
    )


class SplitTest(unittest.TestCase):
    def test_split_equals_one_process_and_refuses_bad_input(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            root = folder / "stage"
            root.mkdir()
            command, pin, pairs = launcher_fixture(root, distinct=True)
            env = dict(os.environ, ZIMT_ODAQ_DEVICE="cpu", ZIMT_OBSERVE_CALLS="1")
            subprocess.run(command, env=env, check=True)

            runs = {}
            for parts in ("1", "3"):
                done = split(root, pin, folder / parts, "--parts", parts)
                self.assertEqual(done.returncode, 0, done.stderr)
                summary = json.loads(done.stdout)
                self.assertEqual((summary["pairs"], summary["channels"], summary["parts"]),
                                 (210, 420, int(parts)))
                self.assertEqual(summary["settings"]["threads"], 1)
                files = {path.name: path.read_bytes() for path in (folder / parts).iterdir()}
                self.assertEqual(
                    set(files),
                    {f"{r}.json{s}" for r in (1, 2) for s in (*EXACT, ".resources", ".process")})
                for path in (folder / parts).iterdir():
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
                runs[parts] = files
                processes = [json.loads(files[f"{r}.json.process"]) for r in (1, 2)]
                pids = {part["pid"] for process in processes for part in process["parts"]}
                self.assertEqual(len(pids), 2 * int(parts))

            # The launcher alone writes the first three files. We compare all five across splits.
            for suffix in EXACT[:3]:
                whole = (root / f"scores{suffix}").read_bytes()
                for files in runs.values():
                    self.assertEqual(files[f"1.json{suffix}"], whole, suffix)
            for suffix in EXACT:
                self.assertEqual(len({files[f"{r}.json{suffix}"]
                                      for files in runs.values() for r in (1, 2)}), 1, suffix)
            self.assertEqual(len(json.loads(runs["3"]["1.json.paths"])), 420)
            self.assertEqual(sum(len(row[2]) for row in json.loads(runs["3"]["1.json.peaks"])), 840)

            wrong = split(root, pin, folder / "wheel", "--parts", "2", ZIMT_WHEEL_SHA256="0" * 64)
            self.assertEqual(wrong.returncode, 2, wrong.stderr)
            self.assertIn("wrong wheel digest", wrong.stderr)
            missing = split(root, pin, folder / "capability", "--parts", "2", "--capability", "none")
            self.assertEqual(missing.returncode, 2, missing.stderr)
            self.assertIn("wrong CPU capability", missing.stderr)

            # Only one part reads this recording.
            changed = root / f"{pairs[-1]['estimate_sha256']}.f32le"
            changed.write_bytes(bytes(len(changed.read_bytes())))
            corrupt = split(root, pin, folder / "corrupt", "--parts", "3")
            self.assertEqual(corrupt.returncode, 2, corrupt.stderr)
            self.assertIn("SHA-256 mismatch", corrupt.stderr)
            for name in ("wheel", "capability", "corrupt"):
                self.assertEqual(list((folder / name).iterdir()), [])
            self.assertNotEqual(hashlib.sha256(changed.read_bytes()).hexdigest(),
                                pairs[-1]["estimate_sha256"])


if __name__ == "__main__":
    unittest.main()
