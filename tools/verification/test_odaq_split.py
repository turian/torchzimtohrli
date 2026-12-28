"""Split runs of the installed CPU wheel on short synthetic stereo inputs."""

import hashlib
import json
import os
from pathlib import Path
from random import Random
import runpy
import stat
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import torch
from torchzimtohrli import _api

HERE = Path(__file__).resolve().parent
launcher_fixture = runpy.run_path(str(HERE / "test_odaq_device.py"))["launcher_fixture"]
SCORER = os.environ.get("ZIMT_ODAQ_SCRIPT", "/odaq.py")
EXACT = ("", ".installed.json", ".calls.json", ".paths", ".peaks")


def split(root, pin, output, *options, scorer=SCORER, **env):
    return subprocess.run(
        [sys.executable, "-IB", HERE / "odaq_split.py", scorer, root, pin, output, *options],
        env=dict(os.environ, **env), capture_output=True, text=True,
    )


def lengthen(root, pairs):
    """Give two trials enough noise for real alignment paths, and seal the stage again."""
    samples, random = 4_800, Random(1)

    def store(shift, gain):
        channels = [noise[shift + c * 97:][:samples] for c in (0, 1)]
        raw = struct.pack(f"<{2 * samples}f", *(gain * x for channel in channels for x in channel))
        digest = hashlib.sha256(raw).hexdigest()
        (root / f"{digest}.f32le").write_bytes(raw)
        return digest

    # Loud and quiet stretches, so that a delayed copy takes another path.
    noise = [random.uniform(-0.5, 0.5) * (0.02 if i // 900 % 2 else 1) for i in range(9_000)]
    for i, pair in enumerate(pairs[:14]):
        pair.update(samples_per_channel=samples, reference_sha256=store(1_500 * (i // 7), 1),
                    estimate_sha256=store(1_500 * (i // 7) + 400 * (i % 7), 0.6 + 0.2 * (i % 5)))
    raw = json.dumps(dict(version="odaq-v1-bsu", sample_rate=48000, pairs=pairs)).encode()
    (root / "manifest.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@torch.inference_mode()
def score_alone(root, pairs):
    """Diagnose each pair alone, and hash its paths and find its peaks in plain Python."""
    lengths = list(dict.fromkeys(pair["samples_per_channel"] for pair in pairs))
    paths, peaks, padded = [], [], False
    for samples in lengths:
        steps = set()
        for pair in (pair for pair in pairs if pair["samples_per_channel"] == samples):
            pcm = [torch.frombuffer(bytearray((root / f"{pair[f'{role}_sha256']}.f32le").read_bytes()),
                                    dtype=torch.float32).reshape(1, 2, samples)
                   for role in ("reference", "estimate")]
            seen = _api._diagnose(*pcm)
            for lane in (0, 1):
                path = seen.paths[lane].tolist()[:int(seen.lengths[lane])]
                steps.add(len(path))
                paths.append(hashlib.sha256(
                    struct.pack(f"<{2 * len(path)}q", *(i for step in path for i in step))).hexdigest())
                shapes, indices, tops = [], [], []
                for spectrogram in (seen.reference[lane], seen.estimate[lane]):
                    values = [abs(x) for frame in spectrogram.tolist() for x in frame]
                    shapes.append(list(spectrogram.shape))
                    tops.append(max(values))
                    indices.append(values.index(tops[-1]))
                branch = (tops[0] > tops[1]) - (tops[0] < tops[1]) if min(tops) > 0 else 0
                peaks.append([*shapes, indices, branch, [top > 0 for top in tops]])
        # A shorter path is padded when it shares a call with a longer one.
        padded = padded or len(steps) > 1
    return paths, peaks, padded


class SplitTest(unittest.TestCase):
    def test_paths_and_peaks_equal_those_of_each_pair_alone(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            _, _, pairs = launcher_fixture(root, distinct=True)
            pin = lengthen(root, pairs)
            done = split(root, pin, root / "split", "--parts", "2")
            self.assertEqual(done.returncode, 0, done.stderr)
            paths, peaks, padded = score_alone(root, pairs)
            self.assertTrue(padded and len(set(paths)) > 10)
            self.assertEqual({peak[3] for peak in peaks} | {0}, {-1, 0, 1})
            for repeat in (1, 2):
                for suffix, wanted in ((".paths", paths), (".peaks", peaks)):
                    found = json.loads((root / f"split/{repeat}.json{suffix}").read_bytes())
                    self.assertEqual(found, wanted, suffix)

    def test_command_refuses_a_scorer_that_changes_between_repeats(self):
        # The file that a part writes starts with the number of its repeat.
        change = """if Path(sys.argv[3]).name.startswith("REPEAT-"):
    from torchzimtohrli import _api
    real = _api.scale_pair
    _api.scale_pair = lambda a, b: tuple(x * y for x, y in zip(real(a, b), (1.01, 1)))
"""
        main = 'if __name__ == "__main__":\n'
        source = Path(SCORER).read_text()
        self.assertEqual(source.count(main), 1)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            _, pin, _ = launcher_fixture(root, distinct=True)
            for repeat, code in (("9", 0), ("2", 2)):
                scorer = root / f"scorer{repeat}.py"
                planted = change.replace("REPEAT", repeat).replace("\n", "\n    ").rstrip(" ")
                scorer.write_text(source.replace(main, f"{main}    {planted}"))
                done = split(root, pin, root / repeat, "--parts", "1", scorer=scorer)
                self.assertEqual(done.returncode, code, done.stderr)
                self.assertEqual("repeats differ in scores" in done.stderr, code == 2, done.stderr)
                self.assertEqual((root / repeat).exists(), code == 0)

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
                self.assertFalse((folder / name).exists())
            self.assertNotEqual(hashlib.sha256(changed.read_bytes()).hexdigest(),
                                pairs[-1]["estimate_sha256"])


if __name__ == "__main__":
    unittest.main()
