"""Offline controls for the two-cohort input adapter. No study files or network."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import unquote

from benchmarks import odaq_collection as hub


class TestCollection(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.revision = "1" * 40
        self.reference = "2024-icassp/ODAQ_listening_test/a b/reference.wav"
        self.estimate = "2024-icassp/ODAQ_listening_test/a b/test.wav"
        self.files = {
            self.reference: b"ref",
            self.estimate: b"est",
            "2024-icassp/vote.xml": b"1",
            "2024-aes/vote.xml": b"2",
            "2024-icassp/_detailed_license.csv": b"terms",
            "2024-icassp/_license_disclaimer.txt": b"notice",
        }
        pins = {}
        for cohort, vote in [("2024-icassp", 1), ("2024-aes", 2)]:
            names = sorted(n for n in self.files if n.startswith(cohort + "/"))
            lines = [f"{hashlib.sha256(self.files[n]).hexdigest()}  {n}" for n in names]
            pins[cohort] = (
                hub.sha("\n".join(names) + "\n"), hub.sha("\n".join(lines) + "\n"),
                hub.sha('{"trial":[1,' + str(vote) + ']}'),
            )
        self.enterContext(patch.object(hub, "PINS", pins))
        self.importer = SimpleNamespace(ratings=lambda docs: {"trial": [1, sum(map(int, docs))]})
        self.enterContext(patch.object(hub, "urlopen", self.open_url))

    def open_url(self, url, timeout):
        if url == f"https://huggingface.co/api/datasets/{hub.DATASET}/revision/{self.revision}":
            files = [hub.TREE + n for n in self.files] + [
                hub.TREE + "2025-aes/vote.xml", "data/pairs.parquet", "2024-aes/vote.xml"
            ]
            info = {"sha": self.revision, "siblings": [{"rfilename": n} for n in files]}
            return io.BytesIO(json.dumps(info).encode())
        prefix = f"https://huggingface.co/datasets/{hub.DATASET}/resolve/{self.revision}/{hub.TREE}"
        self.assertTrue(url.startswith(prefix))
        self.assertNotIn(" ", url)
        return io.BytesIO(self.files[unquote(url[len(prefix):])])

    def test_members(self):
        groups = hub.download(self.revision, self.root)
        audio, bsu = (hub.Cohort(self.root, k, groups[k], self.importer) for k in hub.PINS)
        self.assertEqual(audio.read("ODAQ/ODAQ_listening_test/a b/reference.wav"), b"ref")
        self.assertEqual(audio.read("ODAQ/_license_disclaimer.txt"), b"notice")
        self.assertEqual(bsu.read("ODAQ/vote.xml"), b"2")
        self.assertEqual(len(audio.namelist()), 5)

    def test_reject_unpinned_or_incomplete_before_fetching_files(self):
        with self.assertRaisesRegex(ValueError, "commit"):
            hub.download("main", self.root)
        del self.files[self.reference]
        with self.assertRaisesRegex(ValueError, "paths"):
            hub.download(self.revision, self.root)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_reject_swapped_audio_and_changed_vote(self):
        self.files[self.reference], self.files[self.estimate] = b"est", b"ref"
        self.files["2024-aes/vote.xml"] = b"3"
        for k, names in hub.download(self.revision, self.root).items():
            with self.assertRaisesRegex(ValueError, "bytes"):
                hub.Cohort(self.root, k, names, self.importer)

    def test_reject_pooled_agreement_with_swapped_cohorts(self):
        groups = hub.download(self.revision, self.root)
        self.importer.ratings = lambda docs: {"trial": [1, 3 - sum(map(int, docs))]}
        for k, names in groups.items():
            with self.assertRaisesRegex(ValueError, "totals"):
                hub.Cohort(self.root, k, names, self.importer)
