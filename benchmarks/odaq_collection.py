"""Fetch the historical ODAQ v1 + BSU inputs for the pinned verification importer."""

import argparse
import hashlib
import json
import re
import runpy
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote
from urllib.request import urlopen

DATASET = "turian/ODAQ-Collection"
TREE = "odaq-collection/"
# Per cohort, SHA-256 of sorted paths, sha256sum lines and [vote count, sum] by trial.
# Paths are relative to TREE and each line ends in LF.
PINS = {
    "2024-icassp": (
        "8db1eb0120e87c786899b02665cb961bc18196570666099a10ec8d11a7f04d25",
        "d4e29eb571e86511804585ff3210094baf383f0e13d8a274de520c65b20431b2",
        "f5f202a9490a84d1fc3dd9b013239f6ee8dbef9d0128e6af48b2c4798ddee0dc",
    ),
    "2024-aes": (
        "3c952c0e3eaac16fe27a202d0f664bdd6829ead78da7268e1dba580646ff50bc",
        "90a56ec86c6710094e2410adfd270d750f04cf82372bec659ba411e8ed360c7c",
        "4dd5a05989655edf6e0c255e83c39fb805fc85a2fc8b17e0bcc082a61aac1a3b",
    ),
}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def select(files):
    selected = {}
    for cohort, (paths, _, _) in PINS.items():
        names = sorted(
            name for name in files
            if (name.startswith(cohort + "/") and name.endswith(".xml"))
            or (cohort == "2024-icassp" and (
                name in ("2024-icassp/_detailed_license.csv", "2024-icassp/_license_disclaimer.txt")
                or (name.startswith("2024-icassp/ODAQ_listening_test/") and name.endswith(".wav"))
            ))
        )
        if any("\n" in name for name in names) or sha("".join(n + "\n" for n in names)) != paths:
            raise ValueError("unexpected ODAQ paths")
        selected[cohort] = names
    return selected


def download(revision, root):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected a full Hub commit")
    start = time.monotonic()
    with urlopen(f"https://huggingface.co/api/datasets/{DATASET}/revision/{revision}", timeout=60) as r:
        info = json.load(r)
    if info["sha"] != revision:
        raise ValueError("unexpected Hub revision")
    files = [item["rfilename"] for item in info["siblings"]]
    groups = select([name[len(TREE):] for name in files if name.startswith(TREE)])
    names = [name for group in groups.values() for name in group]
    print(f"Fetching {DATASET}@{revision} (0/{len(names)}, ETA pending)", flush=True)

    def fetch(name):
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{TREE}{quote(name)}"
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=90) as r, path.open("xb") as out:
            while chunk := r.read(1024 * 1024):
                out.write(chunk)
        return path.stat().st_size

    size = 0
    with ThreadPoolExecutor(max_workers=4) as workers:
        pending = [workers.submit(fetch, name) for name in names]
        for i, result in enumerate(as_completed(pending), 1):
            if result.exception():
                for future in pending:
                    future.cancel()
            size += result.result()
            if i % 25 == 0 or i == len(names):
                elapsed = time.monotonic() - start
                eta = elapsed * (len(names) - i) / i
                print(f"{i}/{len(names)} files, {size} bytes, {elapsed:.1f}s, ETA ~{eta:.0f}s", flush=True)
    return groups


class Cohort:
    """Expose only the reviewed members under the importer's historical names."""

    def __init__(self, root, cohort, names, importer):
        _, expected, votes = PINS[cohort]
        hashes = hashlib.sha256()
        self.members = {}
        for name in names:
            path = root / name
            with path.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            hashes.update(f"{checksum}  {name}\n".encode())
            self.members["ODAQ/" + name.removeprefix(cohort + "/")] = path
        if hashes.hexdigest() != expected:
            raise ValueError("ODAQ source bytes changed")
        totals = importer.ratings(self.read(n) for n in self.members if n.endswith(".xml"))
        if sha(json.dumps(totals, sort_keys=True, separators=(",", ":"))) != votes:
            raise ValueError("ODAQ cohort totals changed")
        print(f"Verified {cohort} SHA-256 {expected}", flush=True)

    def namelist(self):
        return self.members.keys()

    def read(self, name):
        return self.members[name].read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision")
    parser.add_argument("importer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--decoder-sha256")
    args = parser.parse_args()
    importer = SimpleNamespace(**runpy.run_path(str(args.importer)))
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp)
        groups = download(args.revision, root)
        audio, bsu = (Cohort(root, key, groups[key], importer) for key in ("2024-icassp", "2024-aes"))
        totals = importer.inventory(audio, bsu)
        print("Decoding ODAQ with the original importer, ETA pending", flush=True)
        importer.stage(audio, totals, args.output, args.decoder_sha256)


if __name__ == "__main__":
    # Workers keep stderr private because decoder diagnostics can include member names.
    main()
