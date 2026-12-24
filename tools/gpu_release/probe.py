"""Run one custom-CUDA check from checks.json inside the GPU sandbox.

Each process of the check is a fresh Python interpreter. pytest exits 0 when
tests skip, so a process passes only if every required test ran and passed.
This is self-qualification: verifyzimtohrli holds the independent verdicts.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLE = HERE / "checks.json"


def outcomes(report, required):
    """Map each required test to passed, failed, skipped or missing, over all its parameters."""
    found = {name: [] for name in required}
    for case in ElementTree.parse(report).iter("testcase"):
        name = case.get("name", "").split("[")[0]
        if name in found:
            bad = [child.tag for child in case if child.tag in ("failure", "error", "skipped")]
            found[name].append(bad[0] if bad else "passed")
    return {name: "missing" if not seen else next((s for s in seen if s != "passed"), "passed")
            for name, seen in found.items()}


def run_process(spec, root):
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.xml"
        command = [sys.executable, "-u", "-m", "pytest", "-q", "-rs", "-s", "-p", "no:cacheprovider",
                   f"--junitxml={report}", *spec["files"]]
        if spec["select"]:
            command += ["-k", spec["select"]]
        code = subprocess.run(command, cwd=root).returncode
        required = (outcomes(report, spec["required"]) if report.is_file()
                    else dict.fromkeys(spec["required"], "missing"))
    ok = code == 0 and bool(required) and set(required.values()) == {"passed"}
    return {"name": spec["name"], "returncode": code, "required": required, "ok": ok}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", required=True)
    args = parser.parse_args(argv)
    table = TABLE.read_bytes()
    checks = {check["id"]: check for check in json.loads(table)["checks"]}
    check = checks.get(args.check)
    if check is None or check["blocked"] or not check["processes"]:
        print(f"GPU_PROBE BLOCKED: {args.check} has nothing this probe can run", flush=True)
        return 2
    # Every process runs, so one failure does not hide another.
    processes = [run_process(spec, ROOT) for spec in check["processes"]]
    record = {"check": args.check, "ok": all(p["ok"] for p in processes), "processes": processes,
              "probe_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "table_sha256": sha256(table).hexdigest()}
    print("\nGPU_PROBE " + json.dumps(record, allow_nan=False, sort_keys=True), flush=True)
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
