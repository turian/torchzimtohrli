"""Check the installed wheel in the scoring process before accepting its output."""

import base64
from contextlib import nullcontext
import csv
from email.parser import BytesHeaderParser
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import runpy
import sys
import sysconfig
import zipfile

env = Path(os.environ["VIRTUAL_ENV"])
name = "torchzimtohrli"
wheel = env / "torchzimtohrli-0.9.0-py3-none-any.whl"
pin = os.environ["ZIMT_WHEEL_SHA256"]
dist = importlib.metadata.distribution(name)
origin = json.loads(dist.read_text("direct_url.json"))
root = Path(sysconfig.get_path("purelib")) / name
if (Path(sys.prefix) != env or root.resolve() != env / "lib/python3.13/site-packages" / name
        or dist.version != "0.9.0" or wheel.is_symlink() or not wheel.is_file()):
    raise SystemExit(2)
with wheel.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()


def reject(reason):
    print(reason, file=sys.stderr)
    raise SystemExit(2)


info = origin.get("archive_info")
if origin.get("url") != wheel.as_uri():
    reject("wrong wheel origin")
if digest != pin:
    reject("wrong wheel digest")
if (not isinstance(info, dict)
        or info.get("hash", "sha256=" + pin) != "sha256=" + pin
        or info.get("hashes", {}).get("sha256", pin) != pin):
    reject("wrong recorded digest")


def record_entry(path, data):
    value = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return [path, "sha256=" + value.decode("ascii"), str(len(data))]


# Bind both RECORDs to the pinned archive, including the installed module bytes.
record = f"{name}-0.9.0.dist-info/RECORD"
metadata = f"{name}-0.9.0.dist-info/METADATA"
with zipfile.ZipFile(wheel) as archive:
    rows = csv.reader(io.StringIO(archive.read(record).decode()))
    expected = [record_entry(path, archive.read(path))
                for path in archive.namelist() if path != record and not path.endswith("/")]
    if sorted(rows) != sorted(expected + [[record, "", ""]]):
        reject("wrong wheel RECORD")
    fields = BytesHeaderParser().parsebytes(archive.read(metadata))
    reqs = [value.strip() for value in fields.get_all("Requires-Dist", [])]
    if (
        fields.defects
        or fields.get_all("Provides-Extra", []) != ["metrics"]
        or len(reqs) != 2
        or not any(re.fullmatch(r"torch\s*>=\s*2\.14\.1", r) for r in reqs)
        or not any(
            re.fullmatch(
                r"""torchmetrics\s*>=\s*1\.9\s*;\s*(?:extra\s*==\s*['"]metrics['"]|\(\s*extra\s*==\s*['"]metrics['"]\s*\))""",
                r,
            )
            for r in reqs
        )
    ):
        reject("wrong wheel METADATA requirements")
installed = csv.reader(io.StringIO(dist.read_text("RECORD")))
modules = [row for row in expected if row[0].startswith(name + "/")]
if sorted(row for row in installed if row[0].startswith(name + "/")) != sorted(modules):
    reject("wrong installed RECORD")
owned = set()
for row in modules:
    file = root.parent / row[0]
    if file.is_symlink() or record_entry(row[0], file.read_bytes()) != row:
        reject("wrong installed module")
    owned.add(file)
if (Path(importlib.util.find_spec(name).origin) != root / "__init__.py"
        or not set(root.iterdir()) <= owned):
    raise SystemExit(2)
if sys.argv[1:] == ["--check-only"]:
    sys.exit(0)
sys.argv = sys.argv[1:]
observation = nullcontext()
device = os.environ.get("ZIMT_ODAQ_DEVICE")
if device is not None:
    # The ODAQ positional arguments are stage, manifest digest and output.
    manifest = (Path(sys.argv[1]) / "manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != sys.argv[2]:
        reject("wrong ODAQ manifest digest")
    guard = runpy.run_path(str(Path(__file__).with_name("odaq_device.py")))["guard"]
    observation = guard(device, json.loads(manifest)["pairs"])
    manifest_pin, predictions = sys.argv[2], Path(sys.argv[3])
with observation as call_records:
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    except SystemExit as result:
        if result.code not in (0, None):
            raise
if name not in sys.modules:
    raise SystemExit(2)
for key, module in tuple(sys.modules.items()):
    if key == name or key.startswith(name + "."):
        path = Path(module.__file__).resolve()
        filename = "__init__.py" if key == name else key.split(".")[-1] + ".py"
        if path != root / filename or path not in owned:
            raise SystemExit(2)

# The scorer uses a fresh private path. Only a complete, observed replay gets a receipt.
if device is not None:
    raw = predictions.read_bytes()
    scores = json.loads(raw)
    if scores["device"] != device or scores["manifest_sha256"] != manifest_pin:
        reject("wrong ODAQ prediction identity")
    if call_records is not None:
        try:
            payload = json.dumps(call_records, allow_nan=False)
            with open(str(predictions) + ".calls.json", "x",
                      opener=lambda path, flags: os.open(path, flags, 0o600)) as output:
                output.write(payload)
        except (OSError, TypeError, ValueError):
            reject("cannot write private ODAQ calls")
    with open(str(predictions) + ".installed.json", "x") as output:
        json.dump({
            "schema": "installed-odaq-v1", "qualification": "UNMEASURED",
            "manifest_sha256": manifest_pin, "wheel_sha256": pin, "device": device,
            "channels": 420, "predictions_sha256": hashlib.sha256(raw).hexdigest(),
        }, output)
