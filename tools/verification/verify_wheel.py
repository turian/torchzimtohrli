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
import urllib.parse
import urllib.request
import zipfile


def reject(reason):
    print(reason, file=sys.stderr)
    raise SystemExit(2)


def _file_url_matches_pin(url, expected_wheel, pin, digest=None):
    if not isinstance(url, str):
        return False
    parsed = urllib.parse.urlparse(url)
    if (
        parsed.scheme != "file"
        or parsed.netloc not in ("", "localhost")
        or parsed.params
        or parsed.query
        or parsed.fragment
    ):
        return False
    target = Path(urllib.request.url2pathname(parsed.path))
    if target.is_symlink() or not target.is_file():
        return False
    if target.resolve() != expected_wheel.resolve():
        return False
    if digest is None:
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return digest == pin


def _recorded_sha256_matches(info, pin, *, url=None, wheel=None, digest=None):
    """Check the recorded digest. digest, if given, is the SHA-256 already read from wheel."""
    if not isinstance(info, dict):
        return False
    has_hash = "hash" in info
    has_hashes = "hashes" in info
    if not has_hash and not has_hashes:
        # uv writes empty archive_info={} for local file:// wheel installs.
        # Allow it only when no unknown keys are present and the file:// wheel
        # target on disk matches expected_wheel and pin.
        if info or wheel is None:
            return False
        return _file_url_matches_pin(url, wheel, pin, digest)
    if has_hash and info["hash"] != "sha256=" + pin:
        return False
    if has_hashes:
        hashes = info["hashes"]
        if not isinstance(hashes, dict) or hashes.get("sha256") != pin:
            return False
    return True


def record_entry(path, data):
    value = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return [path, "sha256=" + value.decode("ascii"), str(len(data))]


def main():
    env = Path(os.environ["VIRTUAL_ENV"])
    name = "torchzimtohrli"
    pin = os.environ["ZIMT_WHEEL_SHA256"]
    dist = importlib.metadata.distribution(name)
    version = dist.version
    if not version or "/" in version or "\\" in version:
        raise SystemExit(2)
    wheel = env / f"{name}-{version}-py3-none-any.whl"
    direct_url = dist.read_text("direct_url.json")
    if direct_url is None:
        reject("wrong wheel origin")
    origin = json.loads(direct_url)
    if not isinstance(origin, dict):
        reject("wrong wheel origin")
    root = Path(sysconfig.get_path("purelib")).resolve() / name
    expected_purelib = Path(
        sysconfig.get_path("purelib", vars={"base": str(env), "platbase": str(env)})
    ).resolve()
    if (
        Path(sys.prefix).resolve() != env.resolve()
        or root != expected_purelib / name
        or wheel.parent.resolve() != env.resolve()
        or wheel.is_symlink()
        or not wheel.is_file()
    ):
        raise SystemExit(2)
    with wheel.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()

    info = origin.get("archive_info")
    if origin.get("url") != wheel.as_uri():
        reject("wrong wheel origin")
    if digest != pin:
        reject("wrong wheel digest")
    if not _recorded_sha256_matches(
        info, pin, url=origin.get("url"), wheel=wheel, digest=digest
    ):
        reject("wrong recorded digest")

    # Bind both RECORDs to the pinned archive, including the installed module bytes.
    record = f"{name}-{version}.dist-info/RECORD"
    metadata = f"{name}-{version}.dist-info/METADATA"
    with zipfile.ZipFile(wheel) as archive:
        try:
            record_bytes = archive.read(record)
        except KeyError:
            reject("wrong wheel RECORD")
        rows = csv.reader(io.StringIO(record_bytes.decode()))
        expected = [record_entry(path, archive.read(path))
                    for path in archive.namelist() if path != record and not path.endswith("/")]
        if sorted(rows) != sorted(expected + [[record, "", ""]]):
            reject("wrong wheel RECORD")
        try:
            metadata_bytes = archive.read(metadata)
        except KeyError:
            reject("wrong wheel METADATA requirements")
        fields = BytesHeaderParser().parsebytes(metadata_bytes)
        reqs = [value.strip() for value in fields.get_all("Requires-Dist", [])]
        if (
            fields.defects
            or fields.get_all("Provides-Extra", []) != ["metrics"]
            or len(reqs) != 3
            or not any(
                re.fullmatch(r"""torch\s*>=\s*2\.4\.0\s*;\s*python_full_version\s*<\s*(['"])3\.15\1""", r)
                for r in reqs
            )
            or not any(
                re.fullmatch(r"""torch\s*>=\s*2\.15\s*;\s*python_full_version\s*>=\s*(['"])3\.15\1""", r)
                for r in reqs
            )
            or not any(
                re.fullmatch(
                    r"""torchmetrics\s*>=\s*1\.9\s*;\s*(?:extra\s*==\s*(['"])metrics\1|\(\s*extra\s*==\s*(['"])metrics\2\s*\))""",
                    r,
                )
                for r in reqs
            )
        ):
            reject("wrong wheel METADATA requirements")
    installed_text = dist.read_text("RECORD")
    if installed_text is None:
        reject("wrong installed RECORD")
    installed = csv.reader(io.StringIO(installed_text))
    modules = [row for row in expected if row[0].startswith(name + "/")]
    if sorted(row for row in installed if row[0].startswith(name + "/")) != sorted(modules):
        reject("wrong installed RECORD")
    owned = set()
    for row in modules:
        file = root.parent / row[0]
        if file.is_symlink() or record_entry(row[0], file.read_bytes()) != row:
            reject("wrong installed module")
        owned.add(file)
    spec = importlib.util.find_spec(name)
    if (spec is None or spec.origin is None
            or Path(spec.origin).resolve() != root / "__init__.py"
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
        # One part of a split run scores only these batches of the plan (odaq_split.py).
        selected = os.environ.get("ZIMT_ODAQ_BATCHES")
        if selected is not None:
            selected = [int(number) for number in selected.split(",")]
        observation = guard(device, json.loads(manifest)["pairs"], selected)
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
        if (scores["device"] != device or scores["manifest_sha256"] != manifest_pin
                or scores.get("batches") != selected):
            reject("wrong ODAQ prediction identity")
        if call_records is not None:
            try:
                payload = json.dumps(call_records, allow_nan=False)
                with open(str(predictions) + ".calls.json", "x",
                          opener=lambda path, flags: os.open(path, flags, 0o600)) as output:
                    output.write(payload)
            except (OSError, TypeError, ValueError):
                reject("cannot write private ODAQ calls")
        receipt = {
            "schema": "installed-odaq-v1", "qualification": "UNMEASURED",
            "manifest_sha256": manifest_pin, "wheel_sha256": pin, "device": device,
            "channels": 420, "predictions_sha256": hashlib.sha256(raw).hexdigest(),
        }
        if selected is not None:
            # The guard has counted these channels. No reader of a complete run accepts this schema.
            receipt.update(schema="installed-odaq-part-v1", channels=2 * len(scores["rows"]),
                           batches=selected)
        with open(str(predictions) + ".installed.json", "x") as output:
            json.dump(receipt, output)


if __name__ == "__main__":
    main()
