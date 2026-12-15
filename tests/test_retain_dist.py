"""Exercise both directions on real module payloads with the detached checker."""

import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

import pytest
from test_dist import write_modules

from tools import check_dist
from tools.check_dist import ARCHIVES, NAME, ROOT, SCHEMA, VERSION

FILES = (*ARCHIVES, "manifest.json")


@pytest.fixture
def pair(tmp_path):
    source = tmp_path.resolve() / "dist"
    source.mkdir()
    modules = {p.name: p.read_bytes() for p in (ROOT / "src" / NAME).glob("*.py")}
    rows = [{
        "filename": name,
        "sha256": write_modules(source / name, modules),
        "module_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in modules.items()},
        "metadata": {"name": NAME, "version": VERSION},
    } for name in ARCHIVES]
    raw = (json.dumps({"schema": SCHEMA, "artifacts": rows}, indent=2) + "\n").encode()
    (source / "manifest.json").write_bytes(raw)
    (source / "manifest.json.sha256").write_text("untrusted sidecar")
    return source, hashlib.sha256(raw).hexdigest()


def test_detached_copy_and_restore(pair, tmp_path):
    source, pin = pair
    saved, restored = source.parent / "saved", source.parent / "restored"

    script = tmp_path / "check_dist.py"
    script.write_bytes(Path(check_dist.__file__).read_bytes())

    def run(start, end, *args):
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", script, "--verify-manifest",
             start / "manifest.json", "--copy-to", end, *args],
            cwd=tmp_path, env=os.environ | {"PATH": ""}, capture_output=True, text=True, timeout=10,
        )

    for args in ([], ["--expected-sha256", "0" * 64]):
        assert run(source, saved, *args).returncode == 2
        assert not saved.exists()
    for start, end in ((source, saved), (saved, restored)):
        result = run(start, end, "--expected-sha256", pin)
        assert result.returncode == 0, result.stderr
        assert stat.S_IMODE(end.stat().st_mode) == 0o700
        assert {p.name for p in end.iterdir()} == set(FILES)
        for name in FILES:
            assert stat.S_IMODE((end / name).stat().st_mode) == 0o600
            assert (end / name).read_bytes() == (source / name).read_bytes()
            assert not (end / name).samefile(start / name)


@pytest.mark.parametrize("name", FILES)
def test_reject_changed_missing_or_linked_input_then_restore(pair, name):
    source, pin = pair
    saved, restored = source.parent / "saved", source.parent / "restored"
    check_dist.copy_pair(source, saved, pin)
    member = saved / name
    member.write_bytes(member.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        check_dist.copy_pair(saved, restored, pin)
    member.unlink()
    with pytest.raises(FileNotFoundError):
        check_dist.copy_pair(saved, restored, pin)
    member.symlink_to(source / name)
    with pytest.raises(ValueError, match="expected a regular"):
        check_dist.copy_pair(saved, restored, pin)
    assert not restored.exists()
    member.unlink()
    member.write_bytes((source / name).read_bytes())
    check_dist.copy_pair(saved, restored, pin)
    assert (restored / name).read_bytes() == member.read_bytes()


def test_no_overwrite_or_linked_directories(pair):
    source, pin = pair
    tmp_path = source.parent
    existing = tmp_path / "existing"
    existing.mkdir()
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    for start, end in ((source, existing), (source, link), (link / "dist", source.parent / "saved"),
                       (source, link / "saved")):
        with pytest.raises(OSError):
            check_dist.copy_pair(start, end, pin)
    assert not list(existing.iterdir())
    assert not (source.parent / "saved").exists()
    marker = existing / "manifest.json"
    marker.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        check_dist.copy_pair(source, existing, pin)
    assert marker.read_bytes() == b"keep"


@pytest.mark.parametrize("name", FILES)
def test_recheck_copied_bytes_and_remove_partial_copy(pair, monkeypatch, name):
    source, pin = pair
    target = source.parent / "saved"
    copy = check_dist.shutil.copyfileobj

    def corrupt(src, dst):
        copy(src, dst)
        if os.path.samefile(src.fileno(), source / name):
            dst.write(b"changed in transit")

    with monkeypatch.context() as fault:
        fault.setattr(check_dist.shutil, "copyfileobj", corrupt)
        with pytest.raises(ValueError) as error:
            check_dist.copy_pair(source, target, pin)
    expected = (
        f"archive SHA-256 mismatch: {name}" if name in ARCHIVES else "manifest SHA-256 mismatch"
    )
    assert str(error.value) == expected
    assert not target.exists()
    check_dist.copy_pair(source, target, pin)
    for member in FILES:
        assert (target / member).read_bytes() == (source / member).read_bytes()
