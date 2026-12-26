"""Run the manual visibility check against stand-in ``gh`` and ``git`` commands."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github/source-visibility.sh"
SHA = "a" * 40

pytestmark = pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell")


def _command(path, body):
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)


def _run(tmp_path, anonymous, *args):
    _command(tmp_path / "gh", f'''case "$*" in
    *commits/main*) echo {SHA} ;;
    *) echo public ;;
esac
''')
    # ``env -i`` drops the environment, so the log path is written into the stand-in.
    _command(tmp_path / "git", f'''case "$*" in
    *rev-parse*) echo {SHA} ;;
    *ls-remote*) env > "{tmp_path}/anonymous.env"; echo "$*" > "{tmp_path}/anonymous.args"; {anonymous} ;;
esac
''')
    env = os.environ | {
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "GH_TOKEN": "stand-in-credential",
    }
    return subprocess.run(
        ["sh", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=60,
    )


@pytest.mark.parametrize("args", [("check",), ("apply", SHA)])
def test_anonymous_readback_prints_a_receipt(tmp_path, args):
    result = _run(tmp_path, f'printf "%s\\trefs/heads/main\\n" {SHA}', *args)
    assert result.returncode == 0, result.stderr
    receipt = result.stdout.splitlines()[-1]
    assert receipt.startswith(
        "RECEIPT source-visibility repo=turian/torchzimtohrli visibility=public "
        f"anonymous_main={SHA} checked_utc="
    )
    seen = (tmp_path / "anonymous.env").read_text()
    assert "stand-in-credential" not in seen and "HOME=/dev/null\n" in seen
    assert "https://github.com/turian/torchzimtohrli.git" in (tmp_path / "anonymous.args").read_text()


@pytest.mark.parametrize("anonymous, args", [
    ("exit 128", ("check",)),
    ("true", ("check",)),
    (f'printf "%s\\trefs/heads/main\\n" {"b" * 40}', ("apply", SHA)),
])
def test_failed_anonymous_readback_prints_no_receipt(tmp_path, anonymous, args):
    result = _run(tmp_path, anonymous, *args)
    assert result.returncode == 1
    assert "FAIL" in result.stderr
    assert "RECEIPT" not in result.stdout
