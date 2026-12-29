"""Unit tests and planted negative controls for scripts/dependencies.py."""

from __future__ import annotations

from email.message import Message
import importlib.util
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import types
from urllib.request import HTTPSHandler, build_opener
from urllib.response import addinfourl

import pytest

from scripts import dependencies

REPO_ROOT = Path(__file__).resolve().parents[1]
SETUP_UV_SHA = "1db35dd8eee11c5894872e0b383ae6c406cf738d"
SETUP_UV_REF = f"astral-sh/setup-uv@{SETUP_UV_SHA}"
VALID_CHECKSUM_A = "bf65ac1a0af10f92c522d91ac096c7c0a39657647b155577e7836c2cbbb4526c"
VALID_CHECKSUM_B = "e419bf07533bdbf48795fc793601c834dd79db57a8c49ce8e25cfe3a8639958d"


def _direct_workflow(with_inputs: dict[str, object]) -> dict[str, object]:
    return {
        "jobs": {
            "build": {
                "runs-on": "ubuntu-24.04",
                "steps": [
                    {
                        "uses": SETUP_UV_REF,
                        "with": with_inputs,
                    }
                ],
            }
        }
    }


def _matrix_include_workflow(rows: list[dict[str, object]], checksum_expr: str = "${{ matrix.uv_checksum }}") -> dict[str, object]:
    return {
        "jobs": {
            "smoke": {
                "runs-on": "${{ matrix.os }}",
                "strategy": {
                    "fail-fast": False,
                    "matrix": {
                        "include": rows,
                    },
                },
                "steps": [
                    {
                        "uses": SETUP_UV_REF,
                        "with": {
                            "version": "0.13.10",
                            "checksum": checksum_expr,
                        },
                    }
                ],
            }
        }
    }


def test_check_workflow_accepts_direct_64_hex_setup_uv_checksum():
    workflow = _direct_workflow({"version": "0.13.10", "checksum": VALID_CHECKSUM_A})
    packages, actions = dependencies.check_workflow(workflow, ".github/workflows/ci.yml")
    assert ("PyPI", "uv", "0.13.10") in packages
    assert ("astral-sh/setup-uv", SETUP_UV_SHA) in actions


def test_check_workflow_rejects_planted_missing_or_invalid_setup_uv_checksum():
    # Planted missing-checksum negative control.
    with pytest.raises(SystemExit, match="checksum"):
        dependencies.check_workflow(
            _direct_workflow({"version": "0.13.10"}),
            ".github/workflows/ci.yml",
        )

    for bad_checksum in (
        "",
        None,
        12345,
        VALID_CHECKSUM_A[:-1],
        VALID_CHECKSUM_A + "0",
        VALID_CHECKSUM_A.upper(),
        "g" * 64,
        f" {VALID_CHECKSUM_A} ",
        "${{ env.UV_CHECKSUM }}",
    ):
        with pytest.raises(SystemExit, match="checksum"):
            dependencies.check_workflow(
                _direct_workflow({"version": "0.13.10", "checksum": bad_checksum}),
                ".github/workflows/ci.yml",
            )


def test_check_workflow_validates_matrix_include_checksums_and_rejects_omitted_row():
    good_rows = [
        {"os": "ubuntu-latest", "uv_checksum": VALID_CHECKSUM_A},
        {"os": "macos-latest", "uv_checksum": VALID_CHECKSUM_B},
    ]
    packages, actions = dependencies.check_workflow(
        _matrix_include_workflow(good_rows),
        ".github/workflows/platform-smoke.yml",
    )
    assert ("PyPI", "uv", "0.13.10") in packages
    assert ("astral-sh/setup-uv", SETUP_UV_SHA) in actions

    # Planted negative control: omit uv_checksum from one matrix row.
    omitted_rows = [
        {"os": "ubuntu-latest", "uv_checksum": VALID_CHECKSUM_A},
        {"os": "macos-latest"},
    ]
    with pytest.raises(SystemExit, match=r"matrix\.uv_checksum"):
        dependencies.check_workflow(
            _matrix_include_workflow(omitted_rows),
            ".github/workflows/platform-smoke.yml",
        )

    # Planted negative control: invalid checksum in one matrix row.
    for bad_value in ("", None, VALID_CHECKSUM_B.upper(), VALID_CHECKSUM_B[:-1]):
        bad_rows = [
            {"os": "ubuntu-latest", "uv_checksum": VALID_CHECKSUM_A},
            {"os": "macos-latest", "uv_checksum": bad_value},
        ]
        with pytest.raises(SystemExit, match=r"matrix\.uv_checksum"):
            dependencies.check_workflow(
                _matrix_include_workflow(bad_rows),
                ".github/workflows/platform-smoke.yml",
            )

    # Planted negative control: empty matrix.include.
    with pytest.raises(SystemExit, match="matrix"):
        dependencies.check_workflow(
            _matrix_include_workflow([]),
            ".github/workflows/platform-smoke.yml",
        )


def test_check_workflow_validates_axis_matrix_combinations_and_rejects_uncovered_or_dynamic():
    covered = {
        "jobs": {
            "smoke": {
                "strategy": {
                    "matrix": {
                        "os": ["ubuntu-latest", "macos-latest"],
                        "include": [
                            {"os": "ubuntu-latest", "uv_checksum": VALID_CHECKSUM_A},
                            {"os": "macos-latest", "uv_checksum": VALID_CHECKSUM_B},
                        ],
                    }
                },
                "steps": [
                    {
                        "uses": SETUP_UV_REF,
                        "with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"},
                    }
                ],
            }
        }
    }
    packages, _ = dependencies.check_workflow(covered, ".github/workflows/matrix.yml")
    assert ("PyPI", "uv", "0.13.10") in packages

    # Uncovered axis combination must fail.
    uncovered = {
        "jobs": {
            "smoke": {
                "strategy": {
                    "matrix": {
                        "os": ["ubuntu-latest", "macos-latest"],
                        "include": [
                            {"os": "ubuntu-latest", "uv_checksum": VALID_CHECKSUM_A},
                        ],
                    }
                },
                "steps": [
                    {
                        "uses": SETUP_UV_REF,
                        "with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"},
                    }
                ],
            }
        }
    }
    with pytest.raises(SystemExit, match=r"matrix\.uv_checksum"):
        dependencies.check_workflow(uncovered, ".github/workflows/matrix.yml")

    # Dynamic matrix expression cannot be statically verified and must fail.
    dynamic = {
        "jobs": {
            "smoke": {
                "strategy": {
                    "matrix": "${{ fromJSON(vars.MATRIX) }}",
                },
                "steps": [
                    {
                        "uses": SETUP_UV_REF,
                        "with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"},
                    }
                ],
            }
        }
    }
    with pytest.raises(SystemExit, match="matrix"):
        dependencies.check_workflow(dynamic, ".github/workflows/dynamic.yml")


def test_check_workflow_enforces_checksum_on_composite_actions():
    good_action = {
        "runs": {
            "using": "composite",
            "steps": [
                {
                    "uses": SETUP_UV_REF,
                    "with": {"version": "0.13.10", "checksum": VALID_CHECKSUM_A},
                }
            ],
        }
    }
    packages, _ = dependencies.check_workflow(good_action, ".github/actions/setup/action.yml")
    assert ("PyPI", "uv", "0.13.10") in packages

    missing_checksum_action = {
        "runs": {
            "using": "composite",
            "steps": [
                {
                    "uses": SETUP_UV_REF,
                    "with": {"version": "0.13.10"},
                }
            ],
        }
    }
    with pytest.raises(SystemExit, match="checksum"):
        dependencies.check_workflow(missing_checksum_action, ".github/actions/setup/action.yml")


def test_check_workflow_matches_setup_uv_case_insensitively():
    upper_ref = f"Astral-Sh/Setup-UV@{SETUP_UV_SHA}"
    good = {
        "jobs": {
            "build": {
                "runs-on": "ubuntu-24.04",
                "steps": [
                    {
                        "uses": upper_ref,
                        "with": {"version": "0.13.10", "checksum": VALID_CHECKSUM_A},
                    }
                ],
            }
        }
    }
    packages, actions = dependencies.check_workflow(good, ".github/workflows/ci.yml")
    assert ("PyPI", "uv", "0.13.10") in packages
    assert ("astral-sh/setup-uv", SETUP_UV_SHA) in actions

    # Planted uppercase action name negative control: missing checksum must fail.
    missing = {
        "jobs": {
            "build": {
                "runs-on": "ubuntu-24.04",
                "steps": [
                    {
                        "uses": upper_ref,
                        "with": {"version": "0.13.10"},
                    }
                ],
            }
        }
    }
    with pytest.raises(SystemExit, match="checksum"):
        dependencies.check_workflow(missing, ".github/workflows/ci.yml")


def test_check_workflow_rejects_top_level_checksum_matrix_with_uncovered_include():
    base_matrix = {
        "os": ["ubuntu-latest"],
        "uv_checksum": [VALID_CHECKSUM_A],
    }
    covered_include = {
        "jobs": {
            "smoke": {
                "strategy": {
                    "matrix": {
                        **base_matrix,
                        "include": [
                            {"os": "macos-latest", "uv_checksum": VALID_CHECKSUM_B},
                        ],
                    }
                },
                "steps": [
                    {
                        "uses": SETUP_UV_REF,
                        "with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"},
                    }
                ],
            }
        }
    }
    packages, _ = dependencies.check_workflow(covered_include, ".github/workflows/matrix.yml")
    assert ("PyPI", "uv", "0.13.10") in packages

    # Planted negative control: matrix defines uv_checksum at top level, while include adds
    # a new combination that omits uv_checksum.
    uncovered_include = {
        "jobs": {
            "smoke": {
                "strategy": {
                    "matrix": {
                        **base_matrix,
                        "include": [
                            {"os": "macos-latest"},
                        ],
                    }
                },
                "steps": [
                    {
                        "uses": SETUP_UV_REF,
                        "with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"},
                    }
                ],
            }
        }
    }
    with pytest.raises(SystemExit, match=r"matrix\.uv_checksum"):
        dependencies.check_workflow(uncovered_include, ".github/workflows/matrix.yml")


def test_check_workflow_rejects_top_level_checksum_matrix_include_override_with_non_hex():
    base_matrix = {
        "os": ["ubuntu-latest", "macos-latest"],
        "uv_checksum": [VALID_CHECKSUM_A],
    }

    def workflow_with_include(include_rows: list[dict[str, object]]) -> dict[str, object]:
        return {
            "jobs": {
                "smoke": {
                    "strategy": {
                        "matrix": {
                            **base_matrix,
                            "include": include_rows,
                        }
                    },
                    "steps": [
                        {
                            "uses": SETUP_UV_REF,
                            "with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"},
                        }
                    ],
                }
            }
        }

    # Positive control: valid hex include row alongside top-level uv_checksum axis passes.
    packages, _ = dependencies.check_workflow(
        workflow_with_include([{"os": "macos-latest", "uv_checksum": VALID_CHECKSUM_B}]),
        ".github/workflows/matrix.yml",
    )
    assert ("PyPI", "uv", "0.13.10") in packages

    # Planted negative control: when uv_checksum is a top-level axis, an include entry with a
    # differing uv_checksum does not match any base axis combination, so it adds a new row rather
    # than overriding the top-level axis row (caught by both the include-entry and resolved-row
    # checks).
    for bad_value in ("not-a-hex-checksum", "g" * 64, VALID_CHECKSUM_B.upper(), "", None, 123):
        with pytest.raises(SystemExit, match=r"matrix\.uv_checksum"):
            dependencies.check_workflow(
                workflow_with_include([{"os": "macos-latest", "uv_checksum": bad_value}]),
                ".github/workflows/matrix.yml",
            )

    # Planted negative control isolating the include-entry check: when only os is a top-level axis,
    # a later valid include entry overwrites the resolved row's uv_checksum, so only the raw
    # include-entry check catches the shadowed non-hex value.
    shadowed_override = {
        "jobs": {
            "smoke": {
                "strategy": {
                    "matrix": {
                        "os": ["ubuntu-latest", "macos-latest"],
                        "include": [
                            {"os": "ubuntu-latest", "uv_checksum": VALID_CHECKSUM_A},
                            {"os": "macos-latest", "uv_checksum": "not-a-hex-checksum"},
                            {"os": "macos-latest", "uv_checksum": VALID_CHECKSUM_B},
                        ],
                    }
                },
                "steps": [
                    {
                        "uses": SETUP_UV_REF,
                        "with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"},
                    }
                ],
            }
        }
    }
    with pytest.raises(SystemExit, match=r"matrix\.uv_checksum"):
        dependencies.check_workflow(shadowed_override, ".github/workflows/matrix.yml")


def test_check_workflow_normalizes_action_names_for_pin_alignment():
    sha_a = "3d3c42e5aac5ba805825da76410c181273ba90b1"
    sha_b = "0" * 40

    # Positive control: mixed-case references to the same action and SHA collapse to one lowercase entry.
    aligned = {
        "jobs": {
            "a": {"steps": [{"uses": f"actions/checkout@{sha_a}"}]},
            "b": {"steps": [{"uses": f"Actions/Checkout@{sha_a}"}]},
        }
    }
    _, actions = dependencies.check_workflow(aligned, ".github/workflows/ci.yml")
    assert actions == {("actions/checkout", sha_a)}

    # Mismatched-SHA normalization check: check_workflow() itself does not reject distinct SHAs,
    # but normalizing both mixed-case references to lowercase exposes the duplicate action key so
    # inventory()'s pin-alignment check rejects the mismatch.
    mismatched = {
        "jobs": {
            "a": {"steps": [{"uses": f"actions/checkout@{sha_a}"}]},
            "b": {"steps": [{"uses": f"Actions/Checkout@{sha_b}"}]},
        }
    }
    _, mismatch_actions = dependencies.check_workflow(mismatched, ".github/workflows/ci.yml")
    assert mismatch_actions == {("actions/checkout", sha_a), ("actions/checkout", sha_b)}
    assert len({repo for repo, _ in mismatch_actions}) == 1


def test_inventory_pin_alignment_defends_against_mixed_case_actions_independently(
    tmp_path, monkeypatch
):
    if importlib.util.find_spec("yaml") is None:
        monkeypatch.setitem(sys.modules, "yaml", types.SimpleNamespace(safe_load=json.loads))

    real_check_output = subprocess.check_output

    def fake_check_output(cmd, *args, **kwargs):
        if cmd == ["uv", "--version"]:
            return "uv 0.13.10\n"
        return real_check_output(cmd, *args, **kwargs)

    monkeypatch.setattr(dependencies.subprocess, "check_output", fake_check_output)

    repo = tmp_path / "repo"
    (repo / ".github" / "workflows").mkdir(parents=True)
    dependabot = {
        "version": 2,
        "updates": [
            {
                "package-ecosystem": "github-actions",
                "directory": "/",
                "schedule": {"interval": "weekly"},
                "cooldown": {"default-days": 14},
            }
        ],
    }
    (repo / ".github" / "dependabot.yml").write_text(json.dumps(dependabot), encoding="utf-8")
    (repo / ".github" / "workflows" / "ci.yml").write_text("{}", encoding="utf-8")
    (repo / ".github" / "workflows" / "other.yml").write_text("{}", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)

    sha_a = "3d3c42e5aac5ba805825da76410c181273ba90b1"
    sha_b = "0" * 40

    # Bypass check_workflow()'s own lowercasing so inventory()'s defensive .lower() is tested directly.
    def stub_check_workflow(other_action: tuple[str, str]):
        def _fake(_workflow, filename):
            if filename.endswith("ci.yml"):
                return {("PyPI", "uv", "0.13.10")}, {
                    ("astral-sh/setup-uv", SETUP_UV_SHA),
                    ("actions/checkout", sha_a),
                }
            return set(), {other_action}

        return _fake

    # Positive control: consistent lowercase action pin passes.
    monkeypatch.setattr(dependencies, "check_workflow", stub_check_workflow(("actions/checkout", sha_a)))
    _, actions = dependencies.inventory(repo)
    assert ("actions/checkout", sha_a) in actions

    # Negative controls: mixed-case action pins (different SHA or un-normalized casing) fail in inventory().
    for bad_other in (("Actions/Checkout", sha_b), ("Actions/Checkout", sha_a)):
        monkeypatch.setattr(dependencies, "check_workflow", stub_check_workflow(bad_other))
        with pytest.raises(SystemExit, match="Align action pins across workflows"):
            dependencies.inventory(repo)


def test_inventory_enforces_setup_uv_checksum_and_case_insensitive_pin_alignment(
    tmp_path, monkeypatch
):
    # JSON is valid YAML 1.2; provide a minimal yaml.safe_load fallback when PyYAML is
    # absent from the locked test environment (make check-deps runs with PyYAML).
    if importlib.util.find_spec("yaml") is None:
        monkeypatch.setitem(sys.modules, "yaml", types.SimpleNamespace(safe_load=json.loads))

    real_check_output = subprocess.check_output

    def fake_check_output(cmd, *args, **kwargs):
        if cmd == ["uv", "--version"]:
            return "uv 0.13.10\n"
        return real_check_output(cmd, *args, **kwargs)

    monkeypatch.setattr(dependencies.subprocess, "check_output", fake_check_output)

    checkout_sha_a = "3d3c42e5aac5ba805825da76410c181273ba90b1"
    checkout_sha_b = "0" * 40

    def build_repo(workflows: dict[str, dict[str, object]]) -> Path:
        repo = tmp_path / f"repo_{len(list(tmp_path.iterdir()))}"
        (repo / ".github" / "workflows").mkdir(parents=True)
        dependabot = {
            "version": 2,
            "updates": [
                {
                    "package-ecosystem": "github-actions",
                    "directory": "/",
                    "schedule": {"interval": "weekly"},
                    "cooldown": {"default-days": 14},
                }
            ],
        }
        (repo / ".github" / "dependabot.yml").write_text(json.dumps(dependabot), encoding="utf-8")
        for name, data in workflows.items():
            (repo / ".github" / "workflows" / name).write_text(json.dumps(data), encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        return repo

    def ci_workflow(setup_uv_ref: str, with_inputs: dict[str, object], checkout_ref: str) -> dict[str, object]:
        return {
            "jobs": {
                "ci": {
                    "runs-on": "ubuntu-24.04",
                    "steps": [
                        {"uses": checkout_ref},
                        {"uses": setup_uv_ref, "with": with_inputs},
                    ],
                }
            }
        }

    # Positive control through top-level inventory().
    good_repo = build_repo(
        {
            "ci.yml": ci_workflow(
                SETUP_UV_REF,
                {"version": "0.13.10", "checksum": VALID_CHECKSUM_A},
                f"actions/checkout@{checkout_sha_a}",
            ),
            "other.yml": {
                "jobs": {
                    "lint": {
                        "runs-on": "ubuntu-24.04",
                        "steps": [{"uses": f"Actions/Checkout@{checkout_sha_a}"}],
                    }
                }
            },
        }
    )
    packages, actions = dependencies.inventory(good_repo)
    assert ("PyPI", "uv", "0.13.10") in packages
    assert ("astral-sh/setup-uv", SETUP_UV_SHA) in actions
    assert ("actions/checkout", checkout_sha_a) in actions

    # Planted negative control: workflow with no setup-uv checksum fails through inventory().
    missing_checksum_repo = build_repo(
        {
            "ci.yml": ci_workflow(
                SETUP_UV_REF,
                {"version": "0.13.10"},
                f"actions/checkout@{checkout_sha_a}",
            )
        }
    )
    with pytest.raises(SystemExit, match="checksum"):
        dependencies.inventory(missing_checksum_repo)

    for version in ({}, {"version": 0.13}):
        repo = build_repo(
            {
                "ci.yml": ci_workflow(
                    SETUP_UV_REF,
                    {"checksum": VALID_CHECKSUM_A, **version},
                    f"actions/checkout@{checkout_sha_a}",
                )
            }
        )
        with pytest.raises(SystemExit, match="Missing setup-uv version"):
            dependencies.inventory(repo)

    # Planted uppercase action name controls through inventory().
    upper_good_repo = build_repo(
        {
            "ci.yml": ci_workflow(
                f"Astral-Sh/Setup-UV@{SETUP_UV_SHA}",
                {"version": "0.13.10", "checksum": VALID_CHECKSUM_A},
                f"actions/checkout@{checkout_sha_a}",
            )
        }
    )
    _, upper_actions = dependencies.inventory(upper_good_repo)
    assert ("astral-sh/setup-uv", SETUP_UV_SHA) in upper_actions

    upper_missing_repo = build_repo(
        {
            "ci.yml": ci_workflow(
                f"Astral-Sh/Setup-UV@{SETUP_UV_SHA}",
                {"version": "0.13.10"},
                f"actions/checkout@{checkout_sha_a}",
            )
        }
    )
    with pytest.raises(SystemExit, match="checksum"):
        dependencies.inventory(upper_missing_repo)

    # Planted mixed-case pin mismatch negative control through inventory().
    misaligned_repo = build_repo(
        {
            "ci.yml": ci_workflow(
                SETUP_UV_REF,
                {"version": "0.13.10", "checksum": VALID_CHECKSUM_A},
                f"actions/checkout@{checkout_sha_a}",
            ),
            "other.yml": {
                "jobs": {
                    "lint": {
                        "runs-on": "ubuntu-24.04",
                        "steps": [{"uses": f"Actions/Checkout@{checkout_sha_b}"}],
                    }
                }
            },
        }
    )
    with pytest.raises(SystemExit, match="Align action pins across workflows"):
        dependencies.inventory(misaligned_repo)


def test_link_checker_uses_the_exact_commit_in_osv():
    repo, sha = "turian/verify2fmodel", "ab" * 20
    rows, queries = dependencies.audit_queries(set(), {(repo, sha)})
    assert rows == [("Git commit", repo, sha)]
    assert queries == [{"commit": sha}]


def test_repo_workflows_declare_setup_uv_checksums():
    workflow_dir = REPO_ROOT / ".github" / "workflows"
    workflow_files = sorted(
        path for path in workflow_dir.iterdir() if path.suffix in (".yaml", ".yml")
    )
    assert workflow_files, "expected GitHub Actions workflow files"
    has_yaml = importlib.util.find_spec("yaml") is not None
    setup_uv_steps = 0
    for path in workflow_files:
        text = path.read_text()
        if has_yaml:
            import yaml

            dependencies.check_workflow(yaml.safe_load(text), path.relative_to(REPO_ROOT).as_posix())
        lines = text.splitlines()
        for idx, line in enumerate(lines):
            if "astral-sh/setup-uv@" not in line.lower():
                continue
            setup_uv_steps += 1
            indent = len(line) - len(line.lstrip(" "))
            block = []
            for follow in lines[idx + 1 :]:
                stripped = follow.lstrip(" ")
                if not stripped or stripped.startswith("#"):
                    continue
                if len(follow) - len(stripped) <= indent:
                    break
                block.append(stripped)
            assert any(
                re.fullmatch(
                    r"checksum:\s*(?:['\"]?[0-9a-f]{64}['\"]?|\$\{\{\s*matrix\.[A-Za-z_][A-Za-z0-9_-]*\s*\}\})",
                    entry,
                )
                for entry in block
            ), f"missing or invalid setup-uv checksum in {path.name}: {block}"
    assert setup_uv_steps >= 5, f"expected at least 5 setup-uv steps across workflows, found {setup_uv_steps}"


def test_extract_script_packages_audits_all_repo_remote_launchers():
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO_ROOT).decode().split("\0")
    found = set()
    for rel in filter(None, tracked):
        if rel.endswith(".py") and not rel.startswith("tests/"):
            found.update(
                dependencies.extract_script_packages(
                    (REPO_ROOT / rel).read_text(encoding="utf-8"),
                    rel,
                    check_inline_pip=rel.startswith(("scripts/", "tools/")),
                )
            )

    # Every explicit package installed by GPU and fuzzing launchers must appear in the inventory.
    expected_launcher_packages = {
        ("PyPI", "modal", "1.7.0"),
        ("PyPI", "hypothesis", "6.170.27"),
        ("PyPI", "cuda-bindings", "13.3.1"),
        ("PyPI", "setuptools", "84.2.1"),
        ("PyPI", "torch", "2.14.1"),
        ("PyPI", "torchmetrics", "1.9.0"),
        ("PyPI", "pytest", "9.2.0"),
        ("PyPI", "packaging", "26.4"),
        ("PyPI", "numpy", "2.5.5"),
        ("PyPI", "scipy", "1.18.1"),
        ("PyPI", "uv-build", "0.13.15"),
        ("PyPI", "pyyaml", "6.0.4"),
        ("PyPI", "uv", "0.13.10"),
    }
    assert expected_launcher_packages.issubset(found)


def test_extract_script_packages_planted_negative_controls():
    valid_launcher = (
        "# /// script\n"
        '# requires-python = ">=3.11"\n'
        '# dependencies = ["modal==1.7.0"]\n'
        "# ///\n"
        'PACKAGES = ("hypothesis==6.170.27", "torch==2.14.1+cu130", "PyYAML==6.0.4")\n'
        "def run():\n"
        "    import modal\n"
        "    img = modal.Image.debian_slim().pip_install(*PACKAGES)\n"
        '    cmd = "python -m pip install -q --no-deps --no-build-isolation --no-index -e ."\n'
        "    return img, cmd\n"
    )
    assert dependencies.extract_script_packages(
        valid_launcher, "tools/launcher.py", check_inline_pip=True
    ) == {
        ("PyPI", "modal", "1.7.0"),
        ("PyPI", "hypothesis", "6.170.27"),
        ("PyPI", "torch", "2.14.1"),
        ("PyPI", "pyyaml", "6.0.4"),
    }

    for command in (
        """cmd = f"pip install {' '.join(PACKAGES)}; echo {state}" """,
        'cmd = f"pip3 install --extra-index-url {shlex.quote(url)} {shlex.join(PACKAGES)}"',
    ):
        assert dependencies.extract_script_packages(
            valid_launcher + command, "tools/launcher.py"
        ) == dependencies.extract_script_packages(valid_launcher, "tools/launcher.py")

    planted_cases = [
        (
            "inline pip3",
            valid_launcher + 'cmd = "python -m pip3 install extra==1"',
            "Un-audited inline pip-install package",
        ),
        (
            "argv list",
            valid_launcher + 'cmd = [sys.executable, "-m", "pip", "install", "extra==1"]',
            "Un-audited pip-install argv",
        ),
        (
            "argv tuple",
            valid_launcher + 'cmd = ("/bin/pip3", "--isolated", "install", extra)',
            "Un-audited pip-install argv",
        ),
        (
            "requirements file",
            valid_launcher + 'img.pip_install_from_requirements("requirements.txt")',
            "Un-audited pip_install_from_requirements",
        ),
        (
            "shadowed package definition",
            valid_launcher + 'def worker():\n    PACKAGES = ("extra==1",)\n',
            "Rebound PACKAGES",
        ),
        (
            "local package definition without global",
            'def worker():\n    PIP_PACKAGES = ("extra==1",)\n',
            "Rebound PIP_PACKAGES",
        ),
        (
            "formatted untracked package",
            valid_launcher + 'cmd = f"pip install {extra}"',
            "Un-audited inline pip-install package",
        ),
        (
            "formatted package after index",
            valid_launcher + 'cmd = f"pip3 install -i {url} {extra}"',
            "Un-audited inline pip-install package",
        ),
        (
            "concatenated untracked package",
            valid_launcher + 'cmd = "pip install " + extra',
            "Un-audited pip-install expression",
        ),
        (
            "direct pip_install literal",
            valid_launcher.replace(".pip_install(*PACKAGES)", '.pip_install("sneaky==1.0")'),
            r"Un-audited pip_install",
        ),
        (
            "extra package in pip_install",
            valid_launcher.replace(".pip_install(*PACKAGES)", '.pip_install(*PACKAGES, "sneaky==1.0")'),
            r"Un-audited pip_install",
        ),
        (
            "uv_pip_install literal",
            valid_launcher.replace(".pip_install(*PACKAGES)", '.uv_pip_install("sneaky==1.0")'),
            r"Un-audited uv_pip_install",
        ),
        (
            "un-audited alternate *_PACKAGES constant",
            valid_launcher + 'EXTRA_PACKAGES = ("sneaky==1.0",)\n',
            r"Un-audited launcher package list EXTRA_PACKAGES",
        ),
        (
            "un-audited inline shell pip install package",
            valid_launcher.replace(
                'cmd = "python -m pip install -q --no-deps --no-build-isolation --no-index -e ."',
                'cmd = "python -m pip install -q sneaky==1.0"',
            ),
            r"Un-audited inline pip-install package 'sneaky==1.0'",
        ),
        (
            "un-audited editable remote pip install",
            valid_launcher.replace("-e .", "-e git+https://example.invalid/repo.git"),
            r"Un-audited editable pip-install",
        ),
        (
            "unpinned package in PACKAGES",
            valid_launcher.replace('"hypothesis==6.170.27"', '"hypothesis>=6.0"'),
            r"exact pinned package",
        ),
        (
            "bare unpinned package in PACKAGES",
            valid_launcher.replace('"hypothesis==6.170.27"', '"hypothesis"'),
            r"exact pinned package",
        ),
        (
            "dynamic PACKAGES expression",
            valid_launcher.replace(
                'PACKAGES = ("hypothesis==6.170.27", "torch==2.14.1+cu130", "PyYAML==6.0.4")',
                "PACKAGES = tuple(get_packages())",
            ),
            r"static tuple or list literal",
        ),
        (
            "empty PACKAGES literal",
            valid_launcher.replace(
                'PACKAGES = ("hypothesis==6.170.27", "torch==2.14.1+cu130", "PyYAML==6.0.4")',
                "PACKAGES = ()",
            ),
            r"non-empty static tuple or list literal",
        ),
        (
            "modal launcher without PACKAGES or PIP_PACKAGES",
            "# /// script\n# dependencies = [\"modal==1.7.0\"]\n# ///\nimport modal\n",
            r"must declare a static PACKAGES or PIP_PACKAGES list",
        ),
        (
            "modal launcher without PEP 723 modal pin",
            'PACKAGES = ("hypothesis==6.170.27",)\nimport modal\n',
            r"must pin modal in its PEP 723 script header",
        ),
    ]
    for label, source, pattern in planted_cases:
        with pytest.raises(SystemExit, match=pattern):
            dependencies.extract_script_packages(source, f"tools/{label}.py", check_inline_pip=True)


def test_inventory_audits_remote_launcher_packages_and_rejects_unaudited_or_drifted_uv(
    tmp_path, monkeypatch
):
    if importlib.util.find_spec("yaml") is None:
        monkeypatch.setitem(sys.modules, "yaml", types.SimpleNamespace(safe_load=json.loads))

    real_check_output = subprocess.check_output

    def fake_check_output(cmd, *args, **kwargs):
        if cmd == ["uv", "--version"]:
            return "uv 0.13.10\n"
        return real_check_output(cmd, *args, **kwargs)

    monkeypatch.setattr(dependencies.subprocess, "check_output", fake_check_output)

    def make_repo(launcher_source: str) -> Path:
        repo = tmp_path / f"launcher_repo_{len(list(tmp_path.iterdir()))}"
        (repo / ".github" / "workflows").mkdir(parents=True)
        (repo / "tools").mkdir(parents=True)
        dependabot = {
            "version": 2,
            "updates": [
                {
                    "package-ecosystem": "github-actions",
                    "directory": "/",
                    "schedule": {"interval": "weekly"},
                    "cooldown": {"default-days": 14},
                }
            ],
        }
        (repo / ".github" / "dependabot.yml").write_text(json.dumps(dependabot), encoding="utf-8")
        ci = {
            "jobs": {
                "ci": {
                    "runs-on": "ubuntu-24.04",
                    "steps": [
                        {
                            "uses": SETUP_UV_REF,
                            "with": {"version": "0.13.10", "checksum": VALID_CHECKSUM_A},
                        }
                    ],
                }
            }
        }
        (repo / ".github" / "workflows" / "ci.yml").write_text(json.dumps(ci), encoding="utf-8")
        (repo / "tools" / "remote_launcher.py").write_text(launcher_source, encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        return repo

    good_launcher = (
        "# /// script\n"
        '# dependencies = ["modal==1.7.0"]\n'
        "# ///\n"
        'PIP_PACKAGES = ("hypothesis==6.170.27", "cuda-bindings==13.3.1", "setuptools==84.2.1", "uv==0.13.10")\n'
        "def launch():\n"
        "    import modal\n"
        "    return modal.Image.debian_slim().pip_install(*PIP_PACKAGES)\n"
    )
    packages, _ = dependencies.inventory(make_repo(good_launcher))
    assert {
        ("PyPI", "modal", "1.7.0"),
        ("PyPI", "hypothesis", "6.170.27"),
        ("PyPI", "cuda-bindings", "13.3.1"),
        ("PyPI", "setuptools", "84.2.1"),
        ("PyPI", "uv", "0.13.10"),
    }.issubset(packages)

    # Planted negative control: un-audited package installed directly via pip_install.
    unaudited_launcher = good_launcher.replace(
        ".pip_install(*PIP_PACKAGES)", '.pip_install(*PIP_PACKAGES, "sneaky==1.0")'
    )
    with pytest.raises(SystemExit, match="Un-audited pip_install"):
        dependencies.inventory(make_repo(unaudited_launcher))

    # Planted negative control: drifted uv pin in a remote launcher fails version alignment.
    drifted_uv_launcher = good_launcher.replace('"uv==0.13.10"', '"uv==0.13.9"')
    with pytest.raises(SystemExit, match="Align the installed uv and setup-uv versions"):
        dependencies.inventory(make_repo(drifted_uv_launcher))


def test_missing_loose_or_duplicated_build_backend_pin_fails(tmp_path):
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO_ROOT).decode().split("\0")
    files = [name for name in tracked
             if name.startswith((".github/", "tools/")) or name in ("pyproject.toml", "uv.lock")]
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes((REPO_ROOT / name).read_bytes())
    pin, project, lock = '"uv-build==0.13.15"', "pyproject.toml", "uv.lock"
    package, launcher = dependencies.PACKAGE_BUILD, "tools/cuda_audit.py"
    locked = 'name = "uv-build"\nversion = "0.13.15"'
    entry = (REPO_ROOT / lock).read_text().split(locked)[1].split("[[package]]")[0]
    digests = re.findall(r'hash = "(sha256:[0-9a-f]{64})"', entry)
    assert len(digests) > 1  # The source archive and the wheels.
    cases = [
        (project, '"uv_build==0.13.15"', "", "exactly one uv_build pin"),
        (project, '"uv_build==0.13.15"', '"uv_build"', "exact pinned package"),
        (project, '"uv_build==0.13.15"', '"uv_build == 0.13.15"', "exact pinned package"),
        (project, '"uv_build==0.13.15"', '"uv_build>=0.13.15"', "exact pinned package"),
        (project, '"uv_build==0.13.15"', f'"uv_build==0.13.15", {pin}', "exactly one uv_build pin"),
        (project, '"uv_build==0.13.15"', '"uv_build==0.13.12"', "build group"),
        (project, 'build-backend = "uv_build"', 'build-backend = "uv_build"\nbackend-path = ["."]', "build-system"),
        (project, 'requires = ["uv_build==0.13.15"]\n', "", "build-system"),
        (project, f"build = [{pin}]", "build = []", "build group"),
        (project, f"build = [{pin}]", f"build = [{pin}, {pin}]", "build group"),
        (lock, locked, locked.replace("0.13.15", "0.13.12"), "in uv.lock"),
        (lock, locked, locked.replace("uv-build", "other"), "in uv.lock"),
        (lock, locked, f"{locked}\n\n[[package]]\n{locked}", "in uv.lock"),
        (lock, f'{locked}\nsource = {{ registry = "https://pypi.org/simple" }}',
         f'{locked}\nsource = {{ registry = "https://example.invalid/simple" }}', "from PyPI"),
        *((lock, digest, digest.replace("sha256", "md5"), "Expected SHA-256 hashes") for digest in digests),
        *((name, pin, new, message)
          for name in (launcher, "tools/modal_cuda.py", "tools/multigpu_audit.py",
                       "tools/pyohrli_fuzz/modal_fuzz.py")
          for new, message in (('"uv-build"', "exact pinned package"),
                               ('"uv-build==0.13.12"', f"in {name}"), (f"{pin}, {pin}", f"in {name}"))),
        *((name, pin + end, new, f"in {name}")
          for name, end in ((launcher, ","), ("tools/modal_cuda.py", ")"),
                            ("tools/multigpu_audit.py", ","), ("tools/pyohrli_fuzz/modal_fuzz.py", ","))
          for new in (end.strip(","), f"# {pin}\n{end.strip(',')}")),
        (package, "test -z", "uv run --with uv_build==0.13.12 test -z", "Align uv-build"),
        (package, "test -z", "uv run --with uv-build test -z", "exact pinned package"),
    ]
    dependencies.check_build_backend(tmp_path, files)
    for name, old, new, message in cases:
        original = (tmp_path / name).read_text()
        assert old in original, (name, old)
        (tmp_path / name).write_text(original.replace(old, new))
        with pytest.raises(SystemExit, match=message):
            dependencies.check_build_backend(tmp_path, files)
        (tmp_path / name).write_text(original)
    dependencies.check_build_backend(tmp_path, files)


def test_package_build_without_the_locked_backend_fails():
    setup = "astral-sh/setup-uv@" + "a" * 40
    off = {"uses": setup, "with": {"enable-cache": False}}

    def workflow(run, extra=None, before=(off,), **conditions):
        jobs = {dependencies.PACKAGE_JOB: {**conditions, "steps": [*before, {"run": run}]}}
        return {"jobs": jobs | (extra or {})}

    sync, sdist, wheel = dependencies.PACKAGE_COMMANDS
    good = f"test -z ''  # comment\n{sync}\n{sdist}\n{wheel}"
    install = 'uv pip install --python "$build_env/bin/python" uv-build==0.13.15'
    plain = good.replace(" --no-build-isolation", "")
    dependencies.check_package_build(workflow(good))
    dependencies.check_package_build(workflow(good.replace(" --wheel", " \\\n  --wheel")))
    dependencies.check_package_build(workflow(good, before=[{"uses": setup, "with": {"enable-cache": "false"}}]))
    for case, bad in {
        "option removed": workflow(plain),
        "option in a comment": workflow(plain.replace(" --sdist", " --sdist  # --no-build-isolation")),
        "sync only in a comment": workflow(good.replace(sync, f"# {sync}\n{install}")),
        "backend replaced after the sync": workflow(good.replace(sync, f"{sync}\n{install}")),
        "sync without the lock": workflow(good.replace(" --locked", "")),
        "another build with a global option": workflow(good + "\nuv --no-config build"),
        "build with a separate option value": workflow(good + "\nuv --directory . build"),
        "build with a quoted option value": workflow(good + '\nuv --quiet --project "$PWD/a b" build'),
        "right commands only in an unused job": workflow(
            "python -m build", {"unused": {"if": False, "steps": [{"run": good}]}}),
        "skipped job": workflow(good, **{"if": False}),
        "skipped step": {"jobs": {dependencies.PACKAGE_JOB: {"steps": [{"if": False, "run": good}]}}},
        "unhashed build in another job": workflow(good, {"other": {"steps": [{"run": plain}]}}),
    }.items():
        with pytest.raises(SystemExit, match="hash-checked"):
            dependencies.check_package_build(bad)
            pytest.fail(case)
    for case, before in {
        "cache on": [{"uses": setup, "with": {"enable-cache": True}}],
        "setting removed": [{"uses": setup, "with": {"version": "0.13.10"}}],
        "no inputs": [{"uses": setup}],
        "no setup step": [],
        "second setup with its default cache": [off, {"uses": setup}],
    }.items():
        with pytest.raises(SystemExit, match="enable-cache: false"):
            dependencies.check_package_build(workflow(good, before=before))
            pytest.fail(case)
    for extra, before in (({"source": {"steps": [{"uses": setup}]}}, (off,)), ({"source": {"steps": [off]}}, ())):
        with pytest.raises(SystemExit, match="enable-cache: false"):
            dependencies.check_package_build(workflow(good, extra, before=before))


def _fake_github(monkeypatch, pages):
    """Serve canned responses through urllib's real opener and record the headers sent to each URL."""
    sent = []

    class Canned(HTTPSHandler):
        def https_open(self, request):
            status, headers, body = pages[request.full_url]
            sent.append((request.full_url, dict(request.header_items())))
            message = Message()
            for name, value in headers:
                message[name] = value
            response = addinfourl(io.BytesIO(body), message, request.full_url, status)
            response.msg = "canned"
            return response

    monkeypatch.setattr(dependencies, "urlopen", build_opener(Canned).open)
    return sent


FIRST_TAGS = "https://api.github.com/repos/org/action/tags?per_page=100"


@pytest.mark.parametrize("target", ["https://api.github.com/repositories/1/tags", "https://elsewhere.invalid/tags"])
def test_redirected_requests_do_not_carry_the_token(monkeypatch, target):
    monkeypatch.setenv("GH_TOKEN", "placeholder")
    sent = _fake_github(monkeypatch, {
        FIRST_TAGS: (302, [("Location", target)], b""),
        target: (200, [], b"[]"),
    })
    assert dependencies.github_tags("org/action") == []
    assert [url for url, _ in sent] == [FIRST_TAGS, target]
    assert sent[0][1]["Authorization"] == "Bearer placeholder"
    assert "Authorization" not in sent[1][1]


def _tags_page(name, link=None):
    links = [("Link", f'<{link}>; rel="next"')] if link else []
    return 200, links, json.dumps([{"name": name}]).encode()


def test_tag_pages_are_followed_with_the_token(monkeypatch):
    second = "https://api.github.com/repositories/1/tags?per_page=100&page=2"
    monkeypatch.setenv("GH_TOKEN", "placeholder")
    sent = _fake_github(monkeypatch, {FIRST_TAGS: _tags_page("v2", second), second: _tags_page("v1")})
    assert dependencies.github_tags("org/action") == [{"name": "v2"}, {"name": "v1"}]
    assert [(url, headers["Authorization"]) for url, headers in sent] == [
        (FIRST_TAGS, "Bearer placeholder"), (second, "Bearer placeholder")]


@pytest.mark.parametrize("link,message", [
    ("https://elsewhere.invalid/tags", "Unexpected pagination URL"),
    (FIRST_TAGS, "Pagination loop"),
])
def test_tag_pagination_rejects_other_hosts_and_loops(monkeypatch, link, message):
    sent = _fake_github(monkeypatch, {FIRST_TAGS: _tags_page("v2", link)})
    with pytest.raises(SystemExit, match=message):
        dependencies.github_tags("org/action")
    assert [url for url, _ in sent] == [FIRST_TAGS]


_LAUNCHER = '# /// script\n# dependencies = ["modal==1.7.0"]\n# ///\nimport modal\nPACKAGES = ("tool==1",)\n'


@pytest.mark.parametrize("command", [
    """cmd = "pip3.12 --version; " + "pip-3.12 install " + " ".join(PACKAGES) + "; echo " + state""",
    """cmd = ["/usr/bin/pip3.12"] + ["--version"]""",
    'cmd = "pip " + verb + "; echo install " + extra',
    'import shlex\ncmd = "pip install " + shlex.join(PACKAGES)',
    'cmd = "pip install --require-hashes -r /tmp/pyohrli/requirements.lock"',
    'cmd = "pip install --no-deps /tmp/wheel/torchzimtohrli-*.whl"',
])
def test_declared_versioned_and_concatenated_pip_commands_pass(command):
    dependencies.extract_script_packages(_LAUNCHER + command, "launcher.py")


@pytest.mark.parametrize("command,message", [
    ('cmd = "pip3.12 install extra==2"', "inline pip-install package"),
    ('cmd = "/usr/bin/pip-3.12 install extra==2"', "inline pip-install package"),
    ('cmd = ["/usr/bin/pip3.12", "install", extra]', "pip-install argv"),
    ('cmd = ["python", "-m", "pip"] + ["install", extra]', "pip-install argv"),
    ('cmd = [sys.executable, "-m", "pip"] + verb + ["install", extra]', "pip-install argv"),
    ('cmd = "pip install -r /tmp/other.txt"', "Un-audited requirements file"),
    ('cmd = "pip install --requirement requirements.lock"', "Un-audited requirements file"),
    ('cmd = "pip install --requirement=/tmp/other.txt"', "Attached or abbreviated"),
    ('cmd = "pip install -r/tmp/other.txt"', "Attached or abbreviated"),
    ('cmd = "pip install /tmp/wheel/other-*.whl"', "inline pip-install package"),
    ('cmd = "pip " + "install extra==2"', "inline pip-install package"),
    ('cmd = "set -e; " + "pip install " + extra', "inline pip-install package"),
    ('cmd = f"pip install " + extra', "inline pip-install package"),
    ('cmd = "pip install " + " ".join(PACKAGES) + " extra"', "inline pip-install package"),
    ('cmd = "pip install " + " ".join(PACKAGES) + extra', "inline pip-install package"),
    ('cmd = "pip " + verb + " install " + extra', "inline pip-install package"),
    ('cmd = f"pip {options} install {extra}"', "inline pip-install package"),
    ('cmd = "pip --quiet install extra==2"', "inline pip-install package"),
    ('cmd = "pip3.13t install extra==2"', "inline pip-install package"),
    ('cmd = "pip.exe install extra==2"', "inline pip-install package"),
    ('cmd = f"pip{version} install extra"', "inline pip-install package"),
    ('cmd = f"pip3.{minor} install extra"', "inline pip-install package"),
    ('cmd = "pip$V install extra"', "inline pip-install package"),
    ('cmd = "pip $FLAGS install extra"', "inline pip-install package"),
    *((f'{rebound}\ncmd = "pip install " + shlex.join(PACKAGES)', "Rebound shlex") for rebound in (
        "shlex = other", "import other as shlex", "from other import shlex", "shlex.join = other",
        "def shlex(): pass", "def f(shlex): pass", "try: pass\nexcept OSError as shlex: pass",
    )),
    ('cmd = f"pip install{flag} {package}  # install"', "inline pip-install package"),
    ('cmd = "pip install " + other.join(PACKAGES)', "pip-install expression"),
    ('cmd = ["pip3.13t", "install", extra]', "pip-install argv"),
    (r'cmd = ["C:\\Python\\Scripts\\pip.exe", "install", extra]', "pip-install argv"),
])
def test_versioned_and_concatenated_pip_commands_fail(command, message):
    with pytest.raises(SystemExit, match=message):
        dependencies.extract_script_packages(_LAUNCHER + command, "launcher.py")
