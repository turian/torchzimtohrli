"""Unit tests and planted negative controls for scripts/dependencies.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re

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
            if "astral-sh/setup-uv@" not in line:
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
