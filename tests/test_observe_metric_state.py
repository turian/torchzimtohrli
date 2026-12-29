"""Fast CLI and JSON schema checks for the unpackaged metric-state observer."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import threading
import time

import pytest

OBSERVER_PATH = Path(__file__).resolve().parents[1] / "tools" / "observe_metric_state.py"


def _load_observer():
    spec = importlib.util.spec_from_file_location("observe_metric_state", OBSERVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sample_recipe() -> dict:
    return {
        "schema": "metric-state-recipe-v1",
        "cases": [
            {
                "name": "witness_a_narrow_high_sum",
                "initial_state": None,
                "checkpoint": {
                    "sum_distance": {"dtype": "float16", "value": 65500.0},
                    "total": {"dtype": "int32", "value": 65500},
                },
                "update": None,
                "merge_into_fresh": True,
            },
            {
                "name": "witness_b_narrow_update_and_merge",
                "initial_state": None,
                "checkpoint": {
                    "sum_distance": {"dtype": "float16", "value": 2048.0},
                    "total": {"dtype": "int32", "value": 2048},
                },
                "update": {
                    "sample_rate": 48000,
                    "reference": [0.25, 0.5, 0.25, -0.25, -0.5, -0.25, 0.125, -0.125],
                    "estimate": [0.25, 0.375, 0.125, -0.125, -0.375, -0.25, 0.0, -0.125],
                },
                "merge_into_fresh": True,
            },
            {
                "name": "witness_c_nan_and_negative_float_total",
                "initial_state": {
                    "sum_distance": {"dtype": "float64", "value": 0.5},
                    "total": {"dtype": "int64", "value": 1},
                },
                "checkpoint": {
                    "sum_distance": {"dtype": "float16", "value": "nan"},
                    "total": {"dtype": "float32", "value": -1.5},
                },
                "update": None,
                "merge_into_fresh": True,
            },
        ],
    }


def test_observer_rejects_duplicate_json_keys():
    observer = _load_observer()
    raw = b'{"schema": "metric-state-recipe-v1", "schema": "metric-state-recipe-v1", "cases": []}'
    with pytest.raises(ValueError, match="duplicate JSON key"):
        observer.observe_recipe_bytes(raw)


def test_observer_cli_emits_schema_and_respects_optional_torchmetrics(tmp_path, capsys):
    observer = _load_observer()
    recipe_bytes = json.dumps(_sample_recipe(), separators=(",", ":")).encode("utf-8")
    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_bytes(recipe_bytes)

    if importlib.util.find_spec("torchmetrics") is None:
        with pytest.raises(ModuleNotFoundError, match=r"torchzimtohrli\[metrics\]") as exc_info:
            observer.main(["--recipe", str(recipe_path)])
        assert exc_info.value.name == "torchmetrics"
        pytest.skip("requires torchzimtohrli[metrics]")

    exit_code = observer.main(["--recipe", str(recipe_path)])
    assert exit_code == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    observed = json.loads(captured.out)

    assert observed["schema"] == "metric-state-observation-v1"
    assert observed["recipe_sha256"] == hashlib.sha256(recipe_bytes).hexdigest()
    assert len(observed["metric_module_sha256"]) == 64
    assert observed["torchzimtohrli_version"]
    assert observed["torch_version"]
    assert observed["torchmetrics_version"]
    assert observed["python_version"]

    cases = observed["cases"]
    assert [case["name"] for case in cases] == [
        "witness_a_narrow_high_sum",
        "witness_b_narrow_update_and_merge",
        "witness_c_nan_and_negative_float_total",
    ]
    for case in cases:
        assert set(case.keys()) == {
            "name",
            "before_load",
            "load",
            "after_load",
            "update",
            "merge_state",
        }
        assert set(case["after_load"].keys()) == {"metric_dtype", "sum_distance", "total"}
        assert set(case["after_load"]["sum_distance"].keys()) == {
            "dtype",
            "shape",
            "is_integer",
            "is_finite",
            "value",
            "decimal",
            "hex",
            "f64_bits_hex",
        }
        assert set(case["merge_state"].keys()) == {
            "executed",
            "succeeded",
            "error_type",
            "error_message",
            "receiver",
        }

    assert cases[0]["update"] is None
    assert cases[1]["update"] is not None
    assert set(cases[1]["update"].keys()) == {
        "executed",
        "rejected",
        "error_type",
        "error_message",
        "sample_rate",
        "reference_sha256",
        "estimate_sha256",
        "after_update",
        "delta_sum_distance",
        "delta_total",
    }
    assert cases[2]["update"] is None


@pytest.mark.parametrize("raw,match", [
    (b'{"schema": "metric-state-recipe-v1", "cases": [], "x": NaN}', "bare NaN"),
    (b'{"schema": "metric-state-recipe-v1", "cases": [{"name": "a", "asign": true}]}', "unknown case keys"),
])
def test_observer_rejects_loose_recipes(raw, match):
    if "unknown" in match:
        pytest.importorskip("torchmetrics")
    with pytest.raises(ValueError, match=match):
        _load_observer().observe_recipe_bytes(raw)


def test_observer_names_itself():
    pytest.importorskip("torchmetrics")
    recipe = json.dumps(_sample_recipe()).encode("utf-8")
    observed = _load_observer().observe_recipe_bytes(recipe)
    assert observed["observer_sha256"] == hashlib.sha256(OBSERVER_PATH.read_bytes()).hexdigest()


def test_a_failed_run_leaves_no_old_output(tmp_path, monkeypatch):
    recipe, output = tmp_path / "recipe.json", tmp_path / "observation.json"
    for error in (FileNotFoundError, ValueError):  # A missing recipe, then an invalid one.
        output.write_text("old")
        with pytest.raises(error):
            _load_observer().main(["--recipe", str(recipe), "--output", str(output)])
        assert output.read_text() == ""
        recipe.write_text("{}")
    with pytest.raises(SystemExit):
        _load_observer().main(["--recipe", str(recipe), "--output", str(recipe)])
    assert recipe.read_text() == "{}"
    # Standard input is closed, the name is too long, or we may not read the folder. Root may read it.
    monkeypatch.setattr("sys.stdin", None)
    folder = tmp_path / "folder"
    folder.mkdir(mode=0)
    for name in ("-", "x" * 300, str(folder / "recipe.json")):
        output.write_text("old")
        with pytest.raises((OSError, AttributeError)):
            _load_observer().main(["--recipe", name, "--output", str(output)])
        assert output.read_text() == "", name
    folder.chmod(0o700)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_the_output_may_be_a_named_pipe(tmp_path, monkeypatch):
    observer, recipe, pipe, seen = _load_observer(), tmp_path / "recipe.json", tmp_path / "pipe", []

    def observe(raw):
        time.sleep(1)  # The reader leaves if we closed the pipe before this. A second open() would then wait for ever.
        return {"read": raw.decode()}

    monkeypatch.setattr(observer, "observe_recipe_bytes", observe)
    recipe.write_text("{}")
    os.mkfifo(pipe)
    threads = [threading.Thread(target=target, daemon=True) for target in (
        lambda: seen.append(pipe.read_text()), lambda: observer.main(["--recipe", str(recipe), "--output", str(pipe)]))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert seen == ['{"read":"{}"}\n'] and not any(thread.is_alive() for thread in threads)
