import importlib.util
import json
from pathlib import Path


def test_the_observer_reports_each_input_without_a_verdict():
    path = Path(__file__).resolve().parents[1] / "tools/verification/observe_audio_zero_gradient.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    observer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(observer)
    samples = [(7 * i) % 31 - 15 for i in range(600)]
    recipe = {
        "schema": "audio-zero-gradient-recipe-v1",
        "cells": [[16.0, 12.0], [16.0, 16.0]],
        "scale": 32,
        "reference": samples,
        "estimate": samples[::-1],
    }
    result = observer.observe_recipe(json.dumps(recipe).encode())
    assert len(result["cells"]) == 2 and len(result["gradient"]) == 600
    assert 0 < result["cells"][0]["similarity"]["value"] < 1
    assert result["cells"][0]["gradient"]["value"] > 0
    assert result["score"]["value"] > 0
