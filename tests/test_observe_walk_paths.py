"""Check what the path observer reports for the source tree."""

import importlib.util
import json
from pathlib import Path


def test_observer_reports_routes_costs_and_the_public_call():
    path = Path(__file__).resolve().parents[1] / "tools/verification/observe_walk_paths.py"
    spec = importlib.util.spec_from_file_location("observe_walk_paths", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    recipe = {
        "pairs": [
            {"reference": [[0], [0], [1]], "estimate": [[0], [1], [0]]},
            {"reference": [[0], [1]], "estimate": [[0], [1], [1], [1]]},
        ],
        "equal_costs": [[1.0, 2, 3]],
        "waves": [{"reference": [0.0] * 40 + [0.5], "estimate": [0.25] + [0.0] * 40}],
    }
    observed = mod.observe(json.dumps(recipe).encode())
    # The first pair ties both axial moves at (1, 1). The second stops at its first edge.
    assert observed["paths"] == [[[0, 0], [1, 1], [2, 1]], [[0, 0], [1, 1]]]
    assert observed["equal_costs"] == [[[1.0, 1.0]]]
    (wave,) = observed["waves"]
    assert wave["path"] == [[0, 0]]
    assert len(wave["reference"][0]) == len(wave["estimate"][0]) == 128
    assert 0 <= wave["distance"] <= 1
