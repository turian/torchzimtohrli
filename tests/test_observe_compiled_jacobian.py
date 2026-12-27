"""Check what the compiled Jacobian observer reports for the source tree."""

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

# A subprocess, because the fault we observe breaks later compiled calls in its process.
_SCRIPT = r"""
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("observer", sys.argv[1])
observer = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = observer  # torch._dynamo imports it by name.
spec.loader.exec_module(observer)
print(json.dumps(observer.observe_recipe(sys.stdin.buffer.read())))
"""


@pytest.mark.skipif(sys.version_info >= (3, 15), reason="torch.compile is not supported on 3.15+")
@pytest.mark.skipif(torch.__version__ < "2.5", reason="PyTorch 2.4 cannot compile any torch.func.jacrev")
def test_observer_reports_the_gradient_or_the_refusal():
    recipe = {
        "schema": "compiled-jacobian-recipe-v1",
        "reference": [(i * 997) % 8001 - 4000 for i in range(1200)],
        "degraded": [(i * 997) % 8001 - 4000 + (i * 331) % 801 - 400 for i in range(1200)],
        "probe": [0.5, 1.5],
        "offset": 1.0,
        "step": 1e-2,
    }
    path = ROOT / "tools/verification/observe_compiled_jacobian.py"
    run = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(path)],
        input=json.dumps(recipe).encode(),
        capture_output=True,
        cwd=ROOT,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr.decode()
    observed = json.loads(run.stdout)
    values = {
        key: [entry["value"] for entry in observed[key] or ()]
        for key in ("square_before", "compiled", "eager", "square_after", "square_restored")
    }
    square = [1.0, 0.0, 0.0, 3.0]
    assert values["square_before"] == square
    assert values["square_restored"] == square
    assert any(values["eager"])
    version = torch.torch_version.TorchVersion(torch.__version__)
    if version < "2.12":
        assert observed["compiled"] is None
        assert "zero gradient" in observed["refusal"]
    else:
        assert observed["refusal"] is None
        torch.testing.assert_close(
            torch.tensor(values["compiled"]), torch.tensor(values["eager"])
        )
        assert values["square_after"] == square
