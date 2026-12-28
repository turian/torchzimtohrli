# SPDX-License-Identifier: Apache-2.0
"""Compile the C sample loops for this system into the source tree, where the wheel build finds them.

Run it with any Python that has no need for PyTorch: python -I tools/build_cpu_loops.py [COMPILER]
"""

import ast
from pathlib import Path
import platform
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "torchzimtohrli"
# No contraction: the source says where an operation rounds once.
FLAGS = ["-O3", "-std=gnu11", "-shared", "-ffp-contract=off", "-fno-math-errno", "-fvisibility=hidden",
         "-Wall", "-Wextra", "-Werror"]


def libraries():
    """Read the file names from _cpu_loops.py, which we cannot import without PyTorch."""
    for node in ast.parse((PACKAGE / "_cpu_loops.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "LIBRARIES":
            return ast.literal_eval(node.value)
    raise LookupError("LIBRARIES")


def main():
    name = libraries().get((sys.platform, platform.machine()))
    if name is None:
        raise SystemExit(f"BLOCKED we ship no C loops for {sys.platform} {platform.machine()}")
    # Leave out what varies between two builds of the same source: a build identifier and, on Windows, a time.
    system = {"linux": ["-fPIC", "-s", "-Wl,--build-id=none"], "win32": ["-s", "-static", "-Wl,--no-insert-timestamp"],
              "darwin": ["-mmacosx-version-min=11.0", f"-Wl,-install_name,{name}"]}[sys.platform]
    compiler = sys.argv[1] if len(sys.argv) > 1 else "cc"
    (PACKAGE / "libs").mkdir(exist_ok=True)
    subprocess.run([compiler, *FLAGS, *system, "_cpu_loops.c", "-o", f"libs/{name}", "-lm"], cwd=PACKAGE, check=True)
    print(PACKAGE / "libs" / name)


if __name__ == "__main__":
    main()
