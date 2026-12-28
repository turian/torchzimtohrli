# SPDX-License-Identifier: Apache-2.0
"""Let one run of the suite test the PyTorch sample loops where this checkout also holds the C loops."""

import os

if os.environ.get("TORCHZIMTOHRLI_TEST_PYTORCH_LOOPS") == "1":
    from torchzimtohrli import _cpu_loops

    _cpu_loops.LIBRARIES.clear()
