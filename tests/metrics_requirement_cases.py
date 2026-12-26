"""The metrics requirement lines that all three distribution gates must judge alike.

The gates are scripts/publish.py, tools/check_dist.py and tools/verification/verify_wheel.py.
"""

ACCEPTED = (
    'torchmetrics>=1.9; extra == "metrics"',
    "torchmetrics>=1.9 ; extra == 'metrics'",
    'torchmetrics>=1.9; (extra == "metrics")',
    "torchmetrics>=1.9 ; ( extra == 'metrics' )",
)
REJECTED = (
    "torchmetrics>=1.9",
    """torchmetrics>=1.9; extra == 'metrics\"""",
    """torchmetrics>=1.9; extra == "metrics'""",
    """torchmetrics>=1.9; (extra == 'metrics\")""",
    """torchmetrics>=1.9; (extra == "metrics')""",
    'torchmetrics>=1.9; extra == "other"',
    'torchmetrics>=1.9,<1.10; extra == "metrics"',
)
