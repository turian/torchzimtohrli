"""Return SciPy's signed rank correlation for each supplied prediction vector."""

import json
import sys

from scipy.stats import spearmanr


if __name__ == "__main__":
    mos, *predictions = json.load(sys.stdin)
    json.dump(
        [float(spearmanr(mos, values).statistic) for values in predictions],
        sys.stdout,
        allow_nan=False,
    )
