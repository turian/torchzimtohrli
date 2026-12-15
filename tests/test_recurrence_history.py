"""Check the published aggregate independently of any new Torch run."""

from pathlib import Path


# RECURRENCE_CONTROLS at 0d1596ce92027f5f965d31a19c570d7572e5ba66
# https://github.com/turian/torchzimtohrli/actions/runs/49502704428
# Field -> words, direct/blocked changed and max, blocked/split changed and max.
_HISTORY = {
    "frames": (1920, 1728, 73400320, 1594, 8388608),
    "phase": (256, 223, 0.00555419921875, 193, 0.000732421875),
    "first": (1280, 1099, 0.0045166015625, 1014, 0.001220703125),
    "second": (1280, 1110, 0.025390625, 1038, 0.0048828125),
    "third": (1280, 1131, 0.375, 1055, 0.078125),
    "current": (640, 605, 73400320, 571, 5242880),
    "pending": (640, 554, 84, 526, 11),
}


def test_historical_recurrence_table_matches_saved_aggregate():
    text = (Path(__file__).resolve().parents[1] / "docs" / "recurrence.md").read_text()
    table = text.split("| Field | Words |", 1)[1].split("\n\n", 1)[0]
    rows = []
    for line in table.splitlines()[2:]:
        name, *values = line.strip("|").split("|")
        rows.append((name.strip().lower(), tuple(float(x.replace(",", "")) for x in values)))
    assert rows == list(_HISTORY.items())
