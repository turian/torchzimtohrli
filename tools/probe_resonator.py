"""Compare a private filter-drive/1 stage with the installed Torch CPU front end."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile

PINS = {
    "schema": "filter-drive/1",
    "profile": "google_latest",
    "revision": "bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94",
    "source_sha256": "83ece07c8702ca7a0fe9f645a46a4d86953a107d91812eb52183a277299a698d",
    "header_sha256": "a8f52791a5ec89e505605f3eecd8e89d91ebe50260f42609e23732d477955814",
    "probe_sha256": "1cc8f02a3dc3f46747a647a31d92ab6f55747b2e3bfd7dc4dbc3b3844ec34b9a",
    "instrumented_sha256": "53582740f384be5159d1002ca1ed5d5d7b1e4dadc5a54748d0fecd3c3cdd55f5",
    "rate": 48000,
    "compiler": "14.2.0",
    "cxxflags": "-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC",
}
OPERANDS = ["reso_fir", "linear_fir", "x_before", "y_before", "x_after", "y_after", "drive"]
FIELDS = ["sample", "first", "last", *OPERANDS, "weight"]
CASES = [
    ("silence", 0, 0),
    ("leading", 0, 1),
    ("delayed", 31, 1),
    ("negative", 31, -0.25),
    ("final", 564, 1),
]
SAMPLES = 565


def decode_case(case, recipe):
    name, index, gain = recipe
    samples = [0.0] * SAMPLES
    samples[index] = gain
    if (
        case["id"] != name
        or case["impulse"] != [index, gain]
        or case["input_sha256"] != hashlib.sha256(struct.pack("<565f", *samples)).hexdigest()
        or len(case["rows"]) != SAMPLES
    ):
        raise ValueError("case inventory or input")
    padded = samples + [0.0] * 31
    expected = []
    for t, row in enumerate(case["rows"]):
        if len(row) != len(FIELDS) or type(row[0]) is not int or row[0] != t:
            raise ValueError("row order or size")
        if not all(re.fullmatch("[0-9a-f]{8}", w) for w in row[1:]):
            raise ValueError("word encoding")
        values = struct.unpack(">10f", bytes.fromhex("".join(row[1:])))
        if not all(map(math.isfinite, values)) or values[:2] != (samples[t], padded[t + 31]):
            raise ValueError("nonfinite or shifted window")
        expected.append(values[2:-1])
    return samples, expected


def load_stage(stage):
    smoke = json.loads((stage / "smoke.json").read_bytes())
    raw = (stage / "v07-v08.json").read_bytes()
    if (
        smoke["schema"] != "native-smoke-v1"
        or smoke["build"]["google_dispatch"] != "Highway static SSE2"
        or smoke["filter_sha256"] != hashlib.sha256(raw).hexdigest()
    ):
        raise ValueError("stage provenance")
    trace = json.loads(raw)
    if trace["fields"] != FIELDS or any(trace[k] != v for k, v in PINS.items()):
        raise ValueError("native profile or fields")
    decoded = [decode_case(c, r) for c, r in zip(trace["cases"], CASES, strict=True)]
    control = trace["control"]
    first = decoded[2][1][0]
    if (
        control["case"] != "delayed"
        or control["fault"] != "omit_linear"
        or control["sample"] != 0
        or control["drive"] != first[-1]
        or control["altered_drive"] != first[OPERANDS.index("x_after")]
        or control["drive"] == control["altered_drive"]
        or control["altered_frames_sha256"] == trace["cases"][2]["frames_sha256"]
    ):
        raise ValueError("missing or ineffective linear control")
    return decoded


def compare(decoded):
    import torch

    from torchzimtohrli._resonator import _run

    waveforms, rows = zip(*decoded, strict=True)
    signals = torch.tensor(waveforms, dtype=torch.float32, device="cpu")
    expected = torch.tensor(rows, dtype=torch.float32, device="cpu")
    for schedule, widths in (("whole", [565]), ("split", [1, 30, 1, 531, 1, 1])):
        blocks = []
        drive = _run(signals.split(widths, dim=1), signals, blocks)
        columns = {
            "reso_fir": [block.resonator_fir for block in blocks],
            "linear_fir": [block.linear_fir for block in blocks],
            "x_after": [block.acc0 for block in blocks],
            "y_after": [block.acc1 for block in blocks],
        }
        # Check before cat/stack can promote a wrong dtype or fail on a short row.
        for field, parts in (("drive", [drive]), *columns.items()):
            for part in parts:
                if not isinstance(part, torch.Tensor):
                    return {
                        "schedule": schedule, "field": field, "mismatch": "type",
                        "expected": "torch.Tensor", "observed": type(part).__name__,
                    }
            if (
                any(p.ndim != 2 or p.size(0) != expected.size(0) for p in parts)
                or sum(p.size(1) for p in parts) != expected.size(1)
            ):
                return {
                    "schedule": schedule, "field": field, "mismatch": "shape",
                    "expected": list(expected.shape[:2]),
                    "observed": [list(p.shape) for p in parts],
                }
            for p in parts:
                if p.dtype != expected.dtype:
                    return {
                        "schedule": schedule, "field": field, "mismatch": "dtype",
                        "expected": str(expected.dtype), "observed": str(p.dtype),
                    }
        u, v, x, y = (torch.cat(parts, 1) for parts in columns.values())
        zero = torch.zeros_like(x[:, :1])
        prev_x = torch.cat((zero, x[:, :-1]), 1)
        prev_y = torch.cat((zero, y[:, :-1]), 1)
        actual = torch.stack((u, v, prev_x, prev_y, x, y, drive), dim=-1)
        # The native operand check treats signed zeros as numerically equal.
        bad = (actual != expected).nonzero()
        if bad.numel():
            lane, sample, field = bad[0].tolist()
            return {
                "schedule": schedule, "case": CASES[lane][0], "sample": sample,
                "field": OPERANDS[field],
                "expected": struct.pack(">f", expected[lane, sample, field].item()).hex(),
                "observed": struct.pack(">f", actual[lane, sample, field].item()).hex(),
            }
    return None


def report_failure(difference, destination):
    if "mismatch" in difference:
        print("FAIL", difference["schedule"], difference["field"], difference["mismatch"])
    else:
        print("FAIL", *(difference[k] for k in ("schedule", "case", "sample", "field")))
    if destination:
        try:
            payload = json.dumps(difference, allow_nan=False).encode("utf-8")
            # Publish only a complete, closed file. The hard link fails if the
            # destination already exists, including a dangling symbolic link.
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete_on_close=False) as out:
                os.fchmod(out.fileno(), 0o600)
                if out.write(payload) != len(payload):
                    raise OSError("short diagnostic write")
                out.close()
                os.link(out.name, destination)
        except (OSError, TypeError, ValueError, RecursionError):
            print("WARN: could not save the private diagnostic")
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--difference", type=Path, help="new private file for the first mismatch")
    args = parser.parse_args(argv)
    try:
        difference = compare(load_stage(args.stage))
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, ImportError):
        print("BLOCKED: check the native filter stage, profile and Torch environment")
        return 2
    if difference:
        return report_failure(difference, args.difference)
    print("PASS: CPU resonator, 5 cases x 565 samples x 7 operands x 2 schedules")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
