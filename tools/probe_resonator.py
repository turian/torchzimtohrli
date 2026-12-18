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
    "instrumented_sha256": "fa466afee97cf190ce481e48ef55f4664c1c687f97f8b82d6c9f329ea6d71d9c",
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


def _bands(words):
    if not isinstance(words, list) or len(words) != 128 or not all(
        isinstance(w, str) and re.fullmatch("[0-9a-f]{8}", w) for w in words
    ):
        raise ValueError("expected 128 native energy words")
    values = struct.unpack(">128f", bytes.fromhex("".join(words)))
    if not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("invalid native energy")
    return values


def energy_observations(trace):
    frames, carry = [], []
    for case in trace["cases"]:
        # Only the instrumented emission is the target. The verifier separately
        # requires its scalar reconstruction to match those bytes.
        rows = case["observed_energy"]
        if not isinstance(rows, list) or len(rows) != 2 or rows != case["derived_energy"]:
            raise ValueError("missing or inconsistent native energy")
        frames.append([_bands(row) for row in rows])
        carry.append(_bands(case["observed_carry"]))

    silence, delayed = trace["cases"][0], trace["cases"][2]
    tail = delayed["rows"][-1]
    reset = silence["rows"][-1]
    state = FIELDS.index("x_before")
    drive = FIELDS.index("drive")
    energy = b"".join(struct.pack("<128f", *row) for row in frames[2])
    witness = {
        "case": "delayed", "fault": "reset_resonator", "sample": 564, "field": "x_before",
        "expected": tail[state], "observed": reset[state],
        "energy_sha256": hashlib.sha256(energy).hexdigest(),
    }
    if (trace["reset_control"] != witness or tail[state] == reset[state]
            or tail[drive] == reset[drive]):
        raise ValueError("missing or ineffective reset control")
    dropped = trace["native_carry_control"]
    change = dropped["energy"]
    band = change["band"]
    if (
        dropped["case"] != "delayed" or dropped["fault"] != "drop_carry"
        or dropped["field"] != "observed_carry"
        or any(type(dropped[k]) is not int or dropped[k] != 0 for k in ("step", "band"))
        or dropped["observed"] != "00000000" or carry[2][0] == 0
        or dropped["predicted"] != delayed["observed_carry"][0]
        or type(change["step"]) is not int or change["step"] != 1
        or type(band) is not int or not 0 <= band < 128
        or change["predicted"] != delayed["observed_energy"][1][band]
        or change["predicted"] == change["observed"]
        or dropped["altered_frames_sha256"] == delayed["frames_sha256"]
    ):
        raise ValueError("missing or ineffective native carry control")
    return frames, carry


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
    return decoded, trace, smoke["filter_sha256"]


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


class InvalidEnergy(Exception):
    """A candidate contract or internal consistency failure."""


def _measure(field, expected, actual):
    import torch

    if (
        not isinstance(actual, torch.Tensor) or actual.device != expected.device
        or actual.shape != expected.shape or actual.dtype != expected.dtype
    ):
        raise InvalidEnergy(field, "layout")
    if not torch.isfinite(actual).all() or (actual < 0).any():
        raise InvalidEnergy(field, "value")
    indices = (expected.view(torch.int32) != actual.view(torch.int32)).nonzero()
    first = None
    if len(indices):
        i = tuple(indices[0].tolist())
        first = {
            "case": CASES[i[0]][0], "band": i[-1],
            "native": struct.pack(">f", expected[i].item()).hex(),
            "torch": struct.pack(">f", actual[i].item()).hex(),
        }
        if field == "frames":
            first["step"] = i[1]
    return {
        field: expected.numel(), field + "_different": len(indices),
        field + "_max_abs": (actual.double() - expected.double()).abs().amax().item(),
    }, first


def measure_energy(decoded, observations, *, word_cases=None):
    import torch
    from torchzimtohrli import _filterbank as bank

    # Bypass the Torch front end. Replay the native drive even for signed zeros.
    drive = torch.tensor(
        [[row[-1] for row in rows] for _, rows in decoded], dtype=torch.float32, device="cpu"
    )
    frames, carry = (torch.tensor(x, dtype=torch.float32, device="cpu") for x in observations)
    actual = bank.frame_energy(drive, chunk_size=SAMPLES)
    summary, first = _measure("frames", frames, actual)
    coeff = bank._coefficients(drive.device)
    state = bank._initial_state(drive, coeff)
    emitted = []
    for part in drive[:, :-1].split([1, 30, 1, 531, 1], dim=1):
        block, state = bank._process(part, state, coeff)
        emitted.extend(block)
    # At rollover, the preceding frame's pending energy is now current.
    overlap, first_carry = _measure("carry", carry, state.current)
    last = drive[:, -1:]
    reset = last.clone()
    reset[2] = last[0]
    if reset[2].item() == last[2].item():
        raise ValueError("ineffective supplied drive reset")
    for tail in (reset, last):
        block, final = bank._process(tail, state, coeff)
        split = torch.stack(emitted + block + bank._flush(final), dim=1)
        if not torch.equal(actual.view(torch.int32), split.view(torch.int32)):
            raise InvalidEnergy("frames", "tail_reset" if tail is reset else "split")
    if word_cases is not None:
        def words(row):
            return [f"{x & 0xffffffff:08x}" for x in row.view(torch.int32).tolist()]

        for (name, _, _), pair, overlap_row in zip(CASES, actual, state.current, strict=True):
            word_cases.append({
                "id": name, "frames": [words(row) for row in pair], "carry": words(overlap_row),
            })
    return {**summary, **overlap}, {"frames": first, "carry": first_carry}


def _publish(record, destination):
    payload = json.dumps(record, allow_nan=False, separators=(",", ":")).encode("utf-8")
    # A hard link publishes the complete, closed file exclusively, even if a
    # second writer claimed the destination or left a dangling symlink.
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
            temp_name = out.name
            os.fchmod(out.fileno(), 0o600)
            if out.write(payload) != len(payload):
                raise OSError("short diagnostic write")
        os.link(temp_name, destination)
    finally:
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
    return hashlib.sha256(payload).hexdigest()


def _save_difference(difference, destination):
    if destination:
        try:
            _publish(difference, destination)
        except (OSError, TypeError, ValueError, RecursionError):
            print("WARN: could not save the private diagnostic")


def report_failure(difference, destination):
    if "mismatch" in difference:
        print("FAIL", difference["schedule"], difference["field"], difference["mismatch"])
    else:
        print("FAIL", *(difference[k] for k in ("schedule", "case", "sample", "field")))
    _save_difference(difference, destination)
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--difference", type=Path, help="new private file for the first mismatch")
    parser.add_argument("--energy-words", type=Path, help="new private file for the Rust recount")
    args = parser.parse_args(argv)
    word_cases = [] if args.energy_words else None
    try:
        if (
            args.energy_words and args.difference
            and args.difference.resolve() == args.energy_words.resolve()
        ):
            print("BLOCKED: private outputs need separate destinations")
            return 2
        decoded, trace, filter_sha256 = load_stage(args.stage)
        difference = compare(decoded)
        if difference:
            return report_failure(difference, args.difference)
        print("PASS: CPU resonator, 5 cases x 565 samples x 7 operands x 2 schedules")
        summary, first = measure_energy(decoded, energy_observations(trace), word_cases=word_cases)
    except InvalidEnergy as error:
        field, mismatch = error.args
        return report_failure(
            {"schedule": "supplied", "field": field, "mismatch": mismatch}, args.difference
        )
    except (ValueError, TypeError, KeyError, IndexError, struct.error):
        print("BLOCKED: invalid native filter stage or operands")
        return 2
    except (OSError, RuntimeError, ImportError):
        print("BLOCKED: native stage or Torch environment unavailable")
        return 2
    if args.energy_words:
        try:
            digest = _publish({
                "schema": "torch-supplied-energy-v1", "filter_sha256": filter_sha256,
                "cases": word_cases,
            }, args.energy_words)
        except (OSError, TypeError, ValueError, RuntimeError):
            print("BLOCKED: could not publish the private energy record")
            return 2
    if any(first.values()):
        _save_difference({"status": "MEASURED", **first}, args.difference)
    print("CPU_FRAME_ENERGY", json.dumps(summary, allow_nan=False, separators=(",", ":")))
    if args.energy_words:
        print("CPU_ENERGY_SHA256", digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
