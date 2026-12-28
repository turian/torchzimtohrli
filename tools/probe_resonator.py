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

DENSE_FIR_SCHEMA = "dense-fir/1"
DENSE_FIR_INPUTS_SCHEMA = "dense-fir-inputs/1"
DENSE_FIR_OPERANDS = ("reso_fir", "linear_fir", "x_after", "y_after", "drive")
DENSE_FIR_FIELDS = ("sample", *DENSE_FIR_OPERANDS)
DENSE_FIR_PINS = {
    "schema": DENSE_FIR_SCHEMA,
    "source_sha256": PINS["source_sha256"],
    "header_sha256": PINS["header_sha256"],
    # The dense recorder captures both FIRs, the two updated states and drive.
    # Its main.cc and modified zimtohrli.cc differ from the impulse recorder.
    "probe_sha256": "8481178bfcf0e700db99f5a4f0e70c9c07115712b158556cb1c2a110a4060ade",
    "instrumented_sha256": "ff6c83b1788f6a82fdb8ea60e8145cc5ffe913e970a8909f3d2508c69e1dc3d3",
    "profile": PINS["profile"],
    "revision": PINS["revision"],
    "rate": PINS["rate"],
    "compiler": PINS["compiler"],
    "cxxflags": PINS["cxxflags"],
    "google_dispatch": "Highway static SSE2",
}
# Row-major little-endian binary32 words from the independent native run.
# A trace and its own smoke receipt alone cannot establish native identity.
DENSE_FIR_WORDS_SHA256 = {
    "two_term_cross_group": "cecc115edcaaf20327401e7a3c58b18e06963aed8d4bcadabdd8013f1a1f667b",
    "dense_broadband": "de6f9185410757562398a9435a251bc87884578250234f9bf1450aa8c8232bf4",
    "alternating_sign_cancelling": "ebfdbe0245b8b21823349233a8b15fafd6f43cffc1b446b6883dd6bfbc662a1e",
    "near_cancelling_final_reduction": "8daf041ac7017cdb532671c496654a0699072c0edaef99d3b0b4d4da0ebe7094",
    "chunk_crossing": "12131367ba3723c04c2d8a8f6b7a63ffca4c2b1cf35eb5822dc99ee3677a8889",
}
_DEFAULT_CHUNK = 2048
_LOOKAHEAD = 31
_MUL0 = 0.97018703367139569
_MUL1 = -0.02209312182872265
_RESONATOR_TAPS = (
    -0.0076247065632976318,  0.0039104155534537069,
    0.0006684663662401936,   0.0071559704794996589,
    -0.0027931528839390098,  0.0001368658992949717,
    -0.0065802540559526824,  -0.006574266432654235,
    0.0034740030608061525,   0.0030263702264320012,
    -0.0029378401470635364,  0.0034368516858611412,
    0.0020915727560313845,   -0.001541122014895714,
    0.0033152434154573407,   0.0015489639154823477,
    -0.012691890416423556,   -0.00027840484849307723,
    -0.0010427818083574192,  -0.0087889956707155811,
    -0.0066266333272295289,  -0.00080043637110705163,
    -0.0072998536521213225,  0.0036816757141278035,
    -0.00031555808271841742, 0.00099264355318687508,
    -0.0012897138783731826,  0.0013771982014390573,
    0.0070121198631592861,   -0.0016488166452599629,
    -0.00727301918260589,    0.010964231292090421,
)
_LINEAR_TAPS = (
    -0.19947158175459692,   0.020092596724127186,    -0.065549345816240306,
    0.059315467827374985,   0.24679907672434401,     -0.14582584331716622,
    -0.083626881941168935,  0.31874018187263292,     0.22397287387339976,
    0.036279108994617872,   -0.13919343535956649,    0.04950990842192754,
    -0.027271514202057801,  -0.00099846257278084238, -0.10798654028268029,
    -0.10489917207275569,   -0.095906755569884164,   -0.21168952706515187,
    0.83249555081867532,    0.58484205043268755,     -0.21828800943250842,
    0.080106893472851701,   0.93016317182367492,     -0.49663918345960828,
    -1.6197347842868257,    -0.18383066061195377,    0.6236802270978099,
    1.1976849288800944,     -0.70212522492743401,    0.90598962344860279,
    -0.0018858573753579057, -0.41452533138089309,
)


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
    control = trace["reset_control"]
    # Dictionary equality alone would accept 564.0 as the sample coordinate.
    if (control != witness or type(control["sample"]) is not int
            or tail[state] == reset[state] or tail[drive] == reset[drive]):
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
        or type(control["sample"]) is not int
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


def _vacant(destination):
    """Say whether a new file can be linked at this name, without creating it."""
    return (destination.parent.is_dir() and not destination.is_symlink()
            and not destination.exists())


def _serialize(record):
    return json.dumps(record, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _publish(record, destination):
    return _link_new(_serialize(record), destination)


def _link_new(payload, destination):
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
        # A TypeError while writing, such as an unsupported temporary-file
        # option, is a defect of ours and propagates.
        try:
            payload = _serialize(difference)
        except (TypeError, ValueError, RecursionError):
            print("WARN: could not save the private diagnostic")
            return
        try:
            _link_new(payload, destination)
        except (OSError, ValueError):
            print("WARN: could not save the private diagnostic")


def report_failure(difference, destination):
    if "mismatch" in difference:
        print("FAIL", difference["schedule"], difference["field"], difference["mismatch"])
    else:
        print("FAIL", *(difference[k] for k in ("schedule", "case", "sample", "field")))
    _save_difference(difference, destination)
    return 1


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _f32_hex(value):
    return struct.pack(">f", float(value)).hex()


def _f32_ulp_distance(a, b):
    fa, fb = _f32(a), _f32(b)
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return None
    ba = 0 if fa == 0.0 else struct.unpack(">I", struct.pack(">f", fa))[0]
    bb = 0 if fb == 0.0 else struct.unpack(">I", struct.pack(">f", fb))[0]

    def ordered(bits):
        return -(bits & 0x7FFFFFFF) if (bits & 0x80000000) else bits

    return abs(ordered(ba) - ordered(bb))


def _dense_broadband_samples(length, seed):
    digest = hashlib.shake_256(seed.encode("utf-8")).digest(2 * length)
    raw = struct.unpack(f"<{length}h", digest)
    out = []
    for idx, word in enumerate(raw):
        # Guarantee every sample is nonzero and strictly in [-0.95, 0.95].
        if word == 0:
            word = 1 if (idx % 2 == 0) else -1
        out.append(_f32((word / 32768.0) * 0.95))
    return out


def _near_cancelling_block(taps, delta=1e-4):
    """Build 32 samples in [-1, 1] whose even/odd tap sums nearly cancel in _dot32."""
    f32_taps = [_f32(t) for t in taps]
    even_abs = math.fsum(abs(f32_taps[k]) for k in range(0, 32, 2))
    odd_abs = math.fsum(abs(f32_taps[k]) for k in range(1, 32, 2))
    if even_abs >= odd_abs:
        even_scale = (odd_abs - delta) / even_abs
        odd_scale = 1.0
    else:
        even_scale = 1.0
        odd_scale = (even_abs - delta) / odd_abs
    block = []
    for k, tap in enumerate(f32_taps):
        sign = 1.0 if tap >= 0.0 else -1.0
        if k % 2 == 0:
            block.append(_f32(even_scale * sign))
        else:
            block.append(_f32(-odd_scale * sign))
    return block


def _max_active_terms_per_window(samples):
    padded = list(samples) + [0.0] * _LOOKAHEAD
    best = 0
    for t in range(len(samples)):
        active = sum(1 for k in range(32) if padded[t + k] != 0.0)
        if active > best:
            best = active
    return best


def _dense_chunk_schedules(length):
    default_widths = []
    remaining = length
    while remaining > 0:
        width = min(_DEFAULT_CHUNK, remaining)
        default_widths.append(width)
        remaining -= width

    # Irregular widths crossing lookahead (31), FIR width (32), frame hop (564),
    # and default chunk boundary (2048).
    anchors = (1, 15, 16, 31, 1, 32, 33, 435, 1, 563, 1, 919, 1, 31, 1)
    split_widths = []
    pos = 0
    for width in anchors:
        if pos >= length:
            break
        step = min(width, length - pos)
        split_widths.append(step)
        pos += step
    if pos < length:
        split_widths.append(length - pos)

    return (
        ("whole", [length]),
        ("default_chunk", default_widths),
        ("split", split_widths),
    )


def dense_fir_cases():
    """Return deterministic dense, cancelling, near-cancelling, and chunk-crossing FIR cases."""
    two_term = [0.0] * 64
    for idx, val in (
        (0, 0.75), (8, -0.75), (16, 0.5), (24, -0.5),
        (36, 0.625), (40, -0.625), (50, 0.875), (63, -0.875),
    ):
        two_term[idx] = _f32(val)

    dense = _dense_broadband_samples(96, "dense-fir-v1/dense_broadband")

    alternating = []
    for t in range(48):
        sign = 1.0 if _LINEAR_TAPS[t % 32] >= 0.0 else -1.0
        alternating.append(_f32(0.875 * sign * (1.0 if t % 2 == 0 else -1.0)))
    for t in range(48):
        alternating.append(_f32(0.9375 * (1.0 if t % 2 == 0 else -1.0)))

    near_linear = _near_cancelling_block(_LINEAR_TAPS, delta=1e-4)
    near_reso = _near_cancelling_block(_RESONATOR_TAPS, delta=1e-5)
    near_tail = [_f32(-0.75 * v) for v in near_linear]
    near_cancelling = near_linear + near_reso + near_tail

    # Length 2048 + 64 = 2112 guarantees dense windows cross _DEFAULT_CHUNK = 2048.
    chunk_crossing = _dense_broadband_samples(_DEFAULT_CHUNK + 64, "dense-fir-v1/chunk_crossing")

    specs = (
        ("two_term_cross_group", two_term),
        ("dense_broadband", dense),
        ("alternating_sign_cancelling", alternating),
        ("near_cancelling_final_reduction", near_cancelling),
        ("chunk_crossing", chunk_crossing),
    )
    cases = []
    for name, values in specs:
        packed = struct.pack(f"<{len(values)}f", *values)
        cases.append({
            "id": name,
            "samples": values,
            "length": len(values),
            "input_sha256": hashlib.sha256(packed).hexdigest(),
            "max_active_terms": _max_active_terms_per_window(values),
            "schedules": _dense_chunk_schedules(len(values)),
        })
    return cases


def reference_dot32_tree_f32(window, taps):
    """Independent scalar binary32 replay of _resonator._dot32's 8-lane reduction tree."""
    products = [_f32(_f32(w) * _f32(t)) for w, t in zip(window, taps, strict=True)]
    lanes = [
        _f32(_f32(_f32(products[j] + products[j + 8]) + products[j + 16]) + products[j + 24])
        for j in range(8)
    ]
    q = [_f32(lanes[j] + lanes[j + 4]) for j in range(4)]
    r = [_f32(q[j] + q[j + 2]) for j in range(2)]
    return _f32(r[0] + r[1])


def reference_dot32_sse2_f32(window, taps):
    """Independent scalar binary32 model of 4-wide static SSE2 (-ffp-contract=off) accumulation."""
    acc = [0.0, 0.0, 0.0, 0.0]
    for group in range(0, 32, 4):
        for lane in range(4):
            prod = _f32(_f32(window[group + lane]) * _f32(taps[group + lane]))
            acc[lane] = _f32(acc[lane] + prod)
    # Highway reverses four lanes and then two, folding (0, 3) and (1, 2).
    return _f32(_f32(acc[0] + acc[3]) + _f32(acc[1] + acc[2]))


def reference_dot32_f64(window, taps):
    """High-precision binary64 reference dot product over f32-quantized operands and taps."""
    return math.fsum(float(_f32(w)) * float(_f32(t)) for w, t in zip(window, taps, strict=True))


def reference_fir_trace(samples, *, model="dot32_tree"):
    """Compute independent scalar (reso_fir, linear_fir, x_after, y_after, drive) rows."""
    dot_fn = {
        "dot32_tree": reference_dot32_tree_f32,
        "sse2_4wide": reference_dot32_sse2_f32,
        "f64": reference_dot32_f64,
    }.get(model)
    if dot_fn is None:
        raise ValueError(f"unknown FIR reference model: {model!r}")
    padded = [_f32(v) for v in samples] + [0.0] * _LOOKAHEAD
    a, b = _f32(_MUL0), _f32(_MUL1)
    x = y = 0.0
    rows = []
    for t in range(len(samples)):
        window = padded[t : t + 32]
        u = dot_fn(window, _RESONATOR_TAPS)
        v = dot_fn(window, _LINEAR_TAPS)
        if model == "f64":
            x = _MUL0 * x + _MUL1 * y + u
            y = y + x
            d = x + v
        else:
            x = _f32(_f32(_f32(a * x) + _f32(b * y)) + u)
            y = _f32(y + x)
            d = _f32(x + v)
        rows.append((u, v, x, y, d))
    return rows


def _run_torch_dense_schedules(case):
    """Run Torch _resonator._run on every schedule for one dense case."""
    import torch
    from torchzimtohrli._resonator import _run

    signal = torch.tensor([case["samples"]], dtype=torch.float32, device="cpu")
    outputs = {}
    for schedule, widths in case["schedules"]:
        blocks = []
        drive = _run(signal.split(widths, dim=1), signal, blocks)
        reso_fir = torch.cat([block.resonator_fir for block in blocks], dim=1)
        linear_fir = torch.cat([block.linear_fir for block in blocks], dim=1)
        acc0 = torch.cat([block.acc0 for block in blocks], dim=1)
        acc1 = torch.cat([block.acc1 for block in blocks], dim=1)
        stacked = torch.stack((reso_fir, linear_fir, acc0, acc1, drive), dim=-1)[0]
        if not torch.isfinite(stacked).all():
            raise FloatingPointError(f"nonfinite Torch resonator output in {case['id']} ({schedule})")
        outputs[schedule] = stacked
    return outputs


def compare_dense_fir_local(cases=None):
    """Verify chunk invariance and _dot32 tree parity on dense/cancelling FIR traces.

    Honest provenance: without a staged pinned native C++ dense-fir/1 trace,
    native_cpp_comparison is explicitly marked UNMEASURED.
    """
    import torch

    case_list = dense_fir_cases() if cases is None else list(cases)
    case_reports = []
    first_mismatch = None
    all_ok = True

    for case in case_list:
        outputs = _run_torch_dense_schedules(case)
        whole = outputs["whole"]
        chunk_exact = True
        for schedule, tensor in outputs.items():
            if schedule == "whole":
                continue
            diff = (tensor.view(torch.int32) != whole.view(torch.int32)).nonzero()
            if diff.numel():
                chunk_exact = False
                all_ok = False
                sample_idx, field_idx = diff[0].tolist()
                if first_mismatch is None:
                    first_mismatch = {
                        "kind": "chunk_invariance",
                        "schedule": schedule,
                        "case": case["id"],
                        "sample": sample_idx,
                        "field": DENSE_FIR_OPERANDS[field_idx],
                        "expected": _f32_hex(whole[sample_idx, field_idx].item()),
                        "observed": _f32_hex(tensor[sample_idx, field_idx].item()),
                    }

        tree_rows = reference_fir_trace(case["samples"], model="dot32_tree")
        sse2_rows = reference_fir_trace(case["samples"], model="sse2_4wide")
        f64_rows = reference_fir_trace(case["samples"], model="f64")
        tree_tensor = torch.tensor(tree_rows, dtype=torch.float32)

        bad_tree = (whole != tree_tensor).nonzero()
        dot32_tree_exact = bad_tree.numel() == 0
        if not dot32_tree_exact:
            all_ok = False
            sample_idx, field_idx = bad_tree[0].tolist()
            if first_mismatch is None:
                first_mismatch = {
                    "kind": "dot32_tree_mismatch",
                    "schedule": "whole",
                    "case": case["id"],
                    "sample": sample_idx,
                    "field": DENSE_FIR_OPERANDS[field_idx],
                    "expected": _f32_hex(tree_tensor[sample_idx, field_idx].item()),
                    "observed": _f32_hex(whole[sample_idx, field_idx].item()),
                }

        whole_list = whole.tolist()
        sse2_max_abs = 0.0
        sse2_max_ulp = 0
        f64_max_abs = 0.0
        max_cancellation_ratio = 1.0
        padded = list(case["samples"]) + [0.0] * _LOOKAHEAD
        for t in range(case["length"]):
            window = padded[t : t + 32]
            for field_idx, taps in ((0, _RESONATOR_TAPS), (1, _LINEAR_TAPS)):
                got = whole_list[t][field_idx]
                s2 = sse2_rows[t][field_idx]
                ref64 = f64_rows[t][field_idx]
                sse2_max_abs = max(sse2_max_abs, abs(got - s2))
                ulp = _f32_ulp_distance(got, s2)
                if ulp is not None:
                    sse2_max_ulp = max(sse2_max_ulp, ulp)
                f64_max_abs = max(f64_max_abs, abs(got - ref64))
                abs_sum = math.fsum(abs(float(_f32(w)) * float(_f32(tp))) for w, tp in zip(window, taps))
                if abs_sum > 0.0 and abs(ref64) > 0.0:
                    max_cancellation_ratio = max(max_cancellation_ratio, abs_sum / abs(ref64))

        case_reports.append({
            "id": case["id"],
            "length": case["length"],
            "input_sha256": case["input_sha256"],
            "max_active_terms": case["max_active_terms"],
            "chunk_invariance_exact": chunk_exact,
            "dot32_tree_exact": dot32_tree_exact,
            "sse2_model_max_abs": sse2_max_abs,
            "sse2_model_max_ulp": sse2_max_ulp,
            "f64_max_abs": f64_max_abs,
            "max_cancellation_ratio": max_cancellation_ratio,
        })

    return {
        "schema": DENSE_FIR_SCHEMA,
        "observation_origin": "diagnostic_replay",
        "reference_model_origin": "independent_reconstruction",
        "native_cpp_comparison": "UNMEASURED",
        "ok": all_ok,
        "first_mismatch": first_mismatch,
        "cases": case_reports,
    }


def _dense_record(raw):
    def unique_fields(pairs):
        record = dict(pairs)
        if len(record) != len(pairs):
            raise ValueError("duplicate dense FIR field")
        return record

    def invalid_constant(value):
        raise ValueError(f"invalid dense FIR constant {value}")

    try:
        record = json.loads(raw, object_pairs_hook=unique_fields, parse_constant=invalid_constant)
    except RecursionError as error:
        raise ValueError("excessive dense FIR nesting") from error
    if not isinstance(record, dict):
        raise ValueError("expected dense FIR object")
    return record


def _check_dense_controls(trace):
    # Two distinct faults in the first case. Omitting the linear branch leaves
    # x_after as the drive. Resetting both accumulators before update 1 leaves
    # exactly that sample's resonator FIR output as x_after.
    first, second = trace["cases"][0]["rows"][:2]
    controls = trace.get("controls")
    if not isinstance(controls, list) or len(controls) != 2:
        raise ValueError("dense-fir/1 native controls missing")
    for control, fault, row, field, altered in (
        (controls[0], "omit_linear", first, "drive", "x_after"),
        (controls[1], "reset_resonator", second, "x_after", "reso_fir"),
    ):
        original = row[DENSE_FIR_FIELDS.index(field)]
        changed = row[DENSE_FIR_FIELDS.index(altered)]
        if (
            original == changed
            or not isinstance(control, dict)
            or type(control.get("sample")) is not int
            or control != {
                "case": "two_term_cross_group",
                "fault": fault,
                "sample": row[0],
                "field": field,
                "original": original,
                "altered": changed,
            }
        ):
            raise ValueError(f"ineffective dense-fir/1 native control: {fault}")


def load_dense_fir_trace(path):
    """Check the dense trace against its trusted stage's smoke receipt."""
    path = Path(path)
    raw = path.read_bytes()
    trace = _dense_record(raw)
    if trace.get("fields") != list(DENSE_FIR_FIELDS):
        raise ValueError("dense-fir/1 fields mismatch")
    for key, expected in DENSE_FIR_PINS.items():
        if type(trace.get(key)) is not type(expected) or trace[key] != expected:
            raise ValueError(f"dense-fir/1 provenance pin mismatch for {key}")
    digest = hashlib.sha256(raw).hexdigest()
    smoke_raw = (path.parent / "smoke.json").read_bytes()
    smoke = _dense_record(smoke_raw)
    if (
        smoke.get("schema") != "native-smoke-v1"
        or not isinstance(smoke.get("build"), dict)
        or smoke["build"].get("google_dispatch") != trace["google_dispatch"]
        or smoke.get("dense_fir_sha256") != digest
    ):
        raise ValueError("dense-fir/1 smoke binding")
    expected_cases = dense_fir_cases()
    raw_cases = trace.get("cases")
    if not isinstance(raw_cases, list) or len(raw_cases) != len(expected_cases):
        raise ValueError("dense-fir/1 case inventory mismatch")
    decoded = []
    for entry, spec in zip(raw_cases, expected_cases, strict=True):
        if (
            not isinstance(entry, dict)
            or type(entry.get("length")) is not int
            or entry.get("id") != spec["id"]
            or entry.get("length") != spec["length"]
            or entry.get("input_sha256") != spec["input_sha256"]
        ):
            raise ValueError(f"dense-fir/1 input mismatch for {spec['id']}")
        rows = entry.get("rows")
        if not isinstance(rows, list) or len(rows) != spec["length"]:
            raise ValueError(f"dense-fir/1 row count mismatch for {spec['id']}")
        expected_rows = []
        for t, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != len(DENSE_FIR_FIELDS):
                raise ValueError("dense-fir/1 row size")
            if type(row[0]) is not int or row[0] != t:
                raise ValueError("dense-fir/1 row order")
            if not all(isinstance(w, str) and re.fullmatch("[0-9a-f]{8}", w) for w in row[1:]):
                raise ValueError("dense-fir/1 word encoding")
            values = struct.unpack(">5f", bytes.fromhex("".join(row[1:])))
            if not all(map(math.isfinite, values)):
                raise ValueError("dense-fir/1 nonfinite native operand")
            expected_rows.append(values)
        words = b"".join(struct.pack("<5f", *row) for row in expected_rows)
        if hashlib.sha256(words).hexdigest() != DENSE_FIR_WORDS_SHA256[spec["id"]]:
            raise ValueError(f"dense-fir/1 native words mismatch for {spec['id']}")
        decoded.append((spec, expected_rows))
    _check_dense_controls(trace)
    return {
        "trace_sha256": digest,
        "smoke_sha256": hashlib.sha256(smoke_raw).hexdigest(),
        "decoded": decoded,
    }


def compare_dense_fir_trace(loaded, *, max_ulp_tol=0, max_abs_tol=None):
    """Compare Torch dense FIR outputs directly against a pinned native C++ dense-fir/1 trace."""
    import torch

    if type(max_ulp_tol) is not int or max_ulp_tol < 0:
        raise ValueError("max_ulp_tol must be a non-negative integer")
    if max_abs_tol is not None and (not math.isfinite(max_abs_tol) or max_abs_tol < 0.0):
        raise ValueError("max_abs_tol must be finite and non-negative")

    case_reports = []
    first_mismatch = None
    all_ok = True

    for spec, native_rows in loaded["decoded"]:
        outputs = _run_torch_dense_schedules(spec)
        whole = outputs["whole"]
        native_tensor = torch.tensor(native_rows, dtype=torch.float32)

        chunk_exact = True
        for schedule, tensor in outputs.items():
            if schedule == "whole":
                continue
            diff = (tensor.view(torch.int32) != whole.view(torch.int32)).nonzero()
            if diff.numel():
                chunk_exact = False
                all_ok = False
                sample_idx, field_idx = diff[0].tolist()
                if first_mismatch is None:
                    first_mismatch = {
                        "kind": "chunk_invariance",
                        "schedule": schedule,
                        "case": spec["id"],
                        "sample": sample_idx,
                        "field": DENSE_FIR_OPERANDS[field_idx],
                        "expected": _f32_hex(whole[sample_idx, field_idx].item()),
                        "observed": _f32_hex(tensor[sample_idx, field_idx].item()),
                    }

        different_words = 0
        max_ulp = 0
        max_abs = 0.0
        case_ok = chunk_exact
        whole_list = whole.tolist()
        for t in range(spec["length"]):
            for field_idx in range(len(DENSE_FIR_OPERANDS)):
                got = whole_list[t][field_idx]
                exp = native_rows[t][field_idx]
                ulp = _f32_ulp_distance(got, exp)
                abs_diff = abs(got - exp)
                if ulp is None or ulp > 0:
                    different_words += 1
                if ulp is not None and ulp > max_ulp:
                    max_ulp = ulp
                if abs_diff > max_abs:
                    max_abs = abs_diff
                exceeds_ulp = ulp is None or ulp > max_ulp_tol
                exceeds_abs = max_abs_tol is not None and abs_diff > max_abs_tol
                if exceeds_ulp or exceeds_abs:
                    case_ok = False
                    all_ok = False
                    if first_mismatch is None:
                        first_mismatch = {
                            "kind": "native_mismatch",
                            "schedule": "whole",
                            "case": spec["id"],
                            "sample": t,
                            "field": DENSE_FIR_OPERANDS[field_idx],
                            "native": _f32_hex(exp),
                            "torch": _f32_hex(got),
                            "ulp_diff": ulp,
                            "abs_diff": abs_diff,
                        }

        # Confirm native_tensor shape matches candidate shape.
        if native_tensor.shape != whole.shape:
            case_ok = False
            all_ok = False
        case_reports.append({
            "id": spec["id"],
            "length": spec["length"],
            "input_sha256": spec["input_sha256"],
            "max_active_terms": spec["max_active_terms"],
            "chunk_invariance_exact": chunk_exact,
            "different_words": different_words,
            "max_ulp_diff": max_ulp,
            "max_abs_diff": max_abs,
            "ok": case_ok,
        })

    return {
        "schema": DENSE_FIR_SCHEMA,
        "observation_origin": "diagnostic_replay",
        "native_cpp_comparison": "MEASURED",
        "trace_sha256": loaded["trace_sha256"],
        "smoke_sha256": loaded["smoke_sha256"],
        "max_ulp_tol": max_ulp_tol,
        "max_abs_tol": max_abs_tol,
        "ok": all_ok,
        "first_mismatch": first_mismatch,
        "cases": case_reports,
    }


def export_dense_fir_inputs(destination):
    """Publish deterministic dense-fir-inputs/1 waveforms for a native C++ probe runner."""
    payload = {
        "schema": DENSE_FIR_INPUTS_SCHEMA,
        "observation_origin": "independent_reconstruction",
        "rate": PINS["rate"],
        "cases": [
            {
                "id": case["id"],
                "length": case["length"],
                "input_sha256": case["input_sha256"],
                "max_active_terms": case["max_active_terms"],
                "sample_words": [_f32_hex(v) for v in case["samples"]],
            }
            for case in dense_fir_cases()
        ],
    }
    return _publish(payload, Path(destination))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", type=Path)
    parser.add_argument("--difference", type=Path, help="new private file for the first mismatch")
    parser.add_argument("--energy-words", type=Path, help="new private file for the Rust recount")
    parser.add_argument(
        "--dense-fir-check",
        action="store_true",
        help="run local dense/cancelling/chunk-crossing 32-tap FIR replay checks",
    )
    parser.add_argument(
        "--dense-fir-trace",
        type=Path,
        help="compare dense 32-tap FIR outputs against a pinned native C++ dense-fir/1 JSON trace",
    )
    parser.add_argument(
        "--max-ulp-tol",
        type=int,
        default=0,
        help="maximum allowed binary32 ULP difference for --dense-fir-trace (default: 0)",
    )
    parser.add_argument(
        "--dump-dense-fir-inputs",
        type=Path,
        help="publish deterministic dense-fir-inputs/1 waveforms to a new private file",
    )
    args = parser.parse_args(argv)

    if args.dump_dense_fir_inputs is not None:
        try:
            digest = export_dense_fir_inputs(args.dump_dense_fir_inputs)
        except (OSError, TypeError, ValueError):
            print("BLOCKED: could not publish dense FIR inputs")
            return 2
        print("DENSE_FIR_INPUTS_SHA256", digest)
        return 0

    if args.dense_fir_trace is not None:
        try:
            loaded = load_dense_fir_trace(args.dense_fir_trace)
            report = compare_dense_fir_trace(loaded, max_ulp_tol=args.max_ulp_tol)
        except (ValueError, TypeError, KeyError, IndexError, struct.error):
            print("BLOCKED: invalid native dense-fir/1 trace")
            return 2
        except (OSError, RuntimeError, ImportError):
            print("BLOCKED: native dense-fir/1 trace or Torch environment unavailable")
            return 2
        print("DENSE_FIR_NATIVE", json.dumps(report, allow_nan=False, separators=(",", ":")))
        return 0 if report["ok"] else 1

    if args.dense_fir_check:
        try:
            report = compare_dense_fir_local()
        except (OSError, RuntimeError, ImportError, FloatingPointError):
            print("BLOCKED: dense FIR local check failed to execute")
            return 2
        print("DENSE_FIR_LOCAL", json.dumps(report, allow_nan=False, separators=(",", ":")))
        return 0 if report["ok"] else 1

    if args.stage is None:
        print("BLOCKED: expected a stage directory or --dense-fir-* mode")
        return 2

    word_cases = [] if args.energy_words else None
    try:
        if (
            args.energy_words and args.difference
            # Folding case also catches aliases on case-insensitive filesystems.
            and str(args.difference.resolve()).casefold()
            == str(args.energy_words.resolve()).casefold()
        ):
            print("BLOCKED: private outputs need separate destinations")
            return 2
        if args.energy_words and not _vacant(args.energy_words):
            print("BLOCKED: could not publish the private energy record")
            return 2
        if args.difference and not _vacant(args.difference):
            print("WARN: could not save the private diagnostic")
            args.difference = None
        decoded, trace, filter_sha256 = load_stage(args.stage)
        observations = energy_observations(trace)
        # A broken installation must block here rather than read as a scoring failure.
        import torch  # noqa: F401
        from torchzimtohrli import _filterbank, _resonator  # noqa: F401
    # A too deeply nested file raises RecursionError or parses into a wrong stage,
    # depending on the Python version and the stack limit. Either way it is invalid.
    except (ValueError, TypeError, KeyError, IndexError, RecursionError, struct.error):
        print("BLOCKED: invalid native filter stage or operands")
        return 2
    except (OSError, RuntimeError, ImportError):
        print("BLOCKED: native stage or Torch environment unavailable")
        return 2
    # The stage is valid from here on, so an exception comes from scoring it.
    try:
        difference = compare(decoded)
        if difference:
            return report_failure(difference, args.difference)
        print("PASS: CPU resonator, 5 cases x 565 samples x 7 operands x 2 schedules")
        summary, first = measure_energy(decoded, observations, word_cases=word_cases)
    except InvalidEnergy as error:
        field, mismatch = error.args
        return report_failure(
            {"schedule": "supplied", "field": field, "mismatch": mismatch}, args.difference
        )
    except ImportError:
        print("BLOCKED: native stage or Torch environment unavailable")
        return 2
    except Exception as error:
        # The type alone, since a message can quote private operands or paths.
        print("FAIL scoring raised", type(error).__name__)
        return 1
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
