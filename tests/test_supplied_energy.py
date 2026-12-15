"""Reader and supplied-drive controls. Native measurements need the staged probe."""

import hashlib
import struct

import pytest

from tools import probe_resonator as probe


def test_native_energy_needs_direct_observations_and_both_controls():
    zero, one = "00000000", "3f800000"
    cases = [{
        "rows": [[564] + [zero] * 10],
        "observed_energy": [[zero] * 128 for _ in range(2)],
        "derived_energy": [[zero] * 128 for _ in range(2)],
        "observed_carry": [zero] * 128,
    } for _ in probe.CASES]
    delayed = cases[2]
    delayed["frames_sha256"] = "0" * 64
    for field in ("x_before", "drive"):
        delayed["rows"][0][probe.FIELDS.index(field)] = one
    delayed["observed_carry"][0] = one
    delayed["observed_energy"][1][0] = delayed["derived_energy"][1][0] = one
    trace = {
        "cases": cases,
        "reset_control": {
            "case": "delayed", "fault": "reset_resonator", "sample": 564, "field": "x_before",
            "expected": one, "observed": zero,
            "energy_sha256": hashlib.sha256(struct.pack("<512xf508x", 1.0)).hexdigest(),
        },
        "native_carry_control": {
            "case": "delayed", "fault": "drop_carry", "field": "observed_carry",
            "step": 0, "band": 0, "observed": zero, "predicted": one,
            "energy": {"step": 1, "band": 0, "observed": zero, "predicted": one},
            "altered_frames_sha256": "1" * 64,
        },
    }
    frames, carry = probe.energy_observations(trace)
    assert frames[2][1][0] == carry[2][0] == 1.0
    for target, field, bad in (
        (delayed, "observed_energy", []),
        (delayed, "derived_energy", cases[0]["derived_energy"]),
        (delayed, "observed_carry", [zero] * 127),
        (delayed, "observed_carry", ["7f800000"] * 128),
        (trace["reset_control"], "energy_sha256", "0" * 64),
        (trace["native_carry_control"]["energy"], "step", 0),
    ):
        saved = target[field]
        target[field] = bad
        with pytest.raises(ValueError):
            probe.energy_observations(trace)
        target[field] = saved
        assert probe.energy_observations(trace) == (frames, carry)


def test_supplied_drive_masks_last_sample_but_exposes_earlier_injection():
    # The upstream waveform is deliberately nonzero. Only the supplied drive
    # can predict zero energy until we inject the earlier sample.
    silent = (0.0,) * 7
    impulse = (*silent[:-1], 1.0)
    decoded = [([1.0] * 565, [silent] * 565) for _ in probe.CASES]
    delayed = decoded[2][1]
    delayed[-1] = impulse
    observations = ([[[0.0] * 128] * 2] * 5, [[0.0] * 128] * 5)
    original = probe.measure_energy(decoded, observations)
    assert original == ({
        "frames": 1280, "frames_different": 0, "frames_max_abs": 0.0,
        "carry": 640, "carry_different": 0, "carry_max_abs": 0.0,
    }, {"frames": None, "carry": None})
    delayed[0] = impulse
    summary, first = probe.measure_energy(decoded, observations)
    for field in ("frames", "carry"):
        assert summary[field + "_different"] > 0 and summary[field + "_max_abs"] > 0
        assert first[field]["case"] == "delayed" and first[field]["band"] == 0
        assert first[field]["native"] == "00000000" != first[field]["torch"]
    assert first["frames"]["step"] == 0
    delayed[0] = silent
    assert probe.measure_energy(decoded, observations) == original
