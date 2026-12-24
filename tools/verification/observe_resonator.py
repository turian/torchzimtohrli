"""Record the installed CPU drive or frame energies for supplied binary32 words."""

import json
import struct
import sys
from pathlib import Path

import torch
from torchzimtohrli import _filterbank, _resonator


def tensor(rows):
    return torch.tensor(
        [struct.unpack(f">{len(row)}f", bytes.fromhex("".join(row))) for row in rows],
        dtype=torch.float32, device="cpu",
    )


def words(value):
    if value.dtype != torch.float32 or value.device.type != "cpu":
        raise ValueError("expected binary32 CPU output")

    def encode(bits):
        return [encode(b) for b in bits] if isinstance(bits, list) else f"{bits & 0xffffffff:08x}"

    return encode(value.contiguous().view(torch.int32).tolist())


def joined(parts):
    # Encode each part first. Concatenation could promote a wrong dtype.
    return [sum(rows, []) for rows in zip(*map(words, parts), strict=True)]


def observe_drive(recipe):
    """Return the operands of every split of the same waveforms."""
    waves = tensor(recipe["waveforms"])
    schedules = []
    for widths in recipe["widths"]:
        blocks = []
        drive = _resonator._run(waves.split(widths, dim=1), waves, blocks)
        schedules.append({
            "reso_fir": joined([b.resonator_fir for b in blocks]),
            "linear_fir": joined([b.linear_fir for b in blocks]),
            "x_after": joined([b.acc0 for b in blocks]),
            "y_after": joined([b.acc1 for b in blocks]),
            "drive": words(drive),
        })
    return schedules


def observe_energy(recipe):
    """Bypass the front end. Return whole and split frames, and the carry before the last sample."""
    drives = tensor(recipe["drives"])
    whole = _filterbank.frame_energy(drives, chunk_size=drives.shape[1])
    coeff = _filterbank._coefficients(drives.device)
    state = _filterbank._initial_state(drives, coeff)
    emitted = []
    for part in drives[:, :-1].split(recipe["widths"], dim=1):
        block, state = _filterbank._process(part, state, coeff)
        emitted.extend(block)
    split = []
    for tail in recipe["tails"]:
        block, final = _filterbank._process(tensor([[word] for word in tail]), state, coeff)
        split.append(words(torch.stack(emitted + block + _filterbank._flush(final), dim=1)))
    return {"frames": words(whole), "carry": words(state.current), "split_frames": split}


@torch.inference_mode()
def observe(recipe):
    return observe_drive(recipe) if "waveforms" in recipe else observe_energy(recipe)


if __name__ == "__main__":
    print(json.dumps(observe(json.loads(Path(sys.argv[1]).read_bytes()))))
