"""Observe Torch and pinned Google on a manifest of FSD50K clips.

The manifest on the command line names every clip with its size and SHA-256.
We fetch those bytes, derive the estimates below and print one JSON record per
line. We compute no tolerance, summary or verdict here.

Estimates of a reference x at 48 kHz, each clipped to [-1, 1] and narrowed to
binary32. All arithmetic on x is in binary64 except half_gain and scaled_099,
which multiply the binary32 words.

- noise_40db: x plus white noise of standard deviation 0.01 * RMS(x), drawn by
  numpy.random.default_rng(<Freesound id>).standard_normal (PCG64).
- lowpass_8khz: scipy.signal.fftconvolve(x, firwin(255, 8000, fs=48000),
  mode="same"), with firwin's default Hamming window.
- pcm8: round(x * 128) / 128, ties to even.
- half_gain: x * 0.5.
- identity: x.

For every estimate but identity, ``torch_099`` holds Torch's score of the
estimate times 0.99. A verifier can use it as a planted wrong input.
"""

import argparse
import hashlib
import io
import json
import struct
import sys
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
import torch
from scipy.signal import fftconvolve, firwin, resample_poly

WINDOW = 48_000  # Loudest second, for the paths that are too slow on whole clips.
GRADIENT_SAMPLES = 16_384  # Short excerpts, within every gradient limit.
FULL_PATHS = ("cuda_fused",)
WINDOW_PATHS = ("cpu", "cuda_torch", "cuda_fused")
GRADIENT_PATHS = ("cpu", "cuda_torch", "cuda_auto")
PATHS = {"cpu": ("cpu", "torch"), "cuda_torch": ("cuda", "torch"),
         "cuda_fused": ("cuda", "cuda_fused"), "cuda_auto": ("cuda", "auto")}


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def word(value):
    """The binary32 bits of a score."""
    return struct.unpack("<I", struct.pack("<f", value))[0]


def emit(kind, record):
    print(kind + " " + json.dumps(record), flush=True)


def load(spec, clip):
    url = (f"https://huggingface.co/datasets/{spec['repository']}/resolve/{spec['revision']}"
           f"/clips/{spec['split']}/{int(clip['id'])}.wav")
    with urllib.request.urlopen(url, timeout=60) as response:
        raw = response.read()
    if len(raw) != clip["bytes"] or hashlib.sha256(raw).hexdigest() != clip["sha256"]:
        raise SystemExit(f"BLOCKED: {clip['id']} bytes differ from the manifest")
    with wave.open(io.BytesIO(raw)) as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 44_100):
            raise SystemExit(f"BLOCKED: {clip['id']} is not mono 44.1 kHz PCM16")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float64) / 32768
    resampled = resample_poly(samples, 160, 147)
    return np.clip(resampled, -1, 1).astype(np.float32), int((np.abs(resampled) > 1).sum())


def degrade(reference, seed):
    wide = reference.astype(np.float64)
    rms = float(np.sqrt(np.mean(wide ** 2)))
    estimates = {
        "noise_40db": reference + np.random.default_rng(seed).standard_normal(reference.size) * rms * 0.01,
        "lowpass_8khz": fftconvolve(wide, firwin(255, 8000, fs=48_000), mode="same"),
        "pcm8": np.round(wide * 128) / 128,
        "half_gain": reference * 0.5,
        "identity": reference,
    }
    return {name: np.ascontiguousarray(np.clip(value, -1, 1).astype(np.float32))
            for name, value in estimates.items()}


def loudest(samples, length):
    """The first start of the window with the most energy."""
    total = np.concatenate(([0.0], np.cumsum(samples.astype(np.float64) ** 2)))
    return int(np.argmax(total[length:] - total[:-length])) if samples.size > length else 0


def tensor(array, device):
    return torch.from_numpy(array.copy()).to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--pyohrli-dir", required=True, help="built pinned Google binding")
    parser.add_argument("--start", type=int, default=0, help="first clip in manifest order")
    parser.add_argument("--count", type=int, help="number of clips (default: the rest)")
    parser.add_argument("--eager", type=int, default=0,
                        help="run eager CUDA on manifest positions below this")
    args = parser.parse_args()

    sys.path.insert(0, args.pyohrli_dir)
    import pyohrli

    from torchzimtohrli.functional import zimtohrli

    google = pyohrli.Pyohrli()
    spec = json.loads(args.manifest.read_bytes())
    stop = None if args.count is None else args.start + args.count
    clips = spec["clips"][args.start:stop]
    emit("ENV", {"observer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                 "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                 "cpu_isa": torch.backends.cpu.get_cpu_capability(), "numpy": np.__version__,
                 "start": args.start, "clips": len(clips), "eager": args.eager})

    def torch_score(estimate, reference, key):
        device, backend = PATHS[key]
        with torch.no_grad():
            return float(zimtohrli(tensor(estimate, device), tensor(reference, device), backend=backend))

    started = time.time()
    for position, clip in enumerate(clips, args.start):
        reference, clipped = load(spec, clip)
        estimates = degrade(reference, int(clip["id"]))
        skip = () if position < args.eager else ("cuda_torch",)
        for kind, estimate in estimates.items():
            for scope, length, paths in (("full", None, FULL_PATHS), ("window", WINDOW, WINDOW_PATHS)):
                offset = 0 if length is None else loudest(reference, length)
                end = None if length is None else offset + length
                ref, est = reference[offset:end].copy(), estimate[offset:end].copy()
                score = float(google.distance(ref, est))
                row = {"id": clip["id"], "kind": kind, "scope": scope, "offset": offset,
                       "samples": ref.size, "clipped_by_resampler": clipped,
                       "reference_sha256": digest(ref), "estimate_sha256": digest(est),
                       "google": score, "google_bits": word(score),
                       "google_again_bits": word(float(google.distance(ref, est)))}
                for key in (k for k in paths if k not in skip):
                    value = torch_score(est, ref, key)
                    row[key], row[key + "_bits"] = value, word(value)
                if kind != "identity":
                    row["torch_099_path"] = paths[-1]
                    row["torch_099"] = torch_score(est * np.float32(0.99), ref, paths[-1])
                emit("ROW", row)
        # Gradients. Google has none, so its scores on either side of the
        # estimate give a central difference along the CPU gradient.
        offset = loudest(reference, GRADIENT_SAMPLES)
        for kind in ("noise_40db", "lowpass_8khz"):
            ref = reference[offset:offset + GRADIENT_SAMPLES].copy()
            est = estimates[kind][offset:offset + GRADIENT_SAMPLES].copy()
            gradients = {}
            for key in (k for k in GRADIENT_PATHS if k not in skip):
                device, backend = PATHS[key]
                leaf = tensor(est, device).requires_grad_()
                zimtohrli(leaf, tensor(ref, device), backend=backend).backward()
                gradients[key] = leaf.grad.detach().cpu().numpy()
            cpu = gradients["cpu"].astype(np.float64)
            peak = float(np.abs(cpu).max())
            record = {"id": clip["id"], "kind": kind, "offset": offset, "samples": est.size,
                      "reference_sha256": digest(ref), "estimate_sha256": digest(est),
                      "gradient_sha256": {k: digest(v) for k, v in gradients.items()},
                      "finite": bool(all(np.isfinite(v).all() for v in gradients.values())),
                      "cpu_peak": peak}
            for key, value in gradients.items():
                if key == "cpu":
                    continue
                other = value.astype(np.float64)
                record[key] = {"max_abs_difference": float(np.abs(other - cpu).max()),
                               "cosine": float(other @ cpu / (np.linalg.norm(other) * np.linalg.norm(cpu)))
                               if peak and other.any() else None}
            if peak:
                direction = gradients["cpu"] / np.float32(peak)
                record["analytic_slope"] = float(cpu @ direction.astype(np.float64))
                for exponent in (12, 16):
                    step = np.float32(2.0 ** -exponent)
                    low, high = est - step * direction, est + step * direction
                    if max(np.abs(low).max(), np.abs(high).max()) <= 1:
                        difference = float(google.distance(ref, high)) - float(google.distance(ref, low))
                        record[f"google_slope_2^-{exponent}"] = difference / (2.0 * float(step))
            emit("GRAD", record)
        emit("DONE", {"id": clip["id"], "position": position, "seconds": round(time.time() - started)})


if __name__ == "__main__":
    main()
