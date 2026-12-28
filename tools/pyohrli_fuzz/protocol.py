"""Pure-stdlib IPC client, startup SSE2 check, and ±1 ULP tie-flip classifier.

Runs offline in PR CI without PyTorch, NumPy, Hypothesis, Modal, or compiled C++.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import os
from pathlib import Path
import re
import select
import struct
import subprocess
import tempfile
import time
from typing import Callable, Sequence


# Pinned upstream inputs matching verifyzimtohrli/adapters/reference/pins.json.
BASE_IMAGE = (
    "docker.io/library/gcc:14.2.0-bookworm@sha256:"
    "82549aa8f90ada3236a8be70c74543132a76662ef33f0c3271ed802b81584a82"
)
PYTHON_STANDALONE_URL = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/20251014/"
    "cpython-3.13.9%2B20251014-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
)
PYTHON_STANDALONE_SHA256 = (
    "c0ccda275948c79996e46993c2c5476ff5cca606dee530f1dea712179131b348"
)
GOOGLE_ZIMTOHRLI_COMMIT = "bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94"
GOOGLE_ZIMTOHRLI_URL = (
    f"https://codeload.github.com/google/zimtohrli/tar.gz/{GOOGLE_ZIMTOHRLI_COMMIT}"
)
GOOGLE_ZIMTOHRLI_SHA256 = (
    "1b0c4aa97f306eab1d8773e1e9aaa201a713e4436aa0dee70e0b9a9e7b8a5e91"
)
HIGHWAY_COMMIT = "7fff3c667fb62475cdfb2b6c441452c8223c1a67"
HIGHWAY_URL = f"https://codeload.github.com/google/highway/tar.gz/{HIGHWAY_COMMIT}"
HIGHWAY_SHA256 = (
    "609c611e6445bb7bf80a6c426a771ecb34b91fbc9cc207b21f81df31af93cc56"
)
PYOHRLI_CXXFLAGS = "-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC"
EXPECTED_HWY_TARGET = "SSE2"
EXPECTED_HWY_TARGET_MASK = "0x4000"  # HWY_SSE2 bitmask in google/highway@7fff3c66
DEFAULT_RLIMIT_AS_MB = 4096

SAMPLE_RATE = 48_000
FRAME_HOP = 564
MAX_PUBLIC_SAMPLES = 816_000
# Discovery-only triage threshold (NOT an approved release tolerance or verification verdict).
DEFAULT_ABS_TOL = 1e-6
DEFAULT_MAX_NON_BIT_EXACT_WITNESSES = 10

DEFAULT_STARTUP_TIMEOUT_S = 15.0
DEFAULT_EVAL_TIMEOUT_S = 60.0
DEFAULT_MAX_STDERR_BYTES = 1024 * 1024
DEFAULT_MAX_STDOUT_LINE_BYTES = 64 * 1024
DEFAULT_STDERR_POLL_INTERVAL_S = 0.02
DEFAULT_STDERR_GRACE_S = 0.1

_HEX8_RE = re.compile(r"^[0-9a-f]{8}$")
_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX_MASK_RE = re.compile(r"^0x[0-9a-f]+$")


class ProtocolError(RuntimeError):
    """Raised when the worker violates the startup or line-protocol contract."""


class WorkerTimeoutError(ProtocolError):
    """Raised when a worker request exceeds its deadline."""


class WorkerStderrLimitError(ProtocolError):
    """Raised when a worker exceeds its stderr byte limit during execution."""


class WorkerEvalError(RuntimeError):
    """Raised when the worker reports a structured ERR reply."""

    def __init__(
        self,
        req_id: str,
        error_id: str,
        message: str,
        stderr_tail: str = "",
        stderr_bytes: int = 0,
    ) -> None:
        self.req_id = req_id
        self.error_id = error_id
        self.worker_message = message
        self.stderr_tail = stderr_tail
        self.stderr_bytes = int(stderr_bytes)
        super().__init__(f"[{req_id}] {error_id} (stderr_bytes={self.stderr_bytes})")


class StateLeakageError(AssertionError):
    """Raised when persistent worker outputs depend on evaluation history."""

    def __init__(self, message: str, witness: dict) -> None:
        self.witness = witness
        super().__init__(message)


@dataclass(frozen=True)
class ReadyInfo:
    hwy_target: str
    hwy_static_hex: str
    hwy_targets_hex: str
    compiler_version: str
    google_commit: str


@dataclass(frozen=True)
class Response:
    kind: str
    req_id: str
    dist_f32_hex: str | None = None
    dist_f64_hex: str | None = None
    path_len: int | None = None
    path_sha256: str | None = None
    num_steps: int | None = None
    error_id: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class CppEvalResult:
    req_id: str
    dist_f32_hex: str
    dist_f64_hex: str
    distance: float
    path_len: int
    path_sha256: str
    num_steps: int


@dataclass(frozen=True)
class EvalSnapshot:
    distance: float
    path_len: int
    path_sha256: str
    tied: bool = False


@dataclass(frozen=True)
class UlpProbeOutcome:
    label: str
    cpp: EvalSnapshot
    torch: EvalSnapshot


@dataclass(frozen=True)
class DivergenceClassification:
    classification: str
    abs_diff: float
    same_path: bool
    cpp_path_flipped_on_1ulp: bool
    cpp_1ulp_matched_torch_path: bool
    torch_1ulp_matched_cpp_path: bool
    agreeing_probe_max_diff: float | None
    probes: list[dict] = field(default_factory=list)
    torch_path_flipped_on_1ulp: bool = False
    any_nonfinite_probe: bool = False


def float32_to_hex(value: float) -> str:
    """Encode a Python float as an 8-char big-endian IEEE-754 binary32 hex word."""
    return struct.pack(">f", float(value)).hex()


def hex_to_float32(word: str) -> float:
    """Decode an 8-char big-endian IEEE-754 binary32 hex word."""
    if not isinstance(word, str) or not _HEX8_RE.fullmatch(word):
        raise ProtocolError(f"Invalid IEEE-754 binary32 hex word: {word!r}")
    return struct.unpack(">f", bytes.fromhex(word))[0]


def float64_to_hex(value: float) -> str:
    """Encode a Python float as a 16-char big-endian IEEE-754 binary64 hex word."""
    return struct.pack(">d", float(value)).hex()


def hex_to_float64(word: str) -> float:
    """Decode a 16-char big-endian IEEE-754 binary64 hex word."""
    if not isinstance(word, str) or not _HEX16_RE.fullmatch(word):
        raise ProtocolError(f"Invalid IEEE-754 binary64 hex word: {word!r}")
    return struct.unpack(">d", bytes.fromhex(word))[0]


def float32_ulp_distance(hex_a: str, hex_b: str) -> int | None:
    """Return unsigned IEEE-754 binary32 ULP distance between two finite hex words, or None."""
    val_a = hex_to_float32(hex_a)
    val_b = hex_to_float32(hex_b)
    if not (math.isfinite(val_a) and math.isfinite(val_b)):
        return None
    bits_a = int(hex_a, 16)
    bits_b = int(hex_b, 16)
    if val_a == 0.0:
        bits_a = 0
    if val_b == 0.0:
        bits_b = 0

    def to_ordered(bits: int) -> int:
        if bits & 0x80000000:
            return -(bits & 0x7FFFFFFF)
        return bits

    return abs(to_ordered(bits_a) - to_ordered(bits_b))


def nsim_ulp_distance(dist_hex_a: str, dist_hex_b: str) -> int | None:
    """Return unsigned IEEE-754 binary32 ULP distance on NSIM = float32(1.0 - d), or None.

    The value is exact only when NSIM is at least 0.5. Below that, binary32 is finer
    than the step of d, so the recovered NSIM is not the scorer's own.
    """
    val_a = hex_to_float32(dist_hex_a)
    val_b = hex_to_float32(dist_hex_b)
    if not (math.isfinite(val_a) and math.isfinite(val_b)):
        return None
    nsim_a = 1.0 - val_a
    nsim_b = 1.0 - val_b
    if not (math.isfinite(nsim_a) and math.isfinite(nsim_b)):
        return None
    try:
        nsim_hex_a = float32_to_hex(nsim_a)
        nsim_hex_b = float32_to_hex(nsim_b)
    except OverflowError:
        return None
    return float32_ulp_distance(nsim_hex_a, nsim_hex_b)


def build_non_bit_exact_witness(
    *,
    case_label: str,
    family: str,
    backend: str,
    channel: int,
    samples: int,
    input_sha256: str,
    ref_sha256: str,
    est_sha256: str,
    torch_f32_hex: str,
    cpp_f32_hex: str,
    torch_path_len: int,
    torch_path_sha256: str,
    cpp_path_len: int,
    cpp_path_sha256: str,
) -> dict:
    """Build a JSON-safe witness record for a non-bit-exact candidate evaluation."""
    torch_val = hex_to_float32(torch_f32_hex)
    cpp_val = hex_to_float32(cpp_f32_hex)
    both_finite = math.isfinite(torch_val) and math.isfinite(cpp_val)
    abs_diff = abs(torch_val - cpp_val) if both_finite else None
    same_path = torch_path_sha256 == cpp_path_sha256 and torch_path_len == cpp_path_len
    return {
        "case_label": case_label,
        "family": family,
        "backend": backend,
        "channel": int(channel),
        "samples": int(samples),
        "input_sha256": input_sha256,
        "ref_sha256": ref_sha256,
        "est_sha256": est_sha256,
        "torch_f32_hex": torch_f32_hex,
        "cpp_f32_hex": cpp_f32_hex,
        "abs_diff": abs_diff,
        "distance_ulp_diff": float32_ulp_distance(torch_f32_hex, cpp_f32_hex),
        "nsim_ulp_diff": nsim_ulp_distance(torch_f32_hex, cpp_f32_hex),
        "same_path": same_path,
        "torch_path_len": int(torch_path_len),
        "torch_path_sha256": torch_path_sha256,
        "cpp_path_len": int(cpp_path_len),
        "cpp_path_sha256": cpp_path_sha256,
    }


def hash_alignment_path(pairs: Sequence[tuple[int, int]]) -> str:
    """Compute SHA-256 over packed little-endian (uint32, uint32) DTW path pairs."""
    hasher = hashlib.sha256()
    for a, b in pairs:
        if a < 0 or b < 0 or a > 0xFFFFFFFF or b > 0xFFFFFFFF:
            raise ValueError(f"Alignment coordinate out of uint32 range: ({a}, {b})")
        hasher.update(struct.pack("<2I", int(a), int(b)))
    return hasher.hexdigest()


def nextafter_f32(value: float, direction: int) -> float:
    """Step a float32 value by ±1 ULP while staying clamped inside [-1.0, 1.0]."""
    if direction not in (-1, 1):
        raise ValueError(f"direction must be -1 or +1, got {direction!r}")
    f32 = struct.unpack(">f", struct.pack(">f", float(value)))[0]
    if not math.isfinite(f32):
        raise ValueError(f"Expected finite sample, got {value!r}")
    bits = struct.unpack(">I", struct.pack(">f", f32))[0]
    if f32 == 0.0:
        # Step to smallest positive or negative binary32 subnormal (2^-149).
        next_bits = 0x00000001 if direction > 0 else 0x80000001
    elif (f32 > 0.0) == (direction > 0):
        next_bits = bits + 1
    else:
        next_bits = bits - 1
    stepped = struct.unpack(">f", struct.pack(">I", next_bits))[0]
    if stepped > 1.0:
        return 1.0
    if stepped < -1.0:
        return -1.0
    return stepped


def perturb_f32_ulp(samples: Sequence[float], direction: int) -> list[float]:
    """Perturb every float32 sample by ±1 ULP, clamped to [-1.0, 1.0]."""
    return [nextafter_f32(x, direction) for x in samples]


def classify_divergence(
    baseline_cpp: EvalSnapshot,
    baseline_torch: EvalSnapshot,
    probes: Sequence[UlpProbeOutcome],
    *,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> DivergenceClassification:
    """Classify a candidate-vs-C++ discrepancy using DTW path hashes and ±1 ULP probes.

    Returns one of:
      - "within_tolerance": both distances finite and |torch - cpp| <= abs_tol.
      - "same_path_divergence": distances disagree on an identical DTW path (or on an
        agreeing path reached after ±1 ULP perturbation), or non-finite on same path.
      - "dtw_tie_flip": DTW paths differ, all baseline and probe distances are finite,
        at least one ±1 ULP probe achieves same-path agreement with
        |torch - cpp| <= abs_tol on one side's baseline path, and no agreeing
        probe exceeds abs_tol.
      - "unresolved_path_sensitive": DTW paths differ, all probe distances are finite,
        and a path flips under ±1 ULP, or the sides agree, without any one probe
        agreeing on either baseline path (never excused as a tie flip).
      - "path_divergence": DTW paths differ and remain locally stable under ±1 ULP
        perturbations, or any baseline or ±1 ULP probe distance is non-finite on
        disagreeing paths.
    """
    same_path = (
        baseline_cpp.path_sha256 == baseline_torch.path_sha256
        and baseline_cpp.path_len == baseline_torch.path_len
    )
    both_finite = math.isfinite(baseline_cpp.distance) and math.isfinite(baseline_torch.distance)
    abs_diff = abs(baseline_torch.distance - baseline_cpp.distance) if both_finite else math.inf

    if both_finite and abs_diff <= abs_tol:
        return DivergenceClassification(
            classification="within_tolerance",
            abs_diff=abs_diff,
            same_path=same_path,
            cpp_path_flipped_on_1ulp=False,
            cpp_1ulp_matched_torch_path=False,
            torch_1ulp_matched_cpp_path=False,
            agreeing_probe_max_diff=None,
            probes=[],
            torch_path_flipped_on_1ulp=False,
            any_nonfinite_probe=False,
        )

    if not both_finite:
        return DivergenceClassification(
            classification="same_path_divergence" if same_path else "path_divergence",
            abs_diff=abs_diff,
            same_path=same_path,
            cpp_path_flipped_on_1ulp=False,
            cpp_1ulp_matched_torch_path=False,
            torch_1ulp_matched_cpp_path=False,
            agreeing_probe_max_diff=None,
            probes=[],
            torch_path_flipped_on_1ulp=False,
            any_nonfinite_probe=False,
        )

    if same_path:
        return DivergenceClassification(
            classification="same_path_divergence",
            abs_diff=abs_diff,
            same_path=True,
            cpp_path_flipped_on_1ulp=False,
            cpp_1ulp_matched_torch_path=False,
            torch_1ulp_matched_cpp_path=False,
            agreeing_probe_max_diff=None,
            probes=[],
            torch_path_flipped_on_1ulp=False,
            any_nonfinite_probe=False,
        )

    cpp_flipped = False
    torch_flipped = False
    cpp_matched_torch = False
    torch_matched_cpp = False
    agreed_on_baseline_path = False
    any_nonfinite_probe = False
    agreeing_diffs: list[float] = []
    probe_rows: list[dict] = []

    for probe in probes:
        p_cpp = probe.cpp
        p_torch = probe.torch
        p_same_path = (
            p_cpp.path_sha256 == p_torch.path_sha256
            and p_cpp.path_len == p_torch.path_len
        )
        p_both_finite = math.isfinite(p_cpp.distance) and math.isfinite(p_torch.distance)
        if not p_both_finite:
            any_nonfinite_probe = True
        p_abs_diff = abs(p_torch.distance - p_cpp.distance) if p_both_finite else math.inf

        if p_cpp.path_sha256 != baseline_cpp.path_sha256 or p_cpp.path_len != baseline_cpp.path_len:
            cpp_flipped = True
        if p_torch.path_sha256 != baseline_torch.path_sha256 or p_torch.path_len != baseline_torch.path_len:
            torch_flipped = True
        if p_cpp.path_sha256 == baseline_torch.path_sha256 and p_cpp.path_len == baseline_torch.path_len:
            cpp_matched_torch = True
        if p_torch.path_sha256 == baseline_cpp.path_sha256 and p_torch.path_len == baseline_cpp.path_len:
            torch_matched_cpp = True
        if p_same_path:
            agreeing_diffs.append(p_abs_diff)
            if any(
                p_cpp.path_sha256 == base.path_sha256 and p_cpp.path_len == base.path_len
                for base in (baseline_cpp, baseline_torch)
            ):
                agreed_on_baseline_path = True

        probe_rows.append(
            {
                "label": probe.label,
                "cpp_dist": p_cpp.distance,
                "torch_dist": p_torch.distance,
                "abs_diff": p_abs_diff,
                "same_path": p_same_path,
                "both_finite": p_both_finite,
                "cpp_path_len": p_cpp.path_len,
                "cpp_path_sha256": p_cpp.path_sha256[:16],
                "torch_path_len": p_torch.path_len,
                "torch_path_sha256": p_torch.path_sha256[:16],
            }
        )

    agreeing_max = max(agreeing_diffs) if agreeing_diffs else None
    if agreeing_max is not None and (not math.isfinite(agreeing_max) or agreeing_max > abs_tol):
        verdict = "same_path_divergence"
    elif any_nonfinite_probe:
        verdict = "path_divergence"
    elif agreed_on_baseline_path:
        verdict = "dtw_tie_flip"
    elif cpp_flipped or torch_flipped or agreeing_max is not None:
        verdict = "unresolved_path_sensitive"
    else:
        verdict = "path_divergence"

    return DivergenceClassification(
        classification=verdict,
        abs_diff=abs_diff,
        same_path=False,
        cpp_path_flipped_on_1ulp=cpp_flipped,
        cpp_1ulp_matched_torch_path=cpp_matched_torch,
        torch_1ulp_matched_cpp_path=torch_matched_cpp,
        agreeing_probe_max_diff=agreeing_max,
        probes=probe_rows,
        torch_path_flipped_on_1ulp=torch_flipped,
        any_nonfinite_probe=any_nonfinite_probe,
    )


def format_request_line(cmd: str, req_id: str, *fields: str) -> str:
    """Format a tab-delimited IPC request line, rejecting control characters."""
    all_fields = (cmd, req_id, *fields)
    for item in all_fields:
        if any(ch in item for ch in ("\t", "\n", "\r")):
            raise ProtocolError(f"Illegal control character in protocol field: {item!r}")
    return "\t".join(all_fields) + "\n"


def parse_ready_line(
    line: str,
    *,
    expected_target: str = EXPECTED_HWY_TARGET,
    expected_mask: str | None = EXPECTED_HWY_TARGET_MASK,
    expected_commit: str | None = GOOGLE_ZIMTOHRLI_COMMIT,
) -> ReadyInfo:
    """Parse and strictly validate the worker startup READY handshake."""
    stripped = line.rstrip("\r\n")
    parts = stripped.split("\t")
    if len(parts) != 6 or parts[0] != "READY":
        raise ProtocolError(f"Expected 6-field READY handshake, got {line!r}")
    _, target, static_hex, targets_hex, compiler, commit = parts
    if target != expected_target:
        raise ProtocolError(
            f"Unexpected Highway static target: expected {expected_target!r}, got {target!r}"
        )
    if not _HEX_MASK_RE.fullmatch(static_hex) or not _HEX_MASK_RE.fullmatch(targets_hex):
        raise ProtocolError(
            f"Malformed Highway target masks: static={static_hex!r} targets={targets_hex!r}"
        )
    if static_hex != targets_hex:
        raise ProtocolError(
            f"Highway static target {static_hex} != HWY_TARGETS {targets_hex}"
        )
    if expected_mask is not None and static_hex != expected_mask:
        raise ProtocolError(
            f"Unexpected Highway target mask: expected {expected_mask!r}, got {static_hex!r}"
        )
    if not compiler:
        raise ProtocolError("Missing compiler version in READY handshake")
    if expected_commit is not None and commit != expected_commit:
        raise ProtocolError(
            f"Unexpected google/zimtohrli commit: expected {expected_commit!r}, got {commit!r}"
        )
    return ReadyInfo(
        hwy_target=target,
        hwy_static_hex=static_hex,
        hwy_targets_hex=targets_hex,
        compiler_version=compiler,
        google_commit=commit,
    )


def parse_response_line(line: str, expected_req_id: str) -> Response:
    """Parse one worker reply line and verify its echoed request ID."""
    stripped = line.rstrip("\r\n")
    parts = stripped.split("\t")
    if len(parts) < 2:
        raise ProtocolError(f"Malformed worker reply: {line!r}")
    kind, req_id = parts[0], parts[1]
    if req_id != expected_req_id:
        raise ProtocolError(
            f"Request ID desync: expected {expected_req_id!r}, got {req_id!r} in {line!r}"
        )
    if kind in ("PONG", "BYE"):
        if len(parts) != 2:
            raise ProtocolError(f"Unexpected trailing fields in {kind} reply: {line!r}")
        return Response(kind=kind, req_id=req_id)
    if kind == "OK":
        if len(parts) != 7:
            raise ProtocolError(f"Expected 7 fields in OK reply, got {line!r}")
        _, _, f32_hex, f64_hex, path_len_str, path_sha, num_steps_str = parts
        hex_to_float32(f32_hex)
        hex_to_float64(f64_hex)
        if not _SHA256_RE.fullmatch(path_sha):
            raise ProtocolError(f"Invalid path SHA-256 in OK reply: {path_sha!r}")
        try:
            path_len = int(path_len_str)
            num_steps = int(num_steps_str)
        except ValueError as exc:
            raise ProtocolError(f"Non-integer path_len/num_steps in OK reply: {line!r}") from exc
        if path_len < 0 or num_steps < 0:
            raise ProtocolError(f"Negative path_len/num_steps in OK reply: {line!r}")
        return Response(
            kind="OK",
            req_id=req_id,
            dist_f32_hex=f32_hex,
            dist_f64_hex=f64_hex,
            path_len=path_len,
            path_sha256=path_sha,
            num_steps=num_steps,
        )
    if kind == "ERR":
        if len(parts) < 4:
            raise ProtocolError(f"Expected 4 fields in ERR reply, got {line!r}")
        return Response(
            kind="ERR",
            req_id=req_id,
            error_id=parts[2],
            error_message="\t".join(parts[3:]),
        )
    raise ProtocolError(f"Unknown reply kind {kind!r} in {line!r}")


def write_private_text(path: Path, text: str) -> None:
    """Write text to path with owner-only (0o600) permissions where supported."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(path), flags, 0o600)
    try:
        if hasattr(os, "fchmod"):
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = -1
            fh.write(text)
    finally:
        if fd >= 0:
            os.close(fd)


def read_bounded_tail(path: Path | None, max_chars: int = 2000) -> str:
    """Read at most the trailing max_chars bytes from path using seek near EOF."""
    if path is None or max_chars <= 0:
        return ""
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            if size <= 0:
                return ""
            read_len = min(size, max_chars)
            fh.seek(size - read_len, os.SEEK_SET)
            data = fh.read(read_len)
    except FileNotFoundError:
        return ""
    return data.decode("utf-8", errors="replace")[-max_chars:]


def _stat_size(path: Path | None) -> int:
    if path is None:
        return 0
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def _readline_with_timeout(
    stream,
    timeout_s: float,
    *,
    max_line_bytes: int = DEFAULT_MAX_STDOUT_LINE_BYTES,
    stderr_path: Path | None = None,
    max_stderr_bytes: int | None = None,
    hard_stderr_bytes: int | None = None,
    poll_interval_s: float = DEFAULT_STDERR_POLL_INTERVAL_S,
    stderr_grace_s: float = DEFAULT_STDERR_GRACE_S,
) -> str:
    if max_line_bytes < 1:
        raise ValueError(f"max_line_bytes must be >= 1, got {max_line_bytes!r}")
    fd = stream.fileno()
    deadline = time.monotonic() + timeout_s
    buf = bytearray()
    effective_hard = (
        hard_stderr_bytes
        if hard_stderr_bytes is not None
        else (max_stderr_bytes * 2 if max_stderr_bytes is not None else None)
    )
    stderr_soft_exceeded_at: float | None = None

    while True:
        now = time.monotonic()
        if stderr_path is not None and max_stderr_bytes is not None:
            stderr_size = _stat_size(stderr_path)
            if effective_hard is not None and stderr_size >= effective_hard:
                raise WorkerStderrLimitError(
                    f"Worker stderr exceeded hard limit during execution "
                    f"({stderr_size} >= {effective_hard} bytes)"
                )
            if stderr_size >= max_stderr_bytes:
                if stderr_soft_exceeded_at is None:
                    stderr_soft_exceeded_at = now

        remaining = deadline - now
        if remaining <= 0:
            raise WorkerTimeoutError(f"Timed out after {timeout_s:.2f}s waiting for worker line")

        wait_s = remaining
        if stderr_path is not None and max_stderr_bytes is not None and poll_interval_s > 0:
            wait_s = min(remaining, poll_interval_s)

        ready, _, _ = select.select([fd], [], [], wait_s)
        if not ready:
            after = time.monotonic()
            if stderr_path is not None and max_stderr_bytes is not None:
                stderr_size = _stat_size(stderr_path)
                if effective_hard is not None and stderr_size >= effective_hard:
                    raise WorkerStderrLimitError(
                        f"Worker stderr exceeded hard limit during execution "
                        f"({stderr_size} >= {effective_hard} bytes)"
                    )
                if stderr_size >= max_stderr_bytes:
                    if stderr_soft_exceeded_at is None:
                        stderr_soft_exceeded_at = after
                    elif (after - stderr_soft_exceeded_at) >= stderr_grace_s:
                        raise WorkerStderrLimitError(
                            f"Worker stderr exceeded cap during execution "
                            f"({stderr_size} >= {max_stderr_bytes} bytes)"
                        )
            if after >= deadline:
                raise WorkerTimeoutError(f"Timed out after {timeout_s:.2f}s waiting for worker line")
            continue

        ch = os.read(fd, 1)
        if not ch:
            if buf:
                raise ProtocolError(
                    f"Truncated line at unexpected EOF from worker stdout "
                    f"({len(buf)} bytes without trailing newline)"
                )
            raise ProtocolError("Unexpected EOF from worker stdout")
        if ch == b"\n":
            buf.append(ch[0])
            return buf.decode("utf-8", errors="replace")
        if len(buf) >= max_line_bytes:
            raise ProtocolError(f"Worker stdout line exceeded {max_line_bytes} bytes")
        buf.append(ch[0])


def _make_rlimit_preexec(rlimit_as_bytes: int | None):
    if rlimit_as_bytes is None:
        return None
    try:
        import resource
    except ImportError:
        return None
    if not hasattr(resource, "RLIMIT_AS"):
        return None

    def _apply() -> None:
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        target = rlimit_as_bytes
        if hard != resource.RLIM_INFINITY and target > hard:
            target = hard
        resource.setrlimit(resource.RLIMIT_AS, (target, hard))

    return _apply


def build_worker_command(
    worker_bin: Path,
    *,
    rlimit_as_mb: int | None = DEFAULT_RLIMIT_AS_MB,
) -> list[str]:
    cmd = [str(worker_bin)]
    if rlimit_as_mb is not None:
        cmd.extend(["--rlimit-as-mb", str(int(rlimit_as_mb))])
    return cmd


class PersistentPyohrliWorker:
    """Managed persistent C++ worker with SSE2 handshake, RLIMIT_AS, and auto-restart."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        cwd: Path | None = None,
        expected_target: str = EXPECTED_HWY_TARGET,
        expected_mask: str | None = EXPECTED_HWY_TARGET_MASK,
        expected_commit: str | None = GOOGLE_ZIMTOHRLI_COMMIT,
        startup_timeout_s: float = DEFAULT_STARTUP_TIMEOUT_S,
        eval_timeout_s: float = DEFAULT_EVAL_TIMEOUT_S,
        max_stderr_bytes: int = DEFAULT_MAX_STDERR_BYTES,
        max_stdout_line_bytes: int = DEFAULT_MAX_STDOUT_LINE_BYTES,
        rlimit_as_bytes: int | None = None,
    ) -> None:
        self.command = list(command)
        self.cwd = cwd
        self.expected_target = expected_target
        self.expected_mask = expected_mask
        self.expected_commit = expected_commit
        self.startup_timeout_s = startup_timeout_s
        self.eval_timeout_s = eval_timeout_s
        self.max_stderr_bytes = max_stderr_bytes
        self.max_stdout_line_bytes = max_stdout_line_bytes
        self.rlimit_as_bytes = rlimit_as_bytes

        self._proc: subprocess.Popen | None = None
        self._stderr_file = None
        self._stderr_path: Path | None = None
        self._seq = 0
        self.ready_info: ReadyInfo | None = None
        self.eval_count = 0
        self.restart_count = 0
        self.restart_reasons: list[str] = []
        self.unexpected_restart_count = 0
        self.unexpected_restart_reasons: list[str] = []
        self.stderr_bytes_peak = 0

    def __enter__(self) -> "PersistentPyohrliWorker":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def start(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                return
            rc = self._proc.poll()
            self.restart(f"unexpected-exit:rc={rc}", unexpected=True)
            return
        tmp = tempfile.NamedTemporaryFile(
            prefix="pyohrli-worker-stderr-", suffix=".log", delete=False
        )
        self._stderr_file = tmp
        self._stderr_path = Path(tmp.name)
        preexec = _make_rlimit_preexec(self.rlimit_as_bytes)
        try:
            self._proc = subprocess.Popen(
                self.command,
                cwd=str(self.cwd) if self.cwd is not None else None,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_file,
                bufsize=0,
                preexec_fn=preexec,
            )
            line = _readline_with_timeout(
                self._proc.stdout,
                self.startup_timeout_s,
                max_line_bytes=self.max_stdout_line_bytes,
                stderr_path=self._stderr_path,
                max_stderr_bytes=self.max_stderr_bytes,
                hard_stderr_bytes=self.max_stderr_bytes,
            )
            self.ready_info = parse_ready_line(
                line,
                expected_target=self.expected_target,
                expected_mask=self.expected_mask,
                expected_commit=self.expected_commit,
            )
        except BaseException as exc:
            rc = self._proc.poll() if self._proc is not None else None
            stderr_bytes = self._record_stderr_metrics()
            self._cleanup_process(force=True)
            if isinstance(exc, ProtocolError):
                raise type(exc)(f"{exc} (rc={rc}, stderr_bytes={stderr_bytes})") from exc
            raise

    def _cleanup_process(self, *, force: bool) -> None:
        proc = self._proc
        self._proc = None
        try:
            if proc is not None:
                try:
                    if not force and proc.poll() is None and proc.stdin is not None:
                        self._seq += 1
                        req = format_request_line("QUIT", f"q{self._seq}")
                        proc.stdin.write(req.encode("utf-8"))
                        proc.stdin.flush()
                        try:
                            _readline_with_timeout(
                                proc.stdout,
                                2.0,
                                max_line_bytes=self.max_stdout_line_bytes,
                            )
                        except Exception:
                            pass
                except Exception:
                    pass
                finally:
                    for pipe in (proc.stdin, proc.stdout):
                        if pipe is not None:
                            try:
                                pipe.close()
                            except Exception:
                                pass
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            try:
                                proc.kill()
                                proc.wait(timeout=2.0)
                            except Exception:
                                pass
                        except BaseException:
                            try:
                                proc.kill()
                                proc.wait(timeout=2.0)
                            except Exception:
                                pass
                            raise
        finally:
            self._record_stderr_metrics()
            if self._stderr_file is not None:
                try:
                    self._stderr_file.close()
                except Exception:
                    pass
                self._stderr_file = None
            if self._stderr_path is not None:
                try:
                    self._stderr_path.unlink(missing_ok=True)
                except Exception:
                    pass
                self._stderr_path = None

    def _record_stderr_metrics(self) -> int:
        size = _stat_size(self._stderr_path)
        if size > self.stderr_bytes_peak:
            self.stderr_bytes_peak = size
        return size

    def close(self) -> None:
        self._cleanup_process(force=False)

    def restart(self, reason: str, *, unexpected: bool = True) -> None:
        self.restart_count += 1
        self.restart_reasons.append(reason)
        if unexpected:
            self.unexpected_restart_count += 1
            self.unexpected_restart_reasons.append(reason)
        self._cleanup_process(force=True)
        self.start()

    def _next_req_id(self) -> str:
        self._seq += 1
        return f"r{self._seq}"

    def _send_and_receive(self, cmd: str, *fields: str) -> Response:
        if self._proc is None:
            self.start()
        elif self._proc.poll() is not None:
            rc = self._proc.poll()
            self.restart(f"unexpected-exit:rc={rc}", unexpected=True)
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        req_id = self._next_req_id()
        wire = format_request_line(cmd, req_id, *fields)
        try:
            self._proc.stdin.write(wire.encode("utf-8"))
            self._proc.stdin.flush()
            line = _readline_with_timeout(
                self._proc.stdout,
                self.eval_timeout_s,
                max_line_bytes=self.max_stdout_line_bytes,
                stderr_path=self._stderr_path,
                max_stderr_bytes=self.max_stderr_bytes,
            )
            response = parse_response_line(line, req_id)
        except (OSError, WorkerTimeoutError, ProtocolError) as exc:
            self.restart(type(exc).__name__, unexpected=True)
            raise
        except BaseException:
            self._cleanup_process(force=True)
            raise

        stderr_size = self._record_stderr_metrics()
        if response.kind == "ERR":
            tail = read_bounded_tail(self._stderr_path)
            self.restart(f"eval-error:{response.error_id}", unexpected=True)
            raise WorkerEvalError(
                req_id=req_id,
                error_id=response.error_id or "worker:error",
                message=response.error_message or "",
                stderr_tail=tail,
                stderr_bytes=stderr_size,
            )
        if stderr_size >= self.max_stderr_bytes:
            self.restart(f"stderr-cap:{stderr_size}", unexpected=False)
        return response

    def ping(self) -> None:
        resp = self._send_and_receive("PING")
        if resp.kind != "PONG":
            self.restart(f"unexpected-ping-reply:{resp.kind}")
            raise ProtocolError(f"Expected PONG, got {resp.kind}")

    def eval_f32_files(
        self,
        ref_path: Path,
        est_path: Path,
        num_samples: int,
        *,
        est_samples: int | None = None,
        verify_distance: bool = False,
    ) -> CppEvalResult:
        cmd = "VERIFY_DISTANCE" if verify_distance else "EVAL"
        counts = [num_samples] if est_samples is None else [num_samples, est_samples]
        return self._evaluate(cmd, ref_path, est_path, counts)

    def eval_spectra_files(
        self, ref_path: Path, est_path: Path, ref_steps: int, est_steps: int
    ) -> CppEvalResult:
        """Scale, align and compare two supplied [steps, 128] perceptual spectrograms."""
        return self._evaluate("SPECTRA", ref_path, est_path, [ref_steps, est_steps])

    def analyze_f32_files(
        self, ref_path: Path, est_path: Path, num_samples: int, est_samples: int | None = None
    ) -> CppEvalResult:
        """Evaluate, and write each clip's [steps, 128] perceptual spectrogram to PATH.spectrogram."""
        counts = [num_samples] if est_samples is None else [num_samples, est_samples]
        return self._evaluate("ANALYZE", ref_path, est_path, counts)

    def _evaluate(
        self, cmd: str, ref_path: Path, est_path: Path, counts: Sequence[int]
    ) -> CppEvalResult:
        resp = self._send_and_receive(cmd, str(ref_path), str(est_path), *(str(int(n)) for n in counts))
        if (
            resp.kind != "OK"
            or resp.dist_f32_hex is None
            or resp.dist_f64_hex is None
            or resp.path_len is None
            or resp.path_sha256 is None
            or resp.num_steps is None
        ):
            self.restart(f"unexpected-eval-reply:{resp.kind}")
            raise ProtocolError(f"Expected OK reply, got {resp.kind}")
        self.eval_count += 1
        return CppEvalResult(
            req_id=resp.req_id,
            dist_f32_hex=resp.dist_f32_hex,
            dist_f64_hex=resp.dist_f64_hex,
            distance=hex_to_float32(resp.dist_f32_hex),
            path_len=resp.path_len,
            path_sha256=resp.path_sha256,
            num_steps=resp.num_steps,
        )


def check_order_permutation_invariance(
    worker: PersistentPyohrliWorker,
    fresh_eval: Callable[[Path, Path, int], CppEvalResult],
    pairs: Sequence[tuple[str, Path, Path, int]],
) -> dict:
    """Verify bit-exact agreement across fresh, forward persistent, and reverse persistent order."""
    if not pairs:
        raise ValueError("Expected at least one pair for order-permutation invariance check")

    restarts_before = worker.restart_count
    fresh_results: dict[str, CppEvalResult] = {}
    forward_results: dict[str, CppEvalResult] = {}

    for label, ref_path, est_path, n in pairs:
        fresh_results[label] = fresh_eval(ref_path, est_path, n)

    for label, ref_path, est_path, n in pairs:
        res = worker.eval_f32_files(ref_path, est_path, n)
        forward_results[label] = res
        fresh = fresh_results[label]
        if (res.dist_f32_hex, res.path_len, res.path_sha256) != (
            fresh.dist_f32_hex,
            fresh.path_len,
            fresh.path_sha256,
        ):
            witness = {
                "phase": "forward_vs_fresh",
                "label": label,
                "fresh_hex": fresh.dist_f32_hex,
                "forward_hex": res.dist_f32_hex,
                "fresh_path_sha256": fresh.path_sha256,
                "forward_path_sha256": res.path_sha256,
                "abs_diff": abs(res.distance - fresh.distance),
            }
            raise StateLeakageError(
                "Persistent worker differed from fresh process (phase=forward_vs_fresh)",
                witness=witness,
            )

    for label, ref_path, est_path, n in reversed(pairs):
        res = worker.eval_f32_files(ref_path, est_path, n)
        fwd = forward_results[label]
        if (res.dist_f32_hex, res.path_len, res.path_sha256) != (
            fwd.dist_f32_hex,
            fwd.path_len,
            fwd.path_sha256,
        ):
            witness = {
                "phase": "reverse_vs_forward",
                "label": label,
                "forward_hex": fwd.dist_f32_hex,
                "reverse_hex": res.dist_f32_hex,
                "forward_path_sha256": fwd.path_sha256,
                "reverse_path_sha256": res.path_sha256,
                "abs_diff": abs(res.distance - fwd.distance),
            }
            raise StateLeakageError(
                "Order-permutation state leakage detected (phase=reverse_vs_forward)",
                witness=witness,
            )

    if worker.restart_count != restarts_before:
        raise StateLeakageError(
            "Worker restarted during clean order-permutation check",
            witness={"restarts_before": restarts_before, "restarts_after": worker.restart_count},
        )

    return {
        "cases": len(pairs),
        "forward_exact_matches": len(pairs),
        "reverse_exact_matches": len(pairs),
        "max_abs_diff": 0.0,
        "restarts_during_sweep": 0,
    }
