"""Static CUDA invariants, offline all-arch NVRTC sweep, and walk/frontend edge cases.

Part of https://github.com/turian/torchzimtohrli/issues/246.

We verify:
1. Static signed 32-bit index bounds, the 48 KiB shared-memory budget (with an
   arithmetic negative control on CPU and a compiled one that needs NVRTC) and
   filterbank ``gain**2`` float32 underflow margin on CPU without a GPU.
2. Offline NVRTC compilation of both ``frontend.cu`` and ``walk.cu`` with
   production ``--fmad=false`` across every architecture reported by
   ``nvrtcGetSupportedArchs()``, plus SASS disassembly checks of each one (when
   ``cuobjdump`` or ``nvdisasm`` is on PATH) and a ``--fmad=true`` negative
   control.
3. Live CUDA parity for silence and zero-padded waveforms through public
   ``backend="cuda_fused"`` and ``align(..., fused=True)``, a NaN-divergence
   negative control documenting the finite precondition of ``_cuda_walk``,
   extreme rectangular walks at exact ``_MAX_FRAMES`` aspect ratios (corridor
   and monotone fixtures across ``audit=False`` and ``audit=True``), frontend
   lane isolation at warp/launch boundaries with a broken-guard negative
   control, and a FIR subnormal sentinel with an ``--ftz=true`` negative
   control.
"""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

from test_alignment import _prefix, _walk
from torchzimtohrli import _alignment, _cuda_fused, _filterbank, _inputs, _nsim, _resonator
from torchzimtohrli._api import _score
from torchzimtohrli.functional import zimtohrli

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")

_INT32_LIMIT = 2**31
_DEFAULT_SHARED_MEM_BYTES = 48 * 1024


# ---------------------------------------------------------------------------
# 1. Static numerical & index invariants (always runs on CPU CI, zero GPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pair_lanes,samples", [(28, 816_000), (64, 384_000)])
def test_frontend_signed_int32_index_bounds(pair_lanes: int, samples: int):
    # Anchor to the production extent guard and kernel indexing expressions.
    _inputs.check_extent(pair_lanes, samples)
    with pytest.raises(ValueError):
        _inputs.check_extent(pair_lanes + 1, samples)
    with pytest.raises(ValueError):
        _inputs.check_extent(pair_lanes, samples + 1)

    assert "filtered[channel * lanes * samples + index]" in _cuda_fused._FIR
    assert "filtered[lanes * samples + index]" in _cuda_fused._RESONATE

    # Both reference and estimate lanes are packed into one [2 * pair_lanes, samples] tensor.
    packed_lanes = 2 * pair_lanes
    assert 2 * (2 * pair_lanes) * samples < _INT32_LIMIT
    assert packed_lanes * samples + 31 < _INT32_LIMIT

    frames = (samples + _filterbank._BLOCK - 1) // _filterbank._BLOCK
    assert packed_lanes * frames * 128 < _INT32_LIMIT


def test_walk_shared_memory_fits_48kib_with_negative_control():
    assert f"#define MAX_FRAMES {_alignment._MAX_FRAMES}\n" in _alignment._WALK_SOURCE
    assert "__shared__ double ring[3][MAX_FRAMES];" in _alignment._WALK_SOURCE

    def ring_bytes(max_frames: int) -> int:
        return 3 * 8 * max_frames

    assert _alignment._MAX_FRAMES == 1447
    assert ring_bytes(_alignment._MAX_FRAMES) == 34_728
    assert ring_bytes(_alignment._MAX_FRAMES) <= _DEFAULT_SHARED_MEM_BYTES

    # Negative control: 2048 fills 48 KiB exactly; 2049 exceeds default static shared memory.
    assert ring_bytes(2048) == _DEFAULT_SHARED_MEM_BYTES
    assert ring_bytes(2049) > _DEFAULT_SHARED_MEM_BYTES


def test_walk_grid_and_path_signed_int32_index_bounds():
    assert "int slot = 2 * (lane * (rows + cols - 1) + count++);" in _alignment._WALK_SOURCE
    assert _alignment._MAX_GRID_CELLS == 64 * _alignment._CHECKPOINT_FRAMES**2
    assert _alignment._MAX_GRID_CELLS < _INT32_LIMIT
    assert 2 * 64 * (2 * _alignment._MAX_FRAMES - 1) < _INT32_LIMIT

    assert _alignment._fits_walk(64, _alignment._CHECKPOINT_FRAMES, _alignment._CHECKPOINT_FRAMES)
    assert _alignment._fits_walk(1, _alignment._MAX_FRAMES, _alignment._MAX_FRAMES)
    assert not _alignment._fits_walk(65, 2, 2)
    assert not _alignment._fits_walk(1, _alignment._MAX_FRAMES + 1, 2)
    assert not _alignment._fits_walk(1, 2, _alignment._MAX_FRAMES + 1)


def test_filterbank_production_gain_squared_stays_above_float32_tiny():
    coeff = _filterbank._coefficients(torch.device("cpu"))
    gain = coeff.gain
    assert gain.dtype == torch.float32 and gain.shape == (128,)
    assert torch.isfinite(gain).all() and (gain > 0).all()

    gain_sq = gain * gain
    f32_tiny = torch.finfo(torch.float32).tiny
    min_gain_sq = gain_sq.min().item()
    # Production gain**2 stays >25 orders of magnitude above float32 tiny so
    # sqrtf(re*re + im*im) in bank cannot underflow to 0 on production coefficients.
    assert min_gain_sq > f32_tiny * 1e25

    norm = torch.sqrt(gain_sq)
    assert torch.isfinite(norm).all() and (norm > 0).all()
    scale = gain / norm
    assert torch.isfinite(scale).all()
    torch.testing.assert_close(scale, torch.ones_like(scale), atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 2. Offline multi-architecture NVRTC sweep (requires NO GPU)
# ---------------------------------------------------------------------------


def _load_nvrtc_or_skip():
    """Import cuda.bindings.nvrtc and query supported architectures without a GPU."""
    try:
        from cuda.bindings import nvrtc
    except (ImportError, OSError) as exc:
        pytest.skip(f"cuda.bindings.nvrtc unavailable: {exc}")
    try:
        from cuda.pathfinder import DynamicLibNotFoundError
    except (ImportError, OSError):
        missing_errors: tuple[type[BaseException], ...] = (OSError,)
    else:
        missing_errors = (OSError, DynamicLibNotFoundError)
    try:
        archs = _cuda_fused._checked(nvrtc.nvrtcGetSupportedArchs())
    except missing_errors as exc:
        pytest.skip(f"libnvrtc unavailable: {exc}")
    assert len(archs) > 0, "nvrtcGetSupportedArchs() returned no architectures"
    return nvrtc, tuple(int(arch) for arch in archs)


def _nvrtc_compile(
    nvrtc, source: str, filename: bytes, flags: list[bytes], *, cubin: bool
) -> bytes:
    program = _cuda_fused._checked(
        nvrtc.nvrtcCreateProgram(source.encode("utf-8"), filename, 0, [], [])
    )
    try:
        _cuda_fused._compile(nvrtc, program, flags)
        if cubin:
            size = _cuda_fused._checked(nvrtc.nvrtcGetCUBINSize(program))
            buf = bytearray(size)
            _cuda_fused._checked(nvrtc.nvrtcGetCUBIN(program, buf))
            return bytes(buf)
        size = _cuda_fused._checked(nvrtc.nvrtcGetPTXSize(program))
        buf = bytearray(size)
        _cuda_fused._checked(nvrtc.nvrtcGetPTX(program, buf))
        return bytes(buf)
    finally:
        _cuda_fused._checked(nvrtc.nvrtcDestroyProgram(program))


def _has_cubin_api(nvrtc) -> bool:
    return callable(getattr(nvrtc, "nvrtcGetCUBINSize", None)) and callable(
        getattr(nvrtc, "nvrtcGetCUBIN", None)
    )


def _compile_custom_kernel(
    device: torch.device, source: str, filename: bytes, name: str, extra_flags: list[bytes]
):
    from cuda.bindings import nvrtc
    from torch.cuda._utils import _cuda_load_module

    major, minor = torch.cuda.get_device_capability(device)
    use_cubin = _has_cubin_api(nvrtc)
    arch = f"sm_{major}{minor}" if use_cubin else f"compute_{major}{minor}"
    flags = [f"--gpu-architecture={arch}".encode(), *extra_flags]
    binary = _nvrtc_compile(nvrtc, source, filename, flags, cubin=use_cubin)
    with torch.cuda.device(device):
        module = _cuda_load_module(binary, [name])
        return module[name]


def _disassemble_opcodes_by_function(cubin: bytes) -> dict[str, list[str]]:
    """Disassemble a CUBIN with cuobjdump or nvdisasm into per-function SASS mnemonics."""
    cuobjdump = shutil.which("cuobjdump")
    nvdisasm = shutil.which("nvdisasm")
    if cuobjdump is None and nvdisasm is None:
        pytest.skip("neither cuobjdump nor nvdisasm is available on PATH")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kernel.cubin"
        path.write_bytes(cubin)
        if cuobjdump is not None:
            proc = subprocess.run(
                [cuobjdump, "--dump-sass", str(path)],
                check=True,
                capture_output=True,
                text=True,
            )
            return _parse_cuobjdump_sass(proc.stdout)
        assert nvdisasm is not None
        proc = subprocess.run(
            [nvdisasm, str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return _parse_nvdisasm_sass(proc.stdout)


_INST_RE = re.compile(
    r"/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_]*)(?:\.[A-Z0-9_]+)*\b"
)


def _parse_cuobjdump_sass(text: str) -> dict[str, list[str]]:
    funcs: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        header = re.match(r"^\s*Function\s*:\s*(\S+)", line)
        if header:
            current = header.group(1)
            funcs.setdefault(current, [])
            continue
        if current is None:
            continue
        match = _INST_RE.search(line)
        if match:
            funcs[current].append(match.group(1))
    return funcs


def _parse_nvdisasm_sass(text: str) -> dict[str, list[str]]:
    funcs: dict[str, list[str]] = {}
    current: str | None = None
    declared: set[str] = set()
    for line in text.splitlines():
        decl = re.match(r"^\s*\.type\s+(\S+)\s*,\s*@function", line)
        if decl:
            declared.add(decl.group(1))
            continue
        label = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):\s*$", line)
        if label and label.group(1) in declared:
            current = label.group(1)
            funcs.setdefault(current, [])
            continue
        if current is None:
            continue
        match = _INST_RE.search(line)
        if match:
            funcs[current].append(match.group(1))
    return funcs


def test_nvrtc_all_supported_archs_compile_frontend_and_walk():
    nvrtc, archs = _load_nvrtc_or_skip()
    frontend_source = _cuda_fused._FIR + _cuda_fused._RESONATE + _cuda_fused._BANK
    programs = (
        (frontend_source, b"frontend.cu", ("fir", "resonate", "bank")),
        (_alignment._WALK_SOURCE + _alignment._GRID_SOURCE, b"walk.cu", ("walk", "local_grid")),
        (_nsim._SUM_SOURCE + _nsim._REPEAT_SOURCE, b"nsim.cu", ("trailing_sum", "repeat_sum")),
    )
    can_cubin = _has_cubin_api(nvrtc)

    for arch in archs:
        for source, filename, entries in programs:
            # Production PTX path (--gpu-architecture=compute_<arch> --fmad=false).
            ptx = _nvrtc_compile(
                nvrtc,
                source,
                filename,
                [f"--gpu-architecture=compute_{arch}".encode(), b"--fmad=false"],
                cubin=False,
            )
            ptx_text = ptx.partition(b"\0")[0].decode("utf-8", errors="replace")
            assert len(ptx_text) > 0 and ".version" in ptx_text
            for entry in entries:
                assert re.search(rf"\.entry\s+{entry}\b", ptx_text), (
                    f"missing .entry {entry} in {filename!r} PTX for compute_{arch}"
                )

            # Direct CUBIN path (--gpu-architecture=sm_<arch> --fmad=false) when supported.
            if can_cubin:
                cubin = _nvrtc_compile(
                    nvrtc,
                    source,
                    filename,
                    [f"--gpu-architecture=sm_{arch}".encode(), b"--fmad=false"],
                    cubin=True,
                )
                assert cubin.startswith(b"\x7fELF"), (
                    f"expected ELF CUBIN for {filename!r} on sm_{arch}"
                )


def test_sass_disassembly_forbids_unintended_fma_with_negative_control():
    """Check the flags copied here; test_cuda_loader.py pins the ones the product passes."""
    nvrtc, archs = _load_nvrtc_or_skip()
    if not _has_cubin_api(nvrtc):
        pytest.skip("NVRTC CUBIN API unavailable")
    if shutil.which("cuobjdump") is None and shutil.which("nvdisasm") is None:
        pytest.skip("neither cuobjdump nor nvdisasm is available on PATH")

    frontend_source = _cuda_fused._FIR + _cuda_fused._RESONATE + _cuda_fused._BANK

    def opcodes(source, filename, arch, fmad):
        flags = [f"--gpu-architecture=sm_{arch}".encode(), fmad]
        cubin = _nvrtc_compile(nvrtc, source, filename, flags, cubin=True)
        assert cubin.startswith(b"\x7fELF")
        return _disassemble_opcodes_by_function(cubin)

    walk_source = _alignment._WALK_SOURCE + _alignment._GRID_SOURCE
    for arch in archs:
        # Production --fmad=false: zero FFMA in fir and resonate, zero DFMA in walk and local_grid.
        frontend_ops = opcodes(frontend_source, b"frontend.cu", arch, b"--fmad=false")
        for name in ("fir", "resonate", "bank"):
            assert frontend_ops.get(name), f"failed to parse SASS for {name} on sm_{arch}"
        assert "FFMA" not in frontend_ops["fir"], f"sm_{arch}"
        assert "FFMA" not in frontend_ops["resonate"], f"sm_{arch}"
        # bank uses explicit __fmaf_rn, confirming the parser observes real FFMA opcodes.
        assert "FFMA" in frontend_ops["bank"], f"sm_{arch}"
        walk_ops = opcodes(walk_source, b"walk.cu", arch, b"--fmad=false")
        for name in ("walk", "local_grid"):
            assert walk_ops.get(name), f"failed to parse SASS for {name} on sm_{arch}"
            assert "DFMA" not in walk_ops[name], f"{name} on sm_{arch}"

        # Fail-closed negative control: --fmad=true must introduce FFMA in fir/resonate
        # (and DFMA in walk and local_grid) and be caught by the same check.
        fused_ops = opcodes(frontend_source, b"frontend.cu", arch, b"--fmad=true")
        assert "FFMA" in fused_ops["fir"], f"sm_{arch}"
        assert "FFMA" in fused_ops["resonate"], f"sm_{arch}"
        fused_walk = opcodes(walk_source, b"walk.cu", arch, b"--fmad=true")
        assert "DFMA" in fused_walk["walk"], f"sm_{arch}"
        assert "DFMA" in fused_walk["local_grid"], f"sm_{arch}"


def test_nvrtc_rejects_a_walk_ring_beyond_shared_memory():
    """Compiled negative control for the static shared-memory budget, beside the arithmetic one."""
    nvrtc, archs = _load_nvrtc_or_skip()
    if not _has_cubin_api(nvrtc):
        pytest.skip("NVRTC CUBIN API unavailable")
    define = f"#define MAX_FRAMES {_alignment._MAX_FRAMES}\n"
    assert _alignment._WALK_SOURCE.count(define) == 1

    def compile_walk(frames, arch):
        source = _alignment._WALK_SOURCE.replace(define, f"#define MAX_FRAMES {frames}\n")
        flags = [f"--gpu-architecture=sm_{arch}".encode(), b"--fmad=false"]
        return _nvrtc_compile(nvrtc, source, b"walk.cu", flags, cubin=True)

    # Three binary64 diagonals: 2048 frames fill 48 KiB exactly, 2049 exceed it.
    for arch in archs:
        assert compile_walk(2048, arch).startswith(b"\x7fELF"), f"sm_{arch}"
        with pytest.raises(RuntimeError, match="NVRTC returned"):
            compile_walk(2049, arch)


# ---------------------------------------------------------------------------
# 3. Live CUDA silence/zero-padding, NaN negative control, rectangular walks,
#    frontend lane isolation, and FIR subnormal sentinel
# ---------------------------------------------------------------------------


def _deterministic_audio(batch: int, samples: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(samples, dtype=torch.float32) / 48_000.0
    tones = (
        0.35 * torch.sin(2.0 * torch.pi * 440.0 * t)
        + 0.25 * torch.sin(2.0 * torch.pi * 1_760.0 * t)
    )
    noise = 0.2 * (torch.rand((batch, 1, samples), generator=g) - 0.5)
    return (tones[None, None, :] + noise).clamp(-0.95, 0.95).contiguous()


def _silence_and_padding_cases():
    # (target_cpu [B, 1, T], preds_cpu [B, 1, T])
    # The two all-zero cases are the only ones here that exercise walk ties.
    zeros_4096 = torch.zeros((2, 1, 4096), dtype=torch.float32)
    zeros_4513 = torch.zeros((2, 1, 4513), dtype=torch.float32)

    half = 2257
    ref_core = _deterministic_audio(2, half, seed=301)
    est_core = _deterministic_audio(2, half, seed=302)
    pad = torch.zeros_like(ref_core)
    # Lane 0 trailing zero-padding, lane 1 leading zero-padding (both 2x original length = 4514).
    ref_padded = torch.cat(
        (
            torch.cat((ref_core[:1], pad[:1]), dim=-1),
            torch.cat((pad[1:], ref_core[1:]), dim=-1),
        ),
        dim=0,
    )
    est_padded = torch.cat(
        (
            torch.cat((est_core[:1], pad[:1]), dim=-1),
            torch.cat((pad[1:], est_core[1:]), dim=-1),
        ),
        dim=0,
    )

    audio_4513 = _deterministic_audio(2, 4513, seed=303)
    return [
        pytest.param(zeros_4096, zeros_4096.clone(), id="all-zero-4096"),
        pytest.param(zeros_4513, zeros_4513.clone(), id="all-zero-4513"),
        pytest.param(ref_padded, est_padded, id="real-audio-zero-padded-2x"),
        pytest.param(zeros_4513, audio_4513, id="reference-silent-only"),
        pytest.param(audio_4513, zeros_4513, id="estimate-silent-only"),
    ]


@cuda
@torch.no_grad()
@pytest.mark.parametrize("target_cpu,preds_cpu", _silence_and_padding_cases())
def test_silence_and_zero_padding_fused_walk_parity(
    target_cpu: torch.Tensor, preds_cpu: torch.Tensor, monkeypatch
):
    target_cuda = target_cpu.cuda()
    preds_cuda = preds_cpu.cuda()

    # Verify the public backend="cuda_fused" path runs both fused kernels without fallback.
    seen = {"frontend": 0, "walk": 0}
    orig_frontend = _cuda_fused.frontend
    orig_walk = _alignment._cuda_walk

    def spy_frontend(*args, **kwargs):
        seen["frontend"] += 1
        return orig_frontend(*args, **kwargs)

    def spy_walk(*args, **kwargs):
        seen["walk"] += 1
        return orig_walk(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_cuda_fused, "frontend", spy_frontend)
        patch.setattr(_alignment, "_cuda_walk", spy_walk)
        public_fused = zimtohrli(preds_cuda, target_cuda, backend="cuda_fused")
    assert seen == {"frontend": 1, "walk": 1}
    assert torch.isfinite(public_fused).all()

    public_torch_cuda = zimtohrli(preds_cuda, target_cuda, backend="torch")
    public_torch_cpu = zimtohrli(preds_cpu, target_cpu, backend="torch")
    torch.testing.assert_close(public_fused.cpu(), public_torch_cuda.cpu(), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(public_fused.cpu(), public_torch_cpu, atol=1e-6, rtol=1e-5)

    # Inspect intermediate fused spectrograms, interior deltas, align(..., fused=True),
    # and _cuda_walk(..., audit=True) against _rolling / CPU.
    _, diag_fused = _score(target_cuda, preds_cuda, backend="cuda_fused", diagnostics=True)
    assert diag_fused is not None
    scaled_ref = diag_fused.scaled_reference
    scaled_est = diag_fused.scaled_estimate
    lanes, frames, _ = scaled_ref.shape

    trace_cuda = _alignment.alignment_trace(scaled_ref, scaled_est)
    trace_cpu = _alignment.alignment_trace(scaled_ref.cpu(), scaled_est.cpu())
    assert torch.isfinite(trace_cuda.deltas[:, 1:, 1:]).all()
    assert torch.isfinite(trace_cpu.deltas[:, 1:, 1:]).all()

    grid = scaled_ref.new_empty((lanes, frames, frames), dtype=torch.float64)
    _alignment._delta_pass(scaled_ref, scaled_est, once=True, grid=grid)
    assert torch.isfinite(grid[:, 1:, 1:]).all()

    fused_paths, fused_lengths = _alignment.align(scaled_ref, scaled_est, fused=True)
    rolling_paths, rolling_lengths = _alignment.align(scaled_ref, scaled_est, fused=False)
    walk_paths, walk_lengths, walk_costs = _alignment._cuda_walk(grid, audit=True)
    assert walk_costs is not None

    # Bitwise parity between public fused diagnostics, align(..., fused=True),
    # _cuda_walk(..., audit=True), and _rolling.
    assert torch.equal(diag_fused.paths, fused_paths)
    assert torch.equal(diag_fused.lengths, fused_lengths)
    assert torch.equal(fused_paths, rolling_paths)
    assert torch.equal(fused_lengths, rolling_lengths)
    assert torch.equal(walk_paths, trace_cuda.paths)
    assert torch.equal(walk_lengths, trace_cuda.lengths)
    assert torch.equal(walk_costs, trace_cuda.costs)
    assert torch.equal(walk_costs.view(torch.int64), trace_cuda.costs.view(torch.int64))

    # Bitwise parity of _cuda_walk against CPU _rolling on the exact CPU delta grid,
    # plus path/length agreement with CPU alignment_trace.
    cpu_grid_paths, cpu_grid_lengths, cpu_grid_costs = _alignment._cuda_walk(
        trace_cpu.deltas.cuda(), audit=True
    )
    assert cpu_grid_costs is not None
    assert torch.equal(cpu_grid_paths.cpu(), trace_cpu.paths)
    assert torch.equal(cpu_grid_lengths.cpu(), trace_cpu.lengths)
    assert torch.equal(cpu_grid_costs.cpu(), trace_cpu.costs)
    assert torch.equal(
        cpu_grid_costs.cpu().view(torch.int64), trace_cpu.costs.view(torch.int64)
    )
    assert torch.equal(fused_paths.cpu(), trace_cpu.paths)
    assert torch.equal(fused_lengths.cpu(), trace_cpu.lengths)


@cuda
@torch.no_grad()
def test_cuda_walk_nan_divergence_characterization():
    # Characterizes behaviour outside the walk's finite-input contract, raised in
    # https://github.com/turian/torchzimtohrli/issues/275. It is not a requirement.
    # Document the finite interior-delta precondition of _cuda_walk: on a (1, 2, 2)
    # zero grid with local[0, 1, 1] = NaN, _cuda_walk takes (0, 0) -> (1, 0) because
    # `diag <= down && diag <= right` is false while `down <= right` (DBL_MAX <= DBL_MAX)
    # is true, whereas _rolling's NaN-propagating comparisons keep down_only=False and
    # right_only=False and take the diagonal (0, 0) -> (1, 1).
    local = torch.zeros((1, 2, 2), dtype=torch.float64, device="cuda")
    local[0, 1, 1] = float("nan")
    cuda_paths, cuda_lengths, cuda_costs = _alignment._cuda_walk(local, audit=True)
    assert cuda_costs is not None

    ref = torch.tensor([[[0.0], [float("nan")]]], dtype=torch.float32)
    est = torch.zeros((1, 2, 1), dtype=torch.float32)
    rolling_trace = _alignment.alignment_trace(ref, est)
    assert torch.isnan(rolling_trace.deltas[0, 1, 1])

    assert torch.isnan(cuda_costs[0, 1, 1])
    assert torch.isnan(rolling_trace.costs[0, 1, 1])
    assert cuda_lengths.tolist() == [2]
    assert rolling_trace.lengths.tolist() == [2]
    assert cuda_paths.cpu()[0, :2].tolist() == [[0, 0], [1, 0]]
    assert rolling_trace.paths[0, :2].tolist() == [[0, 0], [1, 1]]
    assert not torch.equal(cuda_paths.cpu(), rolling_trace.paths)


@cuda
@torch.no_grad()
@pytest.mark.parametrize(
    "rows,cols",
    [(3, _alignment._MAX_FRAMES), (_alignment._MAX_FRAMES, 3)],
    ids=["wide-3x1447", "tall-1447x3"],
)
def test_cuda_walk_extreme_rectangular_corridor_oracle(rows: int, cols: int):
    long_dim = max(rows, cols)
    assert long_dim == _alignment._MAX_FRAMES == 1447

    local = torch.ones((3, rows, cols), dtype=torch.float64)
    if cols == long_dim:
        # Horizontal zero-cost corridor along interior row 1 in lanes 0 and 1.
        local[0:2, 1, :] = 0.0
        expected_corridor = [[0, 0]] + [[1, j] for j in range(1, long_dim)]
    else:
        # Vertical zero-cost corridor along interior column 1 in lanes 0 and 1.
        local[0:2, :, 1] = 0.0
        expected_corridor = [[0, 0]] + [[i, 1] for i in range(1, long_dim)]
    local[2].zero_()
    expected_zero = [[0, 0], [1, 1], [2, 2]]

    local_cuda = local.cuda()
    paths_no_audit, lengths_no_audit, no_audit = _alignment._cuda_walk(local_cuda, audit=False)
    assert no_audit is None
    paths_audit, lengths_audit, costs_audit = _alignment._cuda_walk(local_cuda, audit=True)
    assert costs_audit is not None

    assert torch.equal(paths_no_audit, paths_audit)
    assert torch.equal(lengths_no_audit, lengths_audit)

    paths_cpu, lengths_cpu, costs_cpu = paths_audit.cpu(), lengths_audit.cpu(), costs_audit.cpu()
    assert lengths_cpu.tolist() == [long_dim, long_dim, 3]
    for lane in (0, 1):
        assert paths_cpu[lane, :long_dim].tolist() == expected_corridor
        assert not paths_cpu[lane, long_dim:].any()
    assert paths_cpu[2, :3].tolist() == expected_zero
    assert not paths_cpu[2, 3:].any()

    for lane in range(3):
        expected_costs = _prefix(local[lane].tolist())
        expected_costs_tensor = torch.tensor(expected_costs, dtype=torch.float64)
        assert torch.equal(costs_cpu[lane], expected_costs_tensor)
        assert torch.equal(
            costs_cpu[lane].view(torch.int64), expected_costs_tensor.view(torch.int64)
        )
        assert _walk(expected_costs) == paths_cpu[lane, : lengths_cpu[lane].item()].tolist()


@cuda
@torch.no_grad()
@pytest.mark.parametrize(
    "rows,cols",
    [(3, _alignment._MAX_FRAMES), (_alignment._MAX_FRAMES, 3)],
    ids=["wide-3x1447", "tall-1447x3"],
)
def test_cuda_walk_extreme_rectangular_monotone_and_mixed(rows: int, cols: int):
    lanes = 3
    long_dim = max(rows, cols)
    assert long_dim == _alignment._MAX_FRAMES == 1447

    # Fill unused borders with NaN to confirm _cuda_walk never reads borders.
    local = torch.full((lanes, rows, cols), float("nan"), dtype=torch.float64)
    local[:, 1:, 1:] = 0.0

    # Lane 0: all-zero interior -> minimal diagonal path [[0, 0], [1, 1], [2, 2]] (length 3).
    # Lane 1: monotone positive costs along inner track + large outer penalty -> length 1447.
    # Lane 2: random positive costs with a mid-grid barrier flip -> intermediate length.
    g = torch.Generator().manual_seed(246)
    monotone = torch.linspace(1e-4, 1e-3, long_dim - 1, dtype=torch.float64)
    mid = long_dim // 2
    noise_inner = 1e-3 * (1.0 + torch.rand(long_dim - 1, generator=g, dtype=torch.float64))
    noise_outer = 1e-3 * (1.0 + torch.rand(long_dim - 1, generator=g, dtype=torch.float64))

    if cols == long_dim:
        local[1, 1, 1:] = monotone
        local[1, 2, 1:] = 100.0
        local[2, 1, 1 : mid + 1] = noise_inner[:mid]
        local[2, 2, 1 : mid + 1] = 50.0
        local[2, 1, mid + 1 :] = 50.0
        local[2, 2, mid + 1 :] = noise_outer[mid:]
    else:
        local[1, 1:, 1] = monotone
        local[1, 1:, 2] = 100.0
        local[2, 1 : mid + 1, 1] = noise_inner[:mid]
        local[2, 1 : mid + 1, 2] = 50.0
        local[2, mid + 1 :, 1] = 50.0
        local[2, mid + 1 :, 2] = noise_outer[mid:]

    paths, lengths, costs = _alignment._cuda_walk(local.cuda(), audit=True)
    assert costs is not None
    paths_cpu, lengths_cpu, costs_cpu = paths.cpu(), lengths.cpu(), costs.cpu()

    assert lengths_cpu[0].item() == 3
    assert lengths_cpu[1].item() == _alignment._MAX_FRAMES
    assert 3 < lengths_cpu[2].item() < _alignment._MAX_FRAMES

    for lane in range(lanes):
        expected_costs = _prefix(local[lane].tolist())
        expected_costs_tensor = torch.tensor(expected_costs, dtype=torch.float64)
        assert torch.equal(costs_cpu[lane], expected_costs_tensor)
        assert torch.equal(
            costs_cpu[lane].view(torch.int64), expected_costs_tensor.view(torch.int64)
        )
        expected_path = _walk(expected_costs)
        assert lengths_cpu[lane].item() == len(expected_path)
        assert paths_cpu[lane, : len(expected_path)].tolist() == expected_path
        assert not paths_cpu[lane, len(expected_path) :].any()


@cuda
@torch.no_grad()
@pytest.mark.parametrize("lanes", [30, 32, 34, 56, 64, 66, 128])
def test_frontend_lane_isolation_at_warp_and_launch_boundaries(lanes: int):
    samples = 4097
    device = torch.device("cuda", torch.cuda.current_device())
    pcm = torch.zeros((lanes, samples), dtype=torch.float32, device=device)

    # Alternate silent even lanes with distinct signed impulses at t=0 and t=4096 in odd lanes.
    for lane in range(1, lanes, 2):
        sign = 1.0 if ((lane // 2) % 2 == 0) else -1.0
        pcm[lane, 0] = sign * (0.25 + 0.5 * ((lane + 1) / lanes))
        pcm[lane, samples - 1] = -sign * (0.2 + 0.6 * ((lane + 1) / lanes))

    drive, energy = _cuda_fused.frontend(pcm)
    zero_drive = torch.zeros(samples, dtype=torch.float32, device=device)
    zero_energy = torch.zeros_like(energy[0])
    zero_lane = torch.zeros(samples, dtype=torch.float32, device=device)

    for lane in range(lanes):
        if lane % 2 == 0:
            assert torch.equal(drive[lane], zero_drive)
            assert torch.equal(energy[lane], zero_energy)
        else:
            assert drive[lane].abs().amax() > 0 and energy[lane].amax() > 0

        isolated_pcm = torch.stack((pcm[lane], zero_lane), dim=0).contiguous()
        iso_drive, iso_energy = _cuda_fused.frontend(isolated_pcm)
        assert torch.equal(drive[lane].view(torch.int32), iso_drive[0].view(torch.int32))
        assert torch.equal(energy[lane].view(torch.int32), iso_energy[0].view(torch.int32))


@cuda
@torch.no_grad()
def test_frontend_fir_boundary_guard_negative_control():
    samples = 4097
    lanes = 2
    device = torch.device("cuda", torch.cuda.current_device())

    # Lane 0 is silent; lane 1 has a t=0 impulse right after lane 0's tail in flat memory.
    pcm = torch.zeros((lanes, samples), dtype=torch.float32, device=device)
    pcm[1, 0] = 1.0
    taps = pcm.new_tensor((_resonator._RESONATOR, _resonator._LINEAR))

    # Production fir keeps lane 0 identically zero.
    prod_fir, _, _ = _cuda_fused._kernels(device)
    prod_filtered = pcm.new_full((2, lanes, samples), float("nan"))
    prod_fir(
        grid=((pcm.numel() + 127) // 128, 1, 1),
        block=(128, 1, 1),
        args=[pcm, taps, prod_filtered, samples, lanes],
    )
    assert torch.equal(prod_filtered[:, 0, :], torch.zeros((2, samples), device=device))

    # Mutated fir replacing per-lane `t + j < samples` with global `index + j < lanes * samples`
    # must leak lane 1's t=0 impulse into lane 0's tail.
    assert "t + j < samples" in _cuda_fused._FIR
    mutated_source = _cuda_fused._FIR.replace(
        "t + j < samples", "index + j < lanes * samples", 1
    )
    assert mutated_source != _cuda_fused._FIR

    mutated_fir = _compile_custom_kernel(
        device,
        mutated_source,
        b"fir_mutated.cu",
        "fir",
        [b"--fmad=false"],
    )
    mutated_filtered = pcm.new_full((2, lanes, samples), float("nan"))
    mutated_fir(
        grid=((pcm.numel() + 127) // 128, 1, 1),
        block=(128, 1, 1),
        args=[pcm, taps, mutated_filtered, samples, lanes],
    )
    assert mutated_filtered[:, 0, samples - 31 :].abs().amax().item() > 0.0


@cuda
@torch.no_grad()
def test_fir_subnormal_sentinel_with_ftz_negative_control():
    device = torch.device("cuda", torch.cuda.current_device())

    pcm = torch.full((1, 1), 2.0**-126, dtype=torch.float32, device=device)
    taps = torch.zeros((2, 32), dtype=torch.float32, device=device)
    taps[:, 0] = 0.5

    # Production fir preserves subnormal 2^-127 (0x00400000).
    prod_fir, _, _ = _cuda_fused._kernels(device)
    out = torch.full((2, 1, 1), float("nan"), device=device)
    prod_fir(grid=(1, 1, 1), block=(128, 1, 1), args=[pcm, taps, out, 1, 1])
    assert out[0, 0, 0].view(torch.int32).item() == 0x00400000
    assert out[1, 0, 0].view(torch.int32).item() == 0x00400000

    # Negative control: --ftz=true flushes the subnormal product to 0x00000000 and is caught.
    ftz_fir = _compile_custom_kernel(
        device,
        _cuda_fused._FIR,
        b"fir_ftz.cu",
        "fir",
        [b"--fmad=false", b"--ftz=true"],
    )
    out_ftz = torch.full((2, 1, 1), float("nan"), device=device)
    ftz_fir(grid=(1, 1, 1), block=(128, 1, 1), args=[pcm, taps, out_ftz, 1, 1])
    assert out_ftz[0, 0, 0].view(torch.int32).item() == 0x00000000
    assert out_ftz[1, 0, 0].view(torch.int32).item() == 0x00000000
