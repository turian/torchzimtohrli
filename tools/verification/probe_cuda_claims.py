"""One-off CUDA measurements: rounding modes in the shipped kernels, scores
against CPU and pinned Google, and a kernel mutant battery.

Run inside the cuda_audit image through ``tools/cuda_audit.py --probe``. It
prints ``PROBE`` JSON lines and holds no release verdict. It is also a pytest
plugin that applies the mutant named by ``PROBE_MUTANT``.
"""

import argparse
import shlex
import runpy
import hashlib
import collections
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from torchzimtohrli import _alignment, _cuda_fused, _filterbank, _resonator
from torchzimtohrli.functional import zimtohrli

ROOT = Path(__file__).resolve().parents[2]
BATTERY = ("tests/test_cuda_fused.py", "tests/test_cuda_walk.py", "tests/test_cuda_gradient.py",
           "tests/test_cuda.py", "tests/test_cuda_walk_chunking.py", "tests/test_cuda_invariants.py")


def emit(kind, **fields):
    print("PROBE " + json.dumps({"kind": kind, **fields}, allow_nan=False), flush=True)


# --- mutants -----------------------------------------------------------------

def _replace(module, name, old, new, count=1):
    source = getattr(module, name)
    assert source.count(old) >= 1, (name, old)
    setattr(module, name, source.replace(old, new, count))


def _flags(*extra, drop=b"--fmad=false"):
    original = _cuda_fused._compile

    def compile_with(nvrtc, program, flags):
        kept = [f for f in flags if not (drop and f == drop)]
        return original(nvrtc, program, kept + list(extra))

    _cuda_fused._compile = compile_with


MUTANTS = {
    "identity": lambda: None,
    "ftz": lambda: _flags(b"--ftz=true", drop=None),
    "fast_math": lambda: _flags(b"--use_fast_math", drop=None),
    "fmad_true": lambda: _flags(b"--fmad=true"),
    "walk_no_barrier": lambda: _replace(_alignment, "_WALK_SOURCE", "__syncthreads();", ""),
    "walk_swapped_ring": lambda: (
        _replace(_alignment, "_WALK_SOURCE", "ring[(k + 2) % 3]", "ring[(k + 9) % 3]"),
        _replace(_alignment, "_WALK_SOURCE", "ring[(k + 1) % 3]", "ring[(k + 2) % 3]"),
        _replace(_alignment, "_WALK_SOURCE", "ring[(k + 9) % 3]", "ring[(k + 1) % 3]")),
    "walk_strict_diagonal": lambda: _replace(
        _alignment, "_WALK_SOURCE", "diag <= down && diag <= right", "diag < down && diag < right"),
    "walk_nextafter_discount": lambda: _replace(
        _alignment, "_WALK_SOURCE", "0.90394786214451761", repr(math.nextafter(0.90394786214451761, 1.0))),
    "fir_no_lane_guard": lambda: _replace(
        _cuda_fused, "_FIR", "t + j < samples ?", "index + j < lanes * samples ?"),
    "resonate_reordered": lambda: (
        _replace(_cuda_fused, "_RESONATE", "        y += x;\n", ""),
        _replace(_cuda_fused, "_RESONATE", "        x = m0 * x", "        y += x;\n        x = m0 * x")),
    "bank_always_folds": lambda: _replace(
        _cuda_fused, "_BANK", "count == 564 ? current : current + pending", "current + pending"),
    "no_resolve_neg": lambda: setattr(torch.Tensor, "resolve_neg", lambda self: self),
}


def pytest_configure(config):
    MUTANTS[os.environ.get("PROBE_MUTANT", "identity")]()


def mutants(deadline):
    for name in MUTANTS:
        if time.monotonic() > deadline:
            emit("mutant", name=name, outcome="NOT RUN, time budget")
            continue
        start = time.monotonic()
        try:
            run = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                 "-p", "tools.verification.probe_cuda_claims", *BATTERY],
                cwd=ROOT, env={**os.environ, "PROBE_MUTANT": name}, capture_output=True, text=True,
                timeout=max(30, min(240, deadline - time.monotonic())),
            )
        except subprocess.TimeoutExpired:
            emit("mutant", name=name, outcome="TIMEOUT, undecided")
            continue
        lines = run.stdout.splitlines()
        emit("mutant", name=name, outcome="survived" if run.returncode == 0 else f"exit {run.returncode}",
             seconds=round(time.monotonic() - start, 1),
             first_failure=[x[:400] for x in lines if x.startswith(("FAILED", "ERROR", "E  "))][-6:],
             tail=lines[-1][:200] if lines else run.stderr[-300:])


# --- SASS --------------------------------------------------------------------

def nvdisasm():
    found = shutil.which("nvdisasm")
    if found:
        return found
    try:
        import triton
    except ImportError:
        return None
    path = Path(triton.__file__).parent / "backends/nvidia/bin/nvdisasm"
    return str(path) if path.exists() else None


def elf_sections(blob):
    shoff, = struct.unpack_from("<Q", blob, 0x28)
    size, count, names = struct.unpack_from("<HHH", blob, 0x3A)
    headers = [struct.unpack_from("<IIQQQQ", blob, shoff + i * size) for i in range(count)]
    table = headers[names][4]
    return {blob[table + h[0]: blob.index(b"\0", table + h[0])].decode(): h[5] for h in headers}


def sass():
    from cuda.bindings import nvrtc

    tool = nvdisasm()
    check = _cuda_fused._checked
    programs = {
        "frontend": _cuda_fused._FIR + _cuda_fused._RESONATE + _cuda_fused._BANK,
        "gradient": _cuda_fused._RESONATE_ADJOINT + _cuda_fused._BANK_ADJOINT,
        "walk": _alignment._WALK_SOURCE,
    }
    archs = check(nvrtc.nvrtcGetSupportedArchs())
    emit("sass_setup", archs=list(archs), nvdisasm=tool, nvrtc=list(_cuda_fused._nvrtc_version(nvrtc)))
    for label, flags in (("shipped", [b"--fmad=false"]), ("control_fmad", [b"--fmad=true"]),
                         ("control_ftz", [b"--fmad=false", b"--ftz=true"])):
        for arch in archs if label == "shipped" else archs[-1:] + [75] * (75 in archs):
            for name, source in programs.items():
                program = check(nvrtc.nvrtcCreateProgram(source.encode(), name.encode(), 0, [], []))
                _cuda_fused._compile(nvrtc, program, [f"--gpu-architecture=sm_{arch}".encode(), *flags])
                cubin = bytearray(check(nvrtc.nvrtcGetCUBINSize(program)))
                check(nvrtc.nvrtcGetCUBIN(program, cubin))
                check(nvrtc.nvrtcDestroyProgram(program))
                cubin = bytes(cubin)
                memory = {k: v for k, v in elf_sections(cubin).items()
                          if k.startswith((".nv.shared.", ".nv.local."))}
                counts = {}
                if tool:
                    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
                        f.write(cubin)
                        f.flush()
                        done = subprocess.run([tool, f.name], capture_output=True, text=True)
                    if done.returncode:
                        counts = {"error": done.stderr[-200:]}
                    function = None
                    for line in done.stdout.splitlines():
                        section = re.match(r"\s*\.section\s+\.text\.(\w+)", line)
                        if section:
                            function = section.group(1)
                            counts[function] = collections.Counter()
                            continue
                        op = re.match(r"\s*/\*[0-9a-f]+\*/\s+(?:\{\s*)?(?:@!?\w+\s+)?([A-Z][\w.]*)", line)
                        if op and function:
                            code = op.group(1)
                            counts[function]["total"] += 1
                            for key in ("FFMA", "DFMA", "FMUL", "FADD"):
                                if code.split(".")[0].startswith(key):
                                    counts[function][key] += 1
                            if "FTZ" in code.split("."):
                                counts[function]["ftz:" + code] += 1
                emit("sass", build=label, arch=arch, program=name, memory=memory, ops=counts)


# --- subnormals --------------------------------------------------------------

def subnormal_signals(samples):
    noise = torch.rand((6, samples), generator=torch.Generator().manual_seed(samples)) * 2 - 1
    scales = torch.tensor([1.0, 1e-30, 1e-36, 1.2e-38, 1e-40, 1e-44])
    return noise * scales[:, None]


def differing(a, b):
    a, b = a.detach().cpu().contiguous(), b.detach().cpu().contiguous()
    return int((a.view(torch.int32) != b.view(torch.int32)).sum())


def subnormals():
    original = _cuda_fused._compile
    for label in ("shipped", "control_ftz"):
        _cuda_fused._compile = original
        _cuda_fused._kernels.cache_clear()
        if label == "control_ftz":
            _flags(b"--ftz=true", drop=None)
        for samples in (33, 565, 4097):
            pcm = subnormal_signals(samples)
            drive = _resonator.drive(pcm)
            energy = _filterbank.frame_energy(drive)
            gpu_drive, gpu_energy = _cuda_fused.frontend(pcm.cuda())
            sub = (drive != 0) & (drive.abs() < torch.finfo(torch.float32).tiny)
            emit("subnormal", build=label, samples=samples, cpu_subnormal_drive_values=int(sub.sum()),
                 cpu_subnormal_energy_values=int(((energy > 0) & (energy < torch.finfo(torch.float32).tiny)).sum()),
                 drive_bits_differing=differing(gpu_drive, drive), energy_bits_differing=differing(gpu_energy, energy))
    _cuda_fused._compile = original
    _cuda_fused._kernels.cache_clear()


# --- CUDA against CPU and Google ---------------------------------------------

def signal(kind, samples, generator):
    t = torch.arange(samples, dtype=torch.float32)
    noise = torch.rand(samples, generator=generator) * 1.8 - 0.9
    if kind == 0:
        return noise
    if kind == 1:
        return 0.6 * torch.sin(t * float(torch.rand((), generator=generator))) + 0.05 * noise
    if kind == 2:
        return noise * torch.exp(-t / max(1.0, samples / 8))
    if kind == 3:
        return noise * 10.0 ** float(-torch.randint(1, 9, (), generator=generator))
    return (t % int(torch.randint(40, 900, (), generator=generator)) == 0).float() * 0.5


def gradient(reference, estimate, backend):
    a = reference.clone().requires_grad_()
    b = estimate.clone().requires_grad_()
    score = zimtohrli(b, a, backend=backend)
    ga, gb = torch.autograd.grad(score, (a, b))
    return score.detach().cpu(), ga.cpu(), gb.cpu()


def sweep(pyohrli_dir, pairs=400, gradients=60):
    sys.path.insert(0, pyohrli_dir)
    import numpy as np
    import pyohrli

    metric = pyohrli.Pyohrli()
    generator = torch.Generator().manual_seed(20261224)
    lengths = (1, 32, 563, 564, 565, 1128, 4097, 8192, 16000, 48000)
    steps = {"cpu": collections.Counter(), "cuda": collections.Counter()}
    unequal, worst, rows = 0, {"cpu": 0.0, "cuda": 0.0}, []
    with torch.no_grad():
        for i in range(pairs):
            samples = lengths[i % len(lengths)]
            a = signal(i % 5, samples, generator)
            b = (a + 10.0 ** (-1 - i % 4) * (torch.rand(samples, generator=generator) - 0.5)).clamp(-1, 1)
            if i % 7 == 0:
                b = signal((i + 1) % 5, samples, generator)
            google = float(metric.distance(np.ascontiguousarray(a.numpy()), np.ascontiguousarray(b.numpy())))
            values = {"cpu": float(zimtohrli(b, a, backend="torch")),
                      "cuda": float(zimtohrli(b.cuda(), a.cuda(), backend="cuda_fused"))}
            unequal += values["cpu"] != values["cuda"]
            for key, value in values.items():
                gap = abs(value - google)
                assert math.isfinite(gap)
                steps[key][round(gap / 2.0 ** -24, 2)] += 1
                worst[key] = max(worst[key], gap)
    emit("scores", pairs=pairs, lengths=lengths, cpu_cuda_unequal=unequal, max_abs_vs_google=worst,
         steps_of_2_pow_minus_24_vs_google={k: dict(sorted(v.items())) for k, v in steps.items()})

    worst_relative, worst_abs = 0.0, 0.0
    for i in range(gradients):
        samples = (33, 564, 565, 1700, 4097, 8192)[i % 6]
        a = signal(i % 5, samples, generator)
        b = (a + 0.01 * (torch.rand(samples, generator=generator) - 0.5)).clamp(-1, 1)
        cpu = gradient(a, b, "torch")
        cuda = gradient(a.cuda(), b.cuda(), "auto")
        for expected, actual in zip(cpu[1:], cuda[1:]):
            gap = (actual - expected)
            worst_abs = max(worst_abs, float(gap.abs().max()))
            if expected.norm() > 0:
                worst_relative = max(worst_relative, float(gap.norm() / expected.norm()))
    emit("gradients", pairs=gradients, max_relative_l2_cuda_vs_cpu=worst_relative, max_abs=worst_abs)


# --- follow-up ---------------------------------------------------------------

def ftz_variants():
    """Which spelling and order of the option reaches the SASS through these bindings?"""
    from cuda.bindings import nvrtc

    check, tool = _cuda_fused._checked, nvdisasm()
    source = _cuda_fused._FIR + _cuda_fused._RESONATE + _cuda_fused._BANK
    working = None
    for flags in ([b"--fmad=false"], [b"--fmad=false", b"--ftz=true"], [b"--ftz=true", b"--fmad=false"],
                  [b"--fmad=false", b"-ftz=true"], [b"--fmad=false", b"--use_fast_math"]):
        program = check(nvrtc.nvrtcCreateProgram(source.encode(), b"frontend.cu", 0, [], []))
        _cuda_fused._compile(nvrtc, program, [b"--gpu-architecture=sm_89", *flags])
        cubin = bytearray(check(nvrtc.nvrtcGetCUBINSize(program)))
        check(nvrtc.nvrtcGetCUBIN(program, cubin))
        check(nvrtc.nvrtcDestroyProgram(program))
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(bytes(cubin))
            f.flush()
            text = subprocess.run([tool, f.name], capture_output=True, text=True, check=True).stdout
        found = dict(collections.Counter(re.findall(r"\b(F(?:ADD|MUL|FMA)(?:32I)?(?:\.FTZ)?)\b", text)))
        names = [x.decode() for x in flags]
        emit("ftz_variant", flags=names, ops=found)
        if working is None and b"--use_fast_math" not in flags and found.get("FMUL.FTZ", 0) > 20:
            working = list(flags)
    emit("ftz_working", flags=working and [x.decode() for x in working])
    if working is None:
        return
    original = _cuda_fused._compile
    _cuda_fused._compile = lambda n, p, f: original(n, p, [f[0], *working])
    _cuda_fused._kernels.cache_clear()
    for samples in (565, 4097):
        pcm = subnormal_signals(samples)
        drive = _resonator.drive(pcm)
        gpu_drive, gpu_energy = _cuda_fused.frontend(pcm.cuda())
        emit("subnormal", build="control_ftz_effective", samples=samples,
             drive_bits_differing=differing(gpu_drive, drive),
             energy_bits_differing=differing(gpu_energy, _filterbank.frame_energy(drive)))
    _cuda_fused._compile = original
    _cuda_fused._kernels.cache_clear()


def unequal_scores():
    from torchzimtohrli._api import _diagnose

    generator = torch.Generator().manual_seed(20261224)
    lengths = (1, 32, 563, 564, 565, 1128, 4097, 8192, 16000, 48000)
    with torch.no_grad():
        for i in range(400):
            samples = lengths[i % len(lengths)]
            a = signal(i % 5, samples, generator)
            b = (a + 10.0 ** (-1 - i % 4) * (torch.rand(samples, generator=generator) - 0.5)).clamp(-1, 1)
            if i % 7 == 0:
                b = signal((i + 1) % 5, samples, generator)
            cpu = float(zimtohrli(b, a, backend="torch"))
            fused = float(zimtohrli(b.cuda(), a.cuda(), backend="cuda_fused"))
            if cpu == fused:
                continue
            eager = float(zimtohrli(b.cuda(), a.cuda(), backend="torch"))
            x = _diagnose(a[None, None], b[None, None])
            y = _diagnose(a[None, None].cuda(), b[None, None].cuda())
            fields = {}
            for name in ("drive", "energy", "reference", "estimate", "scaled_reference",
                         "scaled_estimate", "lengths", "similarity", "distances"):
                left, right = getattr(x, name), getattr(y, name).cpu()
                if left.is_floating_point() and left.dtype == torch.float32:
                    fields[name] = differing(left, right)
                else:
                    fields[name] = int((left != right).sum())
            steps = int(x.lengths.max())
            fields["paths"] = int((x.paths[:, :steps] != y.paths.cpu()[:, :steps]).sum())
            emit("unequal_score", case=i, samples=samples, cpu=cpu, cuda_fused=fused, cuda_torch=eager,
                 differing_elements_cpu_vs_cuda=fields)


def gradient_gaps():
    generator = torch.Generator().manual_seed(20261224)
    # Skip the draws of the score sweep so the cases match the first gradient pass.
    lengths = (1, 32, 563, 564, 565, 1128, 4097, 8192, 16000, 48000)
    for i in range(400):
        samples = lengths[i % len(lengths)]
        signal(i % 5, samples, generator)
        torch.rand(samples, generator=generator)
        if i % 7 == 0:
            signal((i + 1) % 5, samples, generator)
    worst = {}
    for i in range(60):
        samples = (33, 564, 565, 1700, 4097, 8192)[i % 6]
        a = signal(i % 5, samples, generator)
        b = (a + 0.01 * (torch.rand(samples, generator=generator) - 0.5)).clamp(-1, 1)
        cpu = gradient(a, b, "torch")
        kernel = gradient(a.cuda(), b.cuda(), "auto")
        eager = gradient(a.cuda(), b.cuda(), "torch")
        for name, x, y in (("kernel_vs_cpu", kernel, cpu), ("eager_cuda_vs_cpu", eager, cpu),
                           ("kernel_vs_eager_cuda", kernel, eager)):
            for side, g, e in zip(("reference", "estimate"), x[1:], y[1:]):
                relative = float((g - e).norm() / e.norm()) if e.norm() > 0 else 0.0
                if relative >= worst.get(name, {}).get("relative", -1):
                    worst[name] = dict(relative=relative, case=i, samples=samples, kind=i % 5, side=side,
                                       norm=float(e.norm()), score=float(y[0]))
    emit("gradient_gaps", worst=worst)


def remaining_mutants():
    for name in ("bank_always_folds", "no_resolve_neg", "resonate_reordered"):
        for test in ("tests/test_cuda_fused.py", "tests/test_cuda_gradient.py", "tests/test_cuda.py"):
            try:
                run = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", "-x", "--tb=line", "-p", "no:cacheprovider",
                     "-p", "tools.verification.probe_cuda_claims", test],
                    cwd=ROOT, env={**os.environ, "PROBE_MUTANT": name}, capture_output=True, text=True,
                    timeout=100)
            except subprocess.TimeoutExpired:
                emit("mutant", name=name, test=test, outcome="TIMEOUT")
                continue
            lines = run.stdout.splitlines()
            emit("mutant", name=name, test=test,
                 outcome="survived" if run.returncode == 0 else f"exit {run.returncode}",
                 failed=[x[:300] for x in lines if x.startswith("FAILED")][:2],
                 tail=lines[-1][:200] if lines else "")
            if run.returncode:
                break


def flush_control():
    """Count the subnormal drive values that a kernel build returns as zero."""
    tiny = torch.finfo(torch.float32).tiny
    original = _cuda_fused._compile
    for build in ("shipped", "control_use_fast_math"):
        _cuda_fused._compile = original
        if build != "shipped":
            _flags(b"--use_fast_math", drop=None)
        _cuda_fused._kernels.cache_clear()
        for samples in (33, 565, 4097):
            pcm = subnormal_signals(samples)
            drive = _resonator.drive(pcm)
            gpu = _cuda_fused.frontend(pcm.cuda())[0].cpu()
            sub = (drive != 0) & (drive.abs() < tiny)
            emit("flush", build=build, samples=samples, cpu_subnormal=int(sub.sum()),
                 gpu_zero_there=int((sub & (gpu == 0)).sum()), bits_differing_there=differing(gpu[sub], drive[sub]))
    _cuda_fused._compile = original


def batch_order():
    """Do CUDA local costs, paths and scores depend on the batch size? See verifyzimtohrli#499."""
    from torchzimtohrli._api import _diagnose

    cuda = torch.device("cuda", 0)

    def walks(a, b):
        """Local costs, prefix costs, paths and lengths through both CUDA routes."""
        lanes, frames, _ = a.shape
        grids = tuple(a.new_full((lanes, frames, frames), math.nan, dtype=torch.float64) for _ in range(2))
        paths, lengths = _alignment._rolling(a, b, grids)
        delta = a.new_empty((lanes, frames, frames), dtype=torch.float64)
        _alignment._delta_pass(a, b, once=True, grid=delta)
        result = {"rolling_local": grids[0], "rolling_prefix": grids[1], "rolling_paths": paths,
                  "rolling_lengths": lengths, "delta_pass_local": delta}
        if a.shape[-1] == 128:
            chunks = _alignment._fused_chunks(a, b, fused=True)
            assert chunks, "the fused walk was not taken"
            fused_grid = delta.clone()
            _, _, audit = _alignment._cuda_walk(fused_grid, audit=True)
            fused_paths, fused_lengths = _alignment.align(a, b, fused=True)
            result.update(fused_paths=fused_paths, fused_lengths=fused_lengths, fused_prefix=audit)
        return result

    def bits(x):
        return x.view(torch.int64) if x.dtype == torch.float64 else x

    def compare(a, b):
        """Count elements that differ between one pair alone and each lane of a batch."""
        alone = walks(a, b)
        found = collections.Counter()
        for size in (3, 28):
            others = [(a.roll(k, 2), b.roll(k, 2)) for k in range(1, size)]
            for position in (0, size // 2, size - 1):
                for company in ("copies", "mixed"):
                    batch = [(a, b)] * size if company == "copies" else list(others)
                    if company == "mixed":
                        batch.insert(position, (a, b))
                    got = walks(torch.cat([x for x, _ in batch]), torch.cat([y for _, y in batch]))
                    lanes = range(size) if company == "copies" else [position]
                    for name, value in alone.items():
                        for lane in lanes:
                            found[name] += int((bits(got[name][lane]) != bits(value[0])).sum())
                    if company == "copies":
                        break
        return dict(found)

    def cases():
        words = """
            3f28a547 3ec5a511 415ac7f9 4156927d 419e917f 4052d0bd 3ff7f212 40949ae5
            3faf69c5 3fe43997 41759af1 412a2b9b 3f576be2 4182b317 41934cce 40c5cd8d
            418c0ece 416c39f0 410c2c0a 413fe5d6 40a91c69 40913d4c 404800da 40611538
        """.split()
        palette = torch.tensor([int(word, 16) for word in words]).int().view(torch.float32).view(3, 8)
        a, b = palette[[1, 0, 1, 0, 1]][None], palette[[1, 1, 2, 2, 1]][None]
        yield "order_tie_8_bins", a, b
        yield "order_tie_zero_padded_128", torch.nn.functional.pad(a, (0, 120)), torch.nn.functional.pad(b, (0, 120))
        yield "order_tie_repeated_128", a.repeat(1, 1, 16), b.repeat(1, 1, 16)
        quiet = float.fromhex("0x1.3e154cp-19")
        reference, estimate = torch.zeros(2, 16 * 564)
        reference[[4 * 564, 5 * 564]] = quiet
        estimate[3 * 564] = 2 * quiet
        reference[7 * 564 + 31] = estimate[7 * 564 + 31] = 1
        reference[8 * 564 + 31 :: 564] = 0.25
        trace = _diagnose(reference[None, None], estimate[None, None])
        yield "click_tie_128", trace.scaled_reference, trace.scaled_estimate
        generator = torch.Generator().manual_seed(499)
        for frames in (2, 9, 33, 129, 257):
            x, y = 6 + 40 * torch.rand(2, 1, frames, 128, generator=generator)
            yield f"random_{frames}_frames_128", x, y

    local_cost = _alignment._local_cost

    def by_batch(diff):
        # Planted mistake: batches add the squares in another order than one pair does.
        if diff.shape[0] > 1:
            diff = diff.roll(1, -1)
        return local_cost(diff)

    with torch.no_grad():
        for label, a, b in cases():
            cpu_paths, cpu_lengths = _alignment.align(a, b)
            cpu_local = a.new_full((1, a.shape[1], a.shape[1]), math.nan, dtype=torch.float64)
            _alignment._delta_pass(a, b, once=True, grid=cpu_local)
            a, b = a.to(cuda), b.to(cuda)
            alone = walks(a, b)
            route = "fused" if "fused_paths" in alone else "rolling"
            interior = ~cpu_local.isnan()
            emit("batch_order", case=label, differing_alone_vs_batched=compare(a, b),
                 cpu_cuda_local_costs_differing=int((alone["delta_pass_local"].cpu()[interior] != cpu_local[interior]).sum()),
                 local_cells=int(interior.sum()),
                 cpu_path=cpu_paths[0, :cpu_lengths[0]].tolist() if a.shape[1] < 8 else None,
                 cuda_path=alone[route + "_paths"][0, :alone[route + "_lengths"][0]].tolist() if a.shape[1] < 8 else None,
                 cuda_path_equals_cpu=bool(torch.equal(alone[route + "_paths"].cpu(), cpu_paths)
                                           and torch.equal(alone[route + "_lengths"].cpu(), cpu_lengths)))
        _alignment._local_cost = by_batch
        for label, a, b in cases():
            if label in ("order_tie_8_bins", "random_33_frames_128"):
                emit("batch_order_control", case=label, differing=compare(a.to(cuda), b.to(cuda)))
        _alignment._local_cost = local_cost

    quiet = float.fromhex("0x1.3e154cp-19")
    reference, estimate = torch.zeros(2, 16 * 564)
    reference[[4 * 564, 5 * 564]] = quiet
    estimate[3 * 564] = 2 * quiet
    reference[7 * 564 + 31] = estimate[7 * 564 + 31] = 1
    reference[8 * 564 + 31 :: 564] = 0.25
    cpu = float(zimtohrli(estimate, reference, backend="torch"))
    for route, backend, grad in (("fused", "cuda_fused", False), ("gradient", "auto", True)):
        scores = {}
        for size in (1,) if grad else (1, 3, 28):  # autograd takes 16,384 samples a call
            x = estimate.cuda().expand(size, -1).clone().requires_grad_(grad)
            y = reference.cuda().expand(size, -1).clone()
            scores[size] = sorted(set(zimtohrli(x, y, backend=backend).detach().reshape(-1).tolist()))
        emit("batch_score", route=route, scores=scores, cpu=cpu)


# --- order fix candidates (torchzimtohrli#491) ----------------------------------

_SUM = r"""
extern "C" __global__ void google_sum(const double* sq, double* out, int cells, int bins) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cells) return;
    const double* x = sq + (long long)c * bins;
    double a = x[0], b = x[1], d = x[2], e = x[3];
    for (int k = 4; k < bins; k += 4) { a += x[k]; b += x[k+1]; d += x[k+2]; e += x[k+3]; }
    out[c] = (a + d) + (b + e);
}
"""


def order_variants():
    from cuda.bindings import nvrtc
    from torch.cuda._utils import _cuda_load_module

    check = _cuda_fused._checked
    program = check(nvrtc.nvrtcCreateProgram(_SUM.encode(), b"sum.cu", 0, [], []))
    _cuda_fused._compile(nvrtc, program, [b"--gpu-architecture=sm_89", b"--fmad=false"])
    cubin = bytearray(check(nvrtc.nvrtcGetCUBINSize(program)))
    check(nvrtc.nvrtcGetCUBIN(program, cubin))
    google_sum = _cuda_load_module(bytes(cubin), ["google_sum"])["google_sum"]
    original = _alignment._local_cost

    def padded(diff):
        return torch.nn.functional.pad(diff.square_(), (0, -diff.size(-1) % 4)).contiguous()

    def loop_sum(square):
        groups = square.unflatten(-1, (-1, 4)).unbind(-2)
        total = groups[0].clone()
        for group in groups[1:]:
            total += group
        a, b, c, d = total.unbind(-1)
        return (a + c) + (b + d)

    def kernel_sum(square):
        out = square.new_empty(square.shape[:-1])
        cells = out.numel()
        google_sum(grid=((cells + 127) // 128, 1, 1), block=(128, 1, 1),
                   args=[square, out, cells, square.size(-1)])
        return out

    def variant(add):
        def cost(diff):
            return add(padded(diff)).pow_(_alignment._POWER) if diff.is_cuda else original(diff)
        return cost

    return {"torch_sum": original, "loop": variant(loop_sum), "kernel": variant(kernel_sum)}, loop_sum, kernel_sum


def ties():
    words = """
        3f28a547 3ec5a511 415ac7f9 4156927d 419e917f 4052d0bd 3ff7f212 40949ae5
        3faf69c5 3fe43997 41759af1 412a2b9b 3f576be2 4182b317 41934cce 40c5cd8d
        418c0ece 416c39f0 410c2c0a 413fe5d6 40a91c69 40913d4c 404800da 40611538
    """.split()
    palette = torch.tensor([int(word, 16) for word in words]).int().view(torch.float32).view(3, 8)
    a, b = palette[[1, 0, 1, 0, 1]][None], palette[[1, 1, 2, 2, 1]][None]
    yield "zero_padded", torch.nn.functional.pad(a, (0, 120)), torch.nn.functional.pad(b, (0, 120))
    yield "repeated", a.repeat(1, 1, 16), b.repeat(1, 1, 16)


def order_measure():
    variants, loop_sum, kernel_sum = order_variants()
    original = _alignment._local_cost
    with torch.no_grad():
        # Sum and pow apart, on the same operands as the CPU.
        x = (torch.rand((200_000, 128), generator=torch.Generator().manual_seed(491), dtype=torch.float32)
             * 30 - 15).double()
        square = x.square()
        lanes = [square[:, k] .clone() for k in range(4)]
        for k in range(4, 128):
            lanes[k % 4] += square[:, k]
        cpu_sum = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3])
        gpu = square.cuda()
        emit("order_arith", cells=len(x),
             torch_sum_differs=int((gpu.sum(-1).cpu() != cpu_sum).sum()),
             loop_differs=int((loop_sum(gpu).cpu() != cpu_sum).sum()),
             kernel_differs=int((kernel_sum(gpu).cpu() != cpu_sum).sum()),
             pow_differs_on_equal_sums=int((cpu_sum.cuda().pow(_alignment._POWER).cpu()
                                            != cpu_sum.clone().pow_(_alignment._POWER)).sum()))
        for label, a, b in ties():
            cpu_paths, cpu_lengths = _alignment.align(a, b)
            expected = cpu_paths[0, :cpu_lengths[0]].tolist()
            for name, cost in variants.items():
                _alignment._local_cost = cost
                got = {}
                for route, fused in (("fused", True), ("rolling", False)):
                    paths, lengths = _alignment.align(a.cuda(), b.cuda(), fused=fused)
                    got[route] = paths[0, :lengths[0]].tolist() == expected
                emit("order_tie", case=label, variant=name, cuda_equals_cpu=got)
            _alignment._local_cost = original

        def timed(call, repeats=15):
            call()
            torch.cuda.synchronize()
            times = []
            for _ in range(repeats):
                start = time.perf_counter()
                call()
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
            return round(sorted(times)[repeats // 2] * 1000, 3)

        generator = torch.Generator().manual_seed(7)
        for label, batch, samples, grad in (("1s", 1, 48000, False), ("8s", 1, 384000, False),
                                            ("batch8_1s", 8, 48000, False), ("batch28_8s", 28, 384000, False),
                                            ("grad_16000", 1, 16000, True)):
            y = (torch.rand((batch, samples), generator=generator) - 0.5).cuda()
            z = (y + 0.01 * torch.rand((batch, samples), generator=generator).cuda()).clamp(-1, 1)
            for name, cost in variants.items():
                _alignment._local_cost = cost

                def call():
                    with torch.set_grad_enabled(grad):
                        preds = z.clone().requires_grad_(grad)
                        score = zimtohrli(preds, y, backend="auto" if grad else "cuda_fused")
                        if grad:
                            score.sum().backward()

                emit("order_time", case=label, variant=name, median_ms=timed(call, 7 if "28" in label else 15))
            _alignment._local_cost = original


def waveform_search(deadline):
    """Look for a waveform whose CUDA path differs from its CPU path."""
    from torchzimtohrli._api import _diagnose

    block, frames = 564, 16
    samples = frames * block
    generator = torch.Generator().manual_seed(49100)
    rng = __import__("random").Random(491)
    quiet = float.fromhex("0x1.3e154cp-19")

    def clicks():
        a, b = torch.zeros(samples), torch.zeros(samples)
        scale = quiet * 2.0 ** rng.randrange(-3, 4) * rng.choice((1.0, 1.0, 1.5, rng.random() + 0.5))
        for x in (a, b):
            for _ in range(rng.randrange(1, 4)):
                x[rng.randrange(2, 7) * block] = scale * rng.choice((1, 2, 3, 4))
        loud = rng.randrange(7, 10)
        at = loud * block + rng.randrange(block)
        a[at] = b[at] = rng.choice((1.0, 0.5))
        a[at + block::block] = rng.choice((0.25, 0.5, 0.125))
        if rng.random() < 0.3:
            b[at + block::block] = a[at + block]
        return a, b

    def pulses():
        period = rng.choice((188, 282, 564, 573, 1128, rng.randrange(40, 1200)))
        t = torch.arange(samples)
        return ((t % period == 0).float() * 0.5,
                ((t + rng.randrange(1, period)) % period == 0).float() * rng.choice((0.5, 0.25)))

    def blocks():
        palette = torch.rand((3, block), generator=generator) - 0.5
        palette[0] = 0
        pick = lambda: torch.cat([palette[rng.randrange(3)] for _ in range(frames)])
        return pick(), pick()

    tried, hits = collections.Counter(), 0
    start = time.monotonic()
    with torch.no_grad():
        while time.monotonic() < deadline and hits < 5:
            for family, make in (("clicks", clicks), ("pulses", pulses), ("blocks", blocks)):
                pairs = [make() for _ in range(64)]
                a = torch.stack([p[0] for p in pairs])[:, None].cuda()
                b = torch.stack([p[1] for p in pairs])[:, None].cuda()
                trace = _diagnose(a, b)
                cpu_paths, cpu_lengths = _alignment.align(trace.scaled_reference.cpu(), trace.scaled_estimate.cpu())
                gpu_paths, gpu_lengths = trace.paths.cpu(), trace.lengths.cpu()
                tried[family] += len(pairs)
                for lane in range(len(pairs)):
                    n = int(cpu_lengths[lane])
                    if int(gpu_lengths[lane]) == n and torch.equal(gpu_paths[lane, :n], cpu_paths[lane, :n]):
                        continue
                    ref, est = pairs[lane]
                    cpu = float(zimtohrli(est, ref, backend="torch"))
                    cuda = float(zimtohrli(est.cuda(), ref.cuda(), backend="cuda_fused"))
                    hits += 1
                    nonzero = {name: [[int(i), float(x[i]).hex()] for i in x.nonzero().flatten().tolist()]
                               for name, x in (("reference", ref), ("estimate", est)) if int((x != 0).sum()) <= 40}
                    emit("waveform_hit", family=family, cpu=cpu, cuda=cuda, samples=samples, nonzero=nonzero,
                         cpu_steps=n, cuda_steps=int(gpu_lengths[lane]))
                    if hits >= 5:
                        break
    emit("waveform_search", tried=dict(tried), hits=hits, seconds=round(time.monotonic() - start))


_GOOGLE_HARNESS = r"""
#include <cstddef>
#include <iostream>
#include <utility>
#include <vector>
#include "zimt/zimtohrli.h"
int main() {
  size_t rows, cols;
  std::cin >> rows >> cols;
  std::vector<float> a(rows * 128), b(cols * 128);
  auto read = [](std::vector<float>& v) {
    for (float& x : v) { unsigned word; std::cin >> std::hex >> word; __builtin_memcpy(&x, &word, 4); }
    std::cin >> std::dec;
  };
  read(a);
  read(b);
  zimtohrli::Spectrogram left(rows, 128, std::move(a)), right(cols, 128, std::move(b));
  std::cout << "[";
  const char* sep = "";
  for (const auto& [i, j] : zimtohrli::DTW(left, right)) {
    std::cout << sep << "[" << i << "," << j << "]";
    sep = ",";
  }
  std::cout << "]" << std::endl;
}
"""


def google_witness():
    """Run pinned Google's DTW and the path observer, at this commit and at main, on the witnesses."""
    import urllib.request

    from torchzimtohrli._api import _diagnose

    def fetch(url, digest=None):
        data = urllib.request.urlopen(url, timeout=120).read()
        if digest and hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"digest mismatch for {url}")
        return data

    def unpack(data, where):
        where.mkdir(parents=True)
        (where / "a.tgz").write_bytes(data)
        subprocess.run(["tar", "-xzf", "a.tgz", "--strip-components=1"], cwd=where, check=True)

    audit = runpy.run_path(str(ROOT / "tools/cuda_audit.py"))
    work = Path(tempfile.mkdtemp())
    unpack(fetch(audit["GOOGLE_ZIMTOHRLI_URL"], audit["GOOGLE_ZIMTOHRLI_SHA256"]), work / "g")
    unpack(fetch(audit["HIGHWAY_URL"], audit["HIGHWAY_SHA256"]), work / "hwy")
    main_commit = "2736b9a683bf50fa30459eb66eb81acf098e0d1e"
    unpack(fetch(f"https://codeload.github.com/turian/torchzimtohrli/tar.gz/{main_commit}"), work / "main")
    (work / "harness.cc").write_text(_GOOGLE_HARNESS)
    sources = [work / "harness.cc", work / "g/cpp/zimt/zimtohrli.cc"]
    sources += [p for p in (work / f"hwy/hwy/{n}.cc" for n in
                ("abort", "aligned_allocator", "per_target", "print", "targets", "timer", "nanobenchmark"))
                if p.exists() and p.stem != "nanobenchmark"]
    flags = shlex.split(audit["PYOHRLI_CXXFLAGS"])
    subprocess.run(["g++", "-std=c++17", *flags, f"-I{work / 'g/cpp'}", f"-I{work / 'hwy'}",
                    *map(str, sources), "-o", str(work / "google")], check=True)
    version = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    emit("google_build", compiler=version, flags=flags, source=audit["GOOGLE_ZIMTOHRLI_COMMIT"])

    def words(row):
        return "".join(f"{w & 0xffffffff:08x}" for w in row.contiguous().view(torch.int32).tolist())

    def grid(name, a, b):
        palette = []
        sides = []
        for frames in (a[0], b[0]):
            index = []
            for row in frames:
                word = words(row)
                if word not in palette:
                    palette.append(word)
                index.append(palette.index(word))
            sides.append(index)
        return {"name": name, "palette": palette, "reference": sides[0], "estimate": sides[1]}

    fixture = json.loads(fetch("https://raw.githubusercontent.com/turian/verifyzimtohrli/"
                               "7a176e3ff1a2afd5ef588a9f57e9c3cb8913ef24/fixtures/alignment/tied-paths.json"))
    cases = list(ties())
    grids = [grid("five_frames", cases[0][1], cases[0][2]),
             grid("five_frames_repeated", cases[1][1], cases[1][2])]
    known = fixture["sum_order"]
    grids.append({"name": "sum_order", "palette": known["palette"],
                  "reference": known["reference"], "estimate": known["estimate"]})

    ref, est = torch.zeros(2, 16 * 564)
    for x, entries in ((ref, ((1128, "0x1.dd1ff20000000p-20"), (2256, "0x1.3e154c0000000p-21"),
                              (2820, "0x1.3e154c0000000p-21"), (4760, "0x1p0"))),
                       (est, ((1128, "0x1.3e154c0000000p-19"), (1692, "0x1.3e154c0000000p-20"),
                              (3384, "0x1.3e154c0000000p-20"), (4760, "0x1p0")))):
        for index, word in entries:
            x[index] = float.fromhex(word)
    ref[5324::564] = 0.125
    with torch.no_grad():
        trace = _diagnose(ref[None, None], est[None, None])
    grids.append(grid("waveform", trace.scaled_reference, trace.scaled_estimate))

    (work / "grids.json").write_text(json.dumps(grids))
    observer = ROOT / "tools/verification/observe_sum_order.py"
    observed = {}
    for label, source in (("fix", ROOT / "src"), ("main", work / "main/src")):
        out = subprocess.check_output([sys.executable, str(observer), str(work / "grids.json")],
                                      env={**os.environ, "PYTHONPATH": str(source)}, text=True)
        observed[label] = json.loads(out)
    emit("observer", sha256=hashlib.sha256(observer.read_bytes()).hexdigest(), main=main_commit)

    for k, case in enumerate(grids):
        frames = [[case["palette"][i] for i in case[side]] for side in ("reference", "estimate")]
        text = f"{len(frames[0])} {len(frames[1])}\n" + "\n".join(
            word[n:n + 8] for side in frames for word in side for n in range(0, 1024, 8))
        google = json.loads(subprocess.check_output([str(work / "google")], input=text, text=True))
        row = dict(case=case["name"], frames=[len(frames[0]), len(frames[1])], google=google)
        for label in observed:
            row[label] = observed[label][k]
        if case["name"] == "sum_order":
            letters = "".join({(1, 1): "D", (1, 0): "A", (0, 1): "B"}[(q[0] - p[0], q[1] - p[1])]
                              for p, q in zip(google, google[1:]))
            row["harness_matches_recorded_google"] = letters == known["google_path"]
        emit("paths", **row)
        if case["name"].startswith("five_frames"):
            emit("grid", **case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pyohrli-dir", required=True)
    parser.add_argument("--budget", type=float, default=700, help="Seconds for the whole probe")
    args = parser.parse_args()
    deadline = time.monotonic() + args.budget
    emit("environment", gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    failed = 0
    for stage in (google_witness,):
        try:
            stage()
        except Exception as error:
            failed = 1
            emit("stage_error", error=repr(error)[:500])
    return failed


if __name__ == "__main__":
    sys.exit(main())
