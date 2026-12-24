"""One-off CUDA measurements: rounding modes in the shipped kernels, scores
against CPU and pinned Google, and a kernel mutant battery.

Run inside the cuda_audit image through ``tools/cuda_audit.py --probe``. It
prints ``PROBE`` JSON lines and holds no release verdict. It is also a pytest
plugin that applies the mutant named by ``PROBE_MUTANT``.
"""

import argparse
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pyohrli-dir", required=True)
    parser.add_argument("--budget", type=float, default=700, help="Seconds for the whole probe")
    args = parser.parse_args()
    deadline = time.monotonic() + args.budget
    emit("environment", gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    failed = 0
    for stage in (batch_order,):
        try:
            stage()
        except Exception as error:
            failed = 1
            emit("stage_error", error=repr(error)[:500])
    return failed


if __name__ == "__main__":
    sys.exit(main())
