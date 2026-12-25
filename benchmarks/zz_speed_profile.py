"""Scratch measurement of forward and backward time, stage by stage. Not for merging.

Usage: zz_speed_profile.py cpu|cuda. Prints one "ZZ {json}" line per observation.
"""

import json
import os
import platform
import sys
import time
from collections import defaultdict
from contextlib import contextmanager

import torch

import torchzimtohrli
from torchzimtohrli import (
    _alignment, _api, _filterbank, _inputs, _nsim, _perceptual, _resonator, functional,
)

DEVICE = sys.argv[1]
CUDA = DEVICE == "cuda"


def emit(**row):
    print("ZZ " + json.dumps(row), flush=True)


def sync():
    if CUDA:
        torch.cuda.synchronize()


def timed(store, label, call):
    sync()
    start = time.perf_counter()
    result = call()
    sync()
    store[label] += time.perf_counter() - start
    return result


def waveforms(pairs, samples):
    generator = torch.Generator().manual_seed(1234)
    reference = torch.randn(pairs, samples, generator=generator) * 0.1
    noise = torch.randn(pairs, samples, generator=generator) * 0.01
    estimate = (reference + noise).clamp(-1, 1)
    return reference.clamp(-1, 1).to(DEVICE), estimate.to(DEVICE)


def public(reference, estimate, backward):
    """The public call, then backward of the summed distances."""
    store = defaultdict(float)
    estimate = estimate.detach().clone().requires_grad_(backward)
    with torch.set_grad_enabled(backward):
        score = timed(store, "forward", lambda: functional.zimtohrli(estimate, reference))
        if backward:
            timed(store, "backward", lambda: score.sum().backward())
    return store, score.detach(), estimate.grad


def staged(reference, estimate, backward):
    """The same operations as _api._score, cut into one autograd graph per stage."""
    fwd, bwd = defaultdict(float), defaultdict(float)
    pairs, samples = reference.shape
    nodes = []  # (label, leaves, outputs)

    def stage(label, call, *inputs):
        leaves = [t.detach().requires_grad_(backward) for t in inputs]
        outputs = timed(fwd, label, lambda: call(*leaves))
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        nodes.append((label, leaves, outputs))
        return outputs if len(outputs) > 1 else outputs[0]

    with torch.set_grad_enabled(backward):
        combined = torch.cat((reference, estimate))
        if CUDA:
            from torchzimtohrli import _cuda_fused

            launch = _cuda_fused.differentiable_frontend if backward else _cuda_fused.frontend
            signal, energy = stage("frontend_kernels", launch, combined)
        else:
            kernels = torch.tensor((_resonator._RESONATOR, _resonator._LINEAR))

            def fir(pcm):
                padded = torch.cat((pcm, pcm.new_zeros((pcm.shape[0], _resonator._LOOKAHEAD))), 1)
                excitations, linears = [], []
                # The package filters in chunks of 2048 samples.
                for start in range(0, pcm.shape[1], 2048):
                    windows = padded[:, start:start + 2048 + _resonator._LOOKAHEAD].unfold(
                        1, _resonator._LOOKAHEAD + 1, 1)
                    excitations.append(_resonator._dot32(windows, kernels[0]))
                    linears.append(_resonator._dot32(windows, kernels[1]))
                return torch.cat(excitations, 1), torch.cat(linears, 1)

            def resonate(excitation):
                x = y = excitation.new_zeros((excitation.shape[0],))
                outputs = []
                for start in range(0, excitation.shape[1], 2048):
                    states = []
                    for x, y in _resonator._resonate(excitation[:, start:start + 2048], x, y):
                        states.append(x)
                    outputs.append(torch.stack(states, 1))
                return torch.cat(outputs, 1)

            excitation, linear = stage("drive_fir", fir, combined)
            acc = stage("drive_resonator_loop", resonate, excitation)
            signal = stage("drive_sum", torch.add, acc, linear)
            energy = stage("filterbank_loop", _filterbank.frame_energy, signal)
        spectra = stage("perceptual", lambda e: _perceptual.perceptual(e, samples), energy)

        def scale(both):
            return _perceptual.scale_pair(*both.chunk(2))

        a, b = stage("scale", scale, spectra)
        with torch.no_grad():
            paths, lengths = timed(fwd, "alignment", lambda: _alignment.align(a, b, fused=CUDA))
        similarity = stage("nsim", lambda x, y: _nsim.nsim(x, y, paths, lengths), a, b)
        distances = stage("fold", lambda s: 1 - s, similarity)

    grad = None
    if backward:
        cotangent = {id(distances): torch.ones_like(distances)}
        # Walk the stages in reverse, carrying each leaf's gradient to the output that made it.
        produced = {}
        for index, (label, leaves, outputs) in enumerate(nodes):
            for out in outputs:
                produced[id(out.detach().data_ptr()) if False else out.data_ptr()] = (index, out)
        inputs_of = {}

        def original(label):
            return next(n for n in nodes if n[0] == label)

        grads = {}

        def back(label, grad_outputs):
            _, leaves, outputs = original(label)
            return timed(bwd, label, lambda: torch.autograd.grad(outputs, leaves, grad_outputs))

        (g,) = back("fold", [torch.ones_like(distances)])
        ga, gb = back("nsim", [g])
        (g_spectra,) = back("scale", [ga, gb])
        (g_energy,) = back("perceptual", [g_spectra])
        if CUDA:
            g_signal = torch.zeros_like(signal)
            (grad,) = back("frontend_kernels", [g_signal, g_energy])
            grads.update(signal=signal.detach(), g_signal=g_signal, g_energy=g_energy)
        else:
            (g_signal,) = back("filterbank_loop", [g_energy])
            g_acc, g_linear = back("drive_sum", [g_signal])
            (g_excitation,) = back("drive_resonator_loop", [g_acc])
            (grad,) = back("drive_fir", [g_excitation, g_linear])
            grads.update(signal=signal.detach(), g_signal=g_signal, g_energy=g_energy,
                         excitation=excitation.detach(), g_acc=g_acc, g_linear=g_linear)
        grad = (grad, grads)
    return fwd, bwd, distances.detach(), grad


def median_runs(call, repeats):
    runs = [call() for _ in range(repeats)]
    keys = runs[0][0].keys()
    return {k: sorted(r[0][k] for r in runs)[repeats // 2] for k in keys}, runs[-1]


def measure(pairs, samples, backward, repeats):
    reference, estimate = waveforms(pairs, samples)
    totals, (_, score, grad) = median_runs(lambda: public(reference, estimate, backward), repeats)
    fwd, bwd, distances, staged_grad = staged(reference, estimate, backward)
    row = dict(kind="case", pairs=pairs, samples=samples, backward=backward, repeats=repeats,
               threads=torch.get_num_threads(), public=totals, forward_stages=fwd,
               backward_stages=bwd, score_equal=bool(torch.equal(score, distances)))
    if backward:
        combined_grad, saved = staged_grad
        part = combined_grad[pairs:]
        row["grad_equal"] = bool(torch.equal(grad, part))
        row["grad_max_abs_diff"] = float((grad - part).abs().max())
        row["grad_max_abs"] = float(grad.abs().max())
        row["reference_lane_cotangent_nonzero"] = bool(combined_grad[:pairs].any())
    if CUDA:
        row["peak_bytes"] = torch.cuda.max_memory_allocated()
    emit(**row)
    if backward:
        estimate_only(pairs, samples, saved, combined_grad)


def estimate_only(pairs, samples, saved, combined_grad):
    """Would an adjoint over the estimate lanes alone give the same bits, and how much sooner?"""
    store = defaultdict(float)
    half = slice(pairs, None)
    signal, g_signal, g_energy = saved["signal"], saved["g_signal"], saved["g_energy"]
    with torch.no_grad():
        if CUDA:
            from torchzimtohrli import _cuda_fused

            full = timed(store, "adjoint_all", lambda: _cuda_fused._frontend_adjoint(
                signal, g_signal, g_energy))
            some = timed(store, "adjoint_estimate", lambda: _cuda_fused._frontend_adjoint(
                signal[half].contiguous(), g_signal[half].contiguous(), g_energy[half].contiguous()))
        else:
            coeff = _filterbank._coefficients(signal.device)

            def bank(rows):
                tape = []
                _filterbank._run(signal[rows].contiguous(), coeff, 564, tape)
                phases, thirds = zip(*tape)
                return timed(store, "adjoint_" + name, lambda: _filterbank._adjoint(
                    g_energy[rows], phases, thirds, coeff))

            name = "all"
            all_bank = bank(slice(None))
            name = "estimate"
            some_bank = bank(half)
            emit(kind="bank_adjoint_equal", pairs=pairs, samples=samples,
                 equal=bool(torch.equal(all_bank[half], some_bank)),
                 max_abs_diff=float((all_bank[half] - some_bank).abs().max()))
            full = some = None
    if full is not None:
        emit(kind="adjoint_equal", pairs=pairs, samples=samples,
             equal=bool(torch.equal(full[half], some)),
             max_abs_diff=float((full[half] - some).abs().max()),
             scale=float(full.abs().max()))
    emit(kind="estimate_only", pairs=pairs, samples=samples,
         threads=torch.get_num_threads(), seconds=store)


@contextmanager
def kernel_timers():
    """Time each CUDA kernel launch, synchronizing around it."""
    from torchzimtohrli import _cuda_fused

    original = _cuda_fused._kernels
    store, counts = defaultdict(float), defaultdict(int)

    def names(walk=False, gradient=False):
        return (("resonate_adjoint", "bank_adjoint") if gradient
                else ("walk", "local_grid") if walk else ("fir", "resonate", "bank"))

    def kernels(device, **kw):
        launchers = original(device, **kw)

        def wrap(name, launch):
            def run(*args, **kwargs):
                counts[name] += 1
                return timed(store, name, lambda: launch(*args, **kwargs))
            return run

        return tuple(wrap(n, f) for n, f in zip(names(**kw), launchers))

    _cuda_fused._kernels = kernels
    try:
        yield store, counts
    finally:
        _cuda_fused._kernels = original


def prototype(pairs, samples):
    """The unmerged compiled CPU forward from the fleet-zim-speed-fwd branch."""
    sys.path.insert(0, "benchmarks")
    import native_forward

    reference, estimate = waveforms(pairs, samples)
    native_forward.distances(reference[:, :1024], estimate[:, :1024])  # compile
    store = defaultdict(float)
    got = timed(store, "prototype", lambda: native_forward.distances(reference, estimate))
    want = timed(store, "package", lambda: _api._score(reference[:, None], estimate[:, None])[0])
    emit(kind="prototype", pairs=pairs, samples=samples, threads=torch.get_num_threads(),
         seconds=store, equal=bool(torch.equal(got, want[:, 0])),
         max_abs_diff=float((got - want[:, 0]).abs().max()))


def main():
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                if l.startswith("model name")), platform.processor())
    emit(kind="env", torch=torch.__version__, python=platform.python_version(), cpu=cpu,
         logical_cpus=os.cpu_count(), affinity=len(os.sched_getaffinity(0)),
         capability=torch.backends.cpu.get_cpu_capability(), package=torchzimtohrli.__file__,
         gpu=torch.cuda.get_device_name(0) if CUDA else None)
    cap = _inputs._MAX_GRAD_LANE_SAMPLES
    torch.set_num_threads(1)
    # Warm up, including CUDA kernel compilation.
    measure_quiet = (1, 4096)
    start = time.perf_counter()
    public(*waveforms(*measure_quiet), True)
    emit(kind="first_call", seconds=time.perf_counter() - start)

    if CUDA:
        thread_sets = [1]
        forward = [(1, 48_000, 3), (1, 384_000, 3), (8, 384_000, 3), (32, 384_000, 1)]
        inside = [(1, 16_384, 3), (16, 1024, 3)]
        beyond = [(1, 48_000, 3), (8, 48_000, 1), (1, 384_000, 1)]
    else:
        thread_sets = [1, 8]
        forward = [(1, 16_384, 3), (1, 48_000, 3), (8, 48_000, 1), (1, 384_000, 1), (28, 384_000, 1)]
        inside = [(1, 16_384, 3), (4, 4096, 3), (16, 1024, 3)]
        beyond = [(1, 48_000, 1), (8, 48_000, 1)]

    for threads in thread_sets:
        torch.set_num_threads(threads)
        first = threads == thread_sets[0]
        for pairs, samples, repeats in inside:
            measure(pairs, samples, True, repeats)
        for pairs, samples, repeats in forward:
            if first or (pairs, samples) in ((1, 48_000), (8, 48_000), (28, 384_000)):
                measure(pairs, samples, False, repeats)
        _inputs._MAX_GRAD_LANE_SAMPLES = 10**9  # measurement only
        for pairs, samples, repeats in beyond:
            if first or pairs == 8:
                measure(pairs, samples, True, repeats)
        _inputs._MAX_GRAD_LANE_SAMPLES = cap
        if CUDA:
            _inputs._MAX_GRAD_LANE_SAMPLES = 10**9
            for pairs, samples, backward in ((1, 16_384, True), (1, 384_000, True),
                                             (8, 384_000, False)):
                reference, estimate = waveforms(pairs, samples)
                public(reference, estimate, backward)
                with kernel_timers() as (store, counts):
                    totals, _, _ = public(reference, estimate, backward)
                emit(kind="kernels", pairs=pairs, samples=samples, backward=backward,
                     seconds=store, launches=counts, public_instrumented=totals)
            _inputs._MAX_GRAD_LANE_SAMPLES = cap
            for pairs, samples, backward in ((1, 16_384, True), (8, 384_000, False)):
                reference, estimate = waveforms(pairs, samples)
                with torch.profiler.profile(activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA]) as profile:
                    totals, _, _ = public(reference, estimate, backward)
                print(f"ZZPROF pairs={pairs} samples={samples} backward={backward}")
                print(profile.key_averages().table(sort_by="self_cpu_time_total", row_limit=12),
                      flush=True)
        else:
            for pairs, samples in ((1, 48_000), (8, 48_000), (1, 384_000), (28, 384_000)):
                prototype(pairs, samples)
    emit(kind="done")


main()
