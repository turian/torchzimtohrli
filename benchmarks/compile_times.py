# SPDX-License-Identifier: Apache-2.0
"""Time the first and later calls of our scorer, alone and under torch.compile.

torchzimtohrli and torch2fmodel hold the same file. We time whichever package is installed, each mode
in a fresh process. The first call includes torch.compile() itself, which loads the compiler. We run the
compiled loss twice: first with empty compiler caches, then with what the first run left there, as when
we start a program again. We print one JSON line per process.

    python -I benchmarks/compile_times.py --device cpu --threads 1

`plain` calls the scorer. `scorer` passes the scorer itself to torch.compile. `loss` compiles a small
loss function that changes the estimate and then calls the scorer. With --backward we also time
backward(). On a CPU the default compiler needs g++ and Python's header files.
"""

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import warnings

SCORERS = {"torchzimtohrli": "zimtohrli", "torch2fmodel": "two_f_model"}
MODES = ("plain", "scorer", "loss")
RATE = 48_000


def installed():
    """Return the one scorer package that this environment holds."""
    found = [name for name in SCORERS if importlib.util.find_spec(name)]
    if len(found) != 1:
        raise SystemExit(f"BLOCKED install exactly one of {', '.join(SCORERS)}, found {found}")
    return found[0]


def measure(args):
    """Time one cell in this process and return its row."""
    import torch

    torch.set_num_threads(args.threads)
    package = installed()
    scorer = getattr(importlib.import_module(package), SCORERS[package])
    warnings.filterwarnings("ignore", "Short clip")
    make = torch.Generator().manual_seed(48)
    shape = (args.batch, round(args.seconds * RATE))
    target = 0.5 * torch.rand(shape, generator=make) - 0.25
    estimate = 0.75 * target + 0.05 * torch.rand(shape, generator=make)
    target, estimate = target.to(args.device), estimate.to(args.device)

    given = []

    def keep(changed):
        given[:] = [changed]
        if changed.requires_grad:
            changed.retain_grad()

    # Both calls into torch.compiler below load the compiler, so we start the clock here.
    start = time.perf_counter()
    if args.mode == "loss":
        keep = torch.compiler.disable(keep)

    def loss(estimate, target):
        changed = torch.tanh(1.1 * estimate)
        keep(changed)
        return scorer(preds=changed, target=target).mean()

    def plain(estimate, target):
        return scorer(preds=estimate, target=target).mean()

    if args.mode == "scorer":
        compiled = torch.compile(scorer, backend=args.backend)

        def call(estimate, target):
            return compiled(preds=estimate, target=target).mean()
    else:
        call = torch.compile(loss, backend=args.backend) if args.mode == "loss" else plain
    loading = time.perf_counter() - start

    def step(function):
        x = estimate.clone().requires_grad_(args.backward)
        if args.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        value = function(x, target)
        if args.backward:
            value.backward()
        if args.device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - start, value.detach(), x.grad

    first = loading + step(call)[0]
    later = [step(call)[0] for _ in range(args.repeats)]
    graphs = 0
    if "torch._dynamo" in sys.modules:
        graphs = sys.modules["torch._dynamo"].utils.counters["stats"]["unique_graphs"]
    # torch.compile must compile our caller's code. The scorer alone gives it nothing to compile.
    if bool(graphs) != (args.mode == "loss"):
        raise SystemExit(f"FAIL {args.mode} compiled {graphs} graphs")
    # Compiled code may round its own tanh differently. Our score of that estimate must not change.
    _, value, grad = step(call)
    same_input = estimate
    if args.mode == "loss":
        same_input, grad = given[0].detach().clone(), given[0].grad
    x = same_input.clone().requires_grad_(args.backward)
    expected = plain(x, target)
    if args.backward:
        expected.backward()
    if not torch.equal(value, expected) or (args.backward and not torch.equal(grad, x.grad)):
        raise SystemExit(f"FAIL {args.mode} changed our score or its gradient")
    eager = step(loss if args.mode == "loss" else plain)[1]
    return dict(
        package=package, version=importlib.metadata.version(package), mode=args.mode,
        device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        threads=args.threads, batch=args.batch, seconds=args.seconds, backward=args.backward,
        backend=args.backend, loading_ms=1e3 * loading, first_ms=1e3 * first, later_ms=1e3 * statistics.median(later),
        later_range_ms=[1e3 * min(later), 1e3 * max(later)], compiled_graphs=graphs,
        difference_from_eager_loss=(value - eager).abs().item(),
        torch=torch.__version__, python=platform.python_version(),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--backend", default="inductor")
    parser.add_argument("--mode", choices=MODES, help="time one mode in this process")
    args = parser.parse_args(argv)
    if args.mode:
        print(json.dumps(measure(args)), flush=True)
        return 0
    given = sys.argv[1:] if argv is None else list(argv)

    def fresh(mode, cache):
        # A compiler or driver cache from an earlier run would shorten the first call. PyTorch keeps its
        # compiled C++ headers in the temporary folder, whatever TORCHINDUCTOR_CACHE_DIR says.
        env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache, CUDA_CACHE_PATH=cache, TMPDIR=cache)
        command = [sys.executable, "-I", os.path.abspath(__file__), *given, "--mode", mode]
        done = subprocess.run(command, env=env, stdout=subprocess.PIPE, text=True)
        if done.returncode:
            raise SystemExit(done.returncode)
        return json.loads(done.stdout.splitlines()[-1])

    with tempfile.TemporaryDirectory() as cache:
        # We drop this row. It brings the files of PyTorch into memory for every later process.
        fresh("loss", cache)
    for mode in MODES:
        with tempfile.TemporaryDirectory() as cache:
            for start in ("empty cache", "kept cache") if mode == "loss" else ("empty cache",):
                print(json.dumps(dict(fresh(mode, cache), start=start)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
