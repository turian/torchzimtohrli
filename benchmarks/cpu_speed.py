"""Time CPU scoring and backward, stage by stage, against Google's C++.

`make cpu-speed` runs this. With --before DIR, which holds another copy of the
package, we alternate the two copies and require bit-identical scores and
gradients. With --google DIR, which holds the two pinned source archives, we
also build and time Google's scorer on the same waveforms.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time

ARCHIVES = {
    "zimt.tar.gz": "1b0c4aa97f306eab1d8773e1e9aaa201a713e4436aa0dee70e0b9a9e7b8a5e91",
    "hwy.tar.gz": "609c611e6445bb7bf80a6c426a771ecb34b91fbc9cc207b21f81df31af93cc56",
}
SOURCES = ("cpp/zimt/zimtohrli.cc", *(
    f"third_party/highway/hwy/{name}.cc" for name in (
        "abort", "aligned_allocator", "nanobenchmark", "per_target", "perf_counters",
        "print", "profiler", "stats", "targets", "timer")))
BUILDS = {
    "sse2": ("-O3", "-march=x86-64", "-ffp-contract=off", "-DHWY_COMPILE_ONLY_STATIC"),
    "dynamic": ("-O3",),
}
# pairs, samples
CASES = ((1, 48_000), (8, 48_000))


def waveforms(pairs, samples):
    import torch

    generator = torch.Generator().manual_seed(1234 + pairs)
    reference = torch.randn(pairs, samples, generator=generator) * 0.1
    noise = torch.randn(pairs, samples, generator=generator) * 0.01
    return reference, (reference + noise).clamp(-1, 1)


def child(repeats):
    """Measure the package on PYTHONPATH and print one JSON object."""
    import torch

    from torchzimtohrli import _filterbank, _resonator, zimtohrli

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    spent = {}

    def timed(owner, name, label, wrap=lambda f: f):
        original = getattr(owner, name)

        def measure(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                spent[label] = spent.get(label, 0.0) + time.perf_counter() - start

        setattr(owner, name, wrap(measure))

    timed(_filterbank, "_run", "energy_forward")
    timed(_filterbank, "_adjoint", "energy_adjoint")
    timed(_resonator, "_replay_stacked", "resonator_taped")
    timed(_resonator, "_run", "drive_forward")
    timed(_resonator._Resonate, "backward", "resonator_adjoint", staticmethod)

    out = {"torch": torch.__version__, "capability": torch.backends.cpu.get_cpu_capability(),
           "cases": []}
    for pairs, samples in CASES:
        reference, estimate = waveforms(pairs, samples)

        def forward():
            with torch.no_grad():
                return zimtohrli(estimate, reference)

        def backward():
            leaf = estimate.clone().requires_grad_()
            score = zimtohrli(leaf, reference)
            score.sum().backward()
            return score.detach(), leaf.grad

        case = {"pairs": pairs, "samples": samples}
        for name, run in (("forward", forward), ("backward", backward)):
            run()
            times, stages = [], []
            for _ in range(repeats):
                spent.clear()
                start = time.perf_counter()
                result = run()
                times.append(time.perf_counter() - start)
                stages.append(dict(spent))
            results = result if isinstance(result, tuple) else (result,)
            digest = hashlib.sha256(b"".join(t.numpy().tobytes() for t in results))
            case[name] = {
                "ms": [1000 * t for t in times],
                "stages_ms": {k: 1000 * statistics.median(s[k] for s in stages) for k in stages[0]},
                "digest": digest.hexdigest(),
            }
        case["score"] = forward()[0].item()
        out["cases"].append(case)
    print(json.dumps(out))


def build_google(archives, work):
    for name, digest in ARCHIVES.items():
        if hashlib.sha256((archives / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"BLOCKED {name} does not have the pinned SHA-256")
    source = work / "src"
    for name, target in (("zimt.tar.gz", source), ("hwy.tar.gz", source / "third_party/highway")):
        with tarfile.open(archives / name) as archive:
            for member in archive.getmembers():
                member.name = member.name.partition("/")[2]
                if member.name:
                    archive.extract(member, target, filter="data")
    bench = Path(__file__).with_name("google_cpu.cc").resolve()
    binaries = {}
    for label, flags in BUILDS.items():
        binaries[label] = work / label
        subprocess.run(["g++", "-std=c++17", *flags, f"-I{source}/cpp",
                        f"-I{source}/third_party/highway", bench,
                        *(source / name for name in SOURCES), "-o", binaries[label]], check=True)
    return binaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--google", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.child:
        return child(args.repeats)

    root = Path(__file__).resolve().parents[1]
    trees = {"after": root / "src"}
    if args.before:
        trees = {"before": args.before.resolve(), **trees}
    runs = {name: [] for name in trees}
    for _ in range(args.rounds):
        for name, tree in trees.items():
            done = subprocess.run(
                [sys.executable, __file__, "--child", "--repeats", str(args.repeats)],
                env=os.environ | {"PYTHONPATH": str(tree)}, check=True, text=True,
                stdout=subprocess.PIPE)
            runs[name].append(json.loads(done.stdout))

    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    first = runs["after"][0]
    print(f"cpu={cpu} logical={os.cpu_count()} load={os.getloadavg()} torch={first['torch']} "
          f"capability={first['capability']} threads={os.environ.get('OMP_NUM_THREADS', '1')}")
    different = []
    for index, (pairs, samples) in enumerate(CASES):
        print(f"\n{pairs} pair(s) of {samples} samples, score {first['cases'][index]['score']:.9g}")
        for direction in ("forward", "backward"):
            digests = {run["cases"][index][direction]["digest"]
                       for tree in runs.values() for run in tree}
            if len(digests) != 1:
                different.append((pairs, samples, direction))
            for name, tree in runs.items():
                parts = [run["cases"][index][direction] for run in tree]
                times = [t for part in parts for t in part["ms"]]
                stages = {k: round(statistics.median(p["stages_ms"][k] for p in parts), 1)
                          for k in parts[0]["stages_ms"]}
                print(f"  {direction:8} {name:6} median {statistics.median(times):9.1f} ms "
                      f"({min(times):.1f} to {max(times):.1f}) stages {stages}")

    if args.google:
        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            binaries = build_google(args.google, work)
            for pairs, samples in CASES:
                reference, estimate = waveforms(pairs, samples)
                for label, binary in binaries.items():
                    total, distances = 0.0, []
                    for lane in range(pairs):
                        files = work / "reference.f32", work / "estimate.f32"
                        files[0].write_bytes(reference[lane].numpy().tobytes())
                        files[1].write_bytes(estimate[lane].numpy().tobytes())
                        lines = subprocess.run(
                            [binary, *files, str(args.repeats)], check=True, text=True,
                            stdout=subprocess.PIPE).stdout.split("\n")
                        total += statistics.median(map(float, lines[: args.repeats]))
                        distances.append(lines[args.repeats])
                    print(f"google {label:7} {pairs} pair(s), one thread, in turn: "
                          f"{total:9.2f} ms; first {distances[0]}")
    if different:
        raise SystemExit(f"FAIL outputs differ between the two copies: {different}")
    if args.before:
        print("\nScores and gradients are bit-identical between the two copies.")


if __name__ == "__main__":
    main()
