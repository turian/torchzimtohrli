"""Temporary diagnosis, not for merging: why pinned Google and the port differ on a few inputs."""
import itertools
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from test_hunt_probe import G, build, pair, signal
from torchzimtohrli import _alignment, _api, _filterbank, _nsim, _perceptual

WITNESS = (22669, 24, 2)
OTHERS = ((31069, 19, 2), (22075, 11, 2), (20430, 14, 2), (815999, 24, 10), (816000, 25, 12))
DUMP = G.parent / "dump.cc"

FMA = """
template <class D, class V>
HWY_ATTR V HuntFma(D d, V a, V b, V c) {
  float x[kNumRotators], y[kNumRotators], w[kNumRotators];
  hn::StoreU(a, d, x);
  hn::StoreU(b, d, y);
  hn::StoreU(c, d, w);
  for (size_t i = 0; i < hn::Lanes(d); ++i) x[i] = std::fma(x[i], y[i], w[i]);
  return hn::LoadU(d, x);
}

HWY_ATTR void IncrementAndAccumulateRotators("""
FIR = """HWY_ATTR float Dot32(const float* a, const float* b) {
  float l[8];
  for (int i = 0; i < 8; ++i) l[i] = a[i] * b[i] + a[i + 8] * b[i + 8] + a[i + 16] * b[i + 16] + a[i + 24] * b[i + 24];
  for (int i = 0; i < 4; ++i) l[i] += l[i + 4];
  return (l[0] + l[2]) + (l[1] + l[3]);
}

"""
GLOBALS = """#include <vector>
#ifndef HUNT_GLOBALS
#define HUNT_GLOBALS
std::vector<float> hunt_drive, hunt_energy;
static inline float HuntDrive(float v) { hunt_drive.push_back(v); return v; }
#endif
"""


def replace(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


def patched(fir, fma, trig):
    text = (G / "cpp/zimt/zimtohrli.cc").read_text()
    text = replace(text, '#include "zimt/zimtohrli.h"\n', '#include "zimt/zimtohrli.h"\n' + GLOBALS)
    text = replace(text, "resonator_.Update(Dot32(in, &reso_kernel[0])) +\n            Dot32(in, &linear_kernel[0]),",
                   "HuntDrive(resonator_.Update(Dot32(in, &reso_kernel[0])) +\n            Dot32(in, &linear_kernel[0])),")
    text = replace(text, "void LoudnessDb(float* channels) {\n",
                   "void LoudnessDb(float* channels) {\n  hunt_energy.insert(hunt_energy.end(), channels, channels + 128);\n")
    if fir:
        start = text.index("HWY_ATTR float Dot32(")
        end = text.index("// Computes the perceptual distance between two spectrogram frames.")
        text = text[:start] + FIR + text[end:]
    if fma:
        text = replace(text, "HWY_ATTR void IncrementAndAccumulateRotators(", FMA)
        for start, count in (("hn::LoadU(d, &accu", 4), ("r2, signal", 1), ("r3, signal", 1), ("a4, a4", 1),
                             ("weight, energy", 1), ("inv_weight, energy", 1)):
            text = replace(text, f"hn::MulAdd({start}", f"HuntFma(d, {start}", count)
    if trig:
        text = replace(text, "float(std::cos(f))", "float(std::cos(double(f)))")
        text = replace(text, "float(-std::sin(f))", "float(-std::sin(double(f)))")
    return text


def compile_tools(out):
    marches = {"sse2": ["-march=x86-64"], "avx2": ["-march=haswell", "-maes", "-mpclmul"]}
    contract_off = ["-ffp-contract=off"]
    variants = {}
    for on in itertools.product((False, True), repeat=3):
        name = "+".join(["sse2"] + [label for label, used in zip(("fir", "fma", "trig"), on) if used])
        variants[name] = ("sse2", contract_off, on)
    variants["avx2"] = ("avx2", contract_off, (False, False, False))
    variants["avx2_contract"] = ("avx2", ["-ffp-contract=fast"], (False, False, False))

    def flags(march, contract):
        return ["g++", "-std=c++17", "-O3", *marches[march], *contract, "-DHWY_COMPILE_ONLY_STATIC",
                f"-I{G}/cpp", f"-I{G}/third_party/highway"]

    def cc(job):
        march, contract, source, obj = job
        subprocess.run([*flags(march, contract), "-c", str(source), "-o", str(obj)], check=True)

    jobs, links = [], {}
    shared = {}
    for march in marches:
        shared[march] = []
        for source in [G / s for s in build.GOOGLE_CPP_SOURCES[1:]] + [DUMP]:
            obj = out / f"{march}_{source.stem}.o"
            jobs.append((march, contract_off, source, obj))
            shared[march].append(obj)
    for name, (march, contract, on) in variants.items():
        source, obj = out / f"{name}.cc", out / f"{name}.o"
        source.write_text(patched(*on))
        jobs.append((march, contract, source, obj))
        links[name] = [*flags(march, contract), str(obj), *map(str, shared[march]), "-o", str(out / name)]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(cc, jobs))
    for command in links.values():
        subprocess.run(command, check=True)
    return {name: out / name for name in variants}


def f32(x):
    return np.ascontiguousarray(x, dtype=np.float32)


def units(a, b):
    return (a - b) * 2**24


def apart(mine, theirs):
    if mine.shape != theirs.shape:
        return f"shapes {mine.shape} {theirs.shape}"
    ulp = np.abs(mine.view(np.int32).astype(np.int64) - theirs.view(np.int32))
    bad = np.argwhere(ulp != 0)
    return "exact" if not len(bad) else f"{len(bad)}/{mine.size} differ, max {ulp.max()} ulp, first {bad[0].tolist()}"


def make(case):
    n, lane, seed = case
    rng = np.random.default_rng([seed, n])
    pairs = [pair(n, rng) for _ in range(lane)]
    state = rng.bit_generator.state
    kind = int(rng.integers(8))
    rng.bit_generator.state = state
    assert len(pairs) == lane
    a, b = pair(n, rng)
    rng.bit_generator.state = state
    drawn = int(rng.integers(8))
    signal(drawn, n, rng)
    return a, b, (drawn, int(rng.integers(7))), kind


def test_diag(tmp_path):
    tools = compile_tools(tmp_path)
    targets = {}

    def run(tool, mode, operands):
        """Score pairs with one Google build. Return (score, file prefix) for each."""
        args = []
        for i, (a, b) in enumerate(operands):
            for name, x in (("x", a), ("y", b)):
                f32(x).tofile(tmp_path / f"{name}{i}")
            args += [str(tmp_path / f"x{i}"), str(tmp_path / f"y{i}"), str(tmp_path / f"out{i}")]
        done = subprocess.run([str(tools[tool]), mode, *args], check=True, capture_output=True, text=True)
        targets[tool] = done.stderr.strip()
        return [(struct.unpack(">f", bytes.fromhex(line))[0], str(tmp_path / f"out{i}"))
                for i, line in enumerate(done.stdout.split())]

    def load(path, shape=(-1, 128), dtype=np.float32):
        return np.fromfile(path, dtype=dtype).reshape(shape)

    def port(pairs):
        a, b = (torch.from_numpy(np.stack([p[i] for p in pairs]))[:, None] for i in (0, 1))
        with torch.no_grad():
            return _api._score(a, b, diagnostics=True)[1]

    def nsim(a, b, path):
        p, n = torch.from_numpy(path.copy())[None], torch.tensor([len(path)])
        return (1 - _nsim.nsim(torch.from_numpy(a)[None], torch.from_numpy(b)[None], p, n)).item()

    torch.set_num_threads(1)
    for case in (WITNESS, *OTHERS):
        a, b, kinds, _ = make(case)
        t = port([(a, b)])
        value = t.distances.item()
        mine_path = t.paths[0, : int(t.lengths)].numpy()
        print(f"HUNT case {case} kinds {kinds} port={value!r} path {len(mine_path)}"
              f" peaks {np.abs(a).max()},{np.abs(b).max()} nonzero {np.count_nonzero(a)},{np.count_nonzero(b)}", flush=True)
        for name in tools:
            score, out = run(name, "spec", [(a, b)])[0]
            path = load(out + ".path", (-1, 2), np.int64)
            drive = load(out + ".drive", (2, -1))
            energy = load(out + ".energy", (2, -1, 128))
            print(f"HUNT  {name}: score={score!r} port-google {units(value, score):.0f} x 2^-24"
                  f" | drive {apart(t.drive.numpy(), drive)} | energy {apart(t.energy.numpy(), energy)}"
                  f" | loudness {apart(t.reference[0].numpy(), load(out + '.a'))};"
                  f" {apart(t.estimate[0].numpy(), load(out + '.b'))}"
                  f" | path {'same' if np.array_equal(path, mine_path) else 'DIFFERS'} {len(path)}", flush=True)
            if name != "sse2":
                continue
            # Each port stage on Google's own operands.
            ga, gb, sa, sb = (load(out + s).copy() for s in (".a", ".b", ".sa", ".sb"))
            with torch.no_grad():
                fe = _filterbank.frame_energy(torch.from_numpy(drive.copy())).numpy()
                loud = _perceptual.perceptual(torch.from_numpy(energy.copy()), len(a)).numpy()
                pa, pb = _perceptual.scale_pair(torch.from_numpy(ga)[None], torch.from_numpy(gb)[None])
                paths, lengths = _alignment.align(torch.from_numpy(sa)[None], torch.from_numpy(sb)[None])
            aligned = paths[0, : int(lengths)].numpy()
            print(f"HUNT  port on google operands: filterbank {apart(fe, energy)}"
                  f" | loudness {apart(loud[0], ga)}; {apart(loud[1], gb)}"
                  f" | scaling {apart(pa[0].numpy(), sa)}; {apart(pb[0].numpy(), sb)}"
                  f" | alignment {'same' if np.array_equal(aligned, path) else 'DIFFERS'}"
                  f" | similarity {units(nsim(sa, sb, path), score):.0f} x 2^-24", flush=True)
            mine_a, mine_b = t.scaled_reference[0].numpy(), t.scaled_estimate[0].numpy()
            tail, tail_out = run(name, "tail", [(mine_a, mine_b)])[0]
            print(f"HUNT  google on port operands: {units(value, tail):.0f} x 2^-24, path"
                  f" {'same' if np.array_equal(load(tail_out + '.path', (-1, 2), np.int64), mine_path) else 'DIFFERS'}",
                  flush=True)
            print(f"HUNT  split: port values+google path {nsim(mine_a, mine_b, path)!r},"
                  f" google values+port path {nsim(sa, sb, mine_path)!r}", flush=True)

    # Perturbation fragility of the witness: every sample moves by -1, 0 or +1 float32 step.
    a, b, _, _ = make(WITNESS)
    rng = np.random.default_rng(1)

    def nudge(x):
        step = rng.integers(-1, 2, len(x))
        toward = np.where(step > 0, np.float32(np.inf), np.float32(-np.inf))
        return f32(np.clip(np.where(step == 0, x, np.nextafter(x, toward)), -1, 1))

    for label, which in (("both", (True, True)), ("reference", (True, False)), ("estimate", (False, True))):
        pairs = [(nudge(a) if which[0] else a, nudge(b) if which[1] else b) for _ in range(32)]
        t = port(pairs)
        mine = t.distances[:, 0].numpy().astype(np.float64)
        mine_paths = [t.paths[i, : int(t.lengths[i])].numpy().tobytes() for i in range(32)]
        for name in ("sse2", "avx2", "sse2+fir+fma+trig"):
            results = run(name, "spec", pairs)
            theirs = np.array([s for s, _ in results])
            paths = [load(out + ".path", (-1, 2), np.int64).tobytes() for _, out in results]
            print(f"HUNT nudge {label} vs {name}: port {mine.min():.8f}..{mine.max():.8f} mean {mine.mean():.8f}"
                  f" ({len(set(mine_paths))} paths) | google {theirs.min():.8f}..{theirs.max():.8f}"
                  f" mean {theirs.mean():.8f} ({len(set(paths))} paths) | pairs over 1e-6:"
                  f" {int((np.abs(mine - theirs) > 1e-6).sum())}/32, same path {sum(x == y for x, y in zip(mine_paths, paths))}/32",
                  flush=True)
    print("HUNT targets", targets, flush=True)
