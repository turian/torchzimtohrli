"""Measure which alignment choices a small numerical difference could change.

We replay generated audio on CPU. Each comparison supplies two sets of scaled
features for the same waveforms. We bound how far their prefix costs can differ,
then compare that bound with the gap between the two cheapest successors. A gap of
at most twice the bound is inconclusive. It does not mean the path changed.
"""

import argparse
import json
import math

import torch

from torchzimtohrli import _filterbank
from torchzimtohrli._alignment import _DISCOUNT, _POWER, alignment_trace
from torchzimtohrli._nsim import nsim
from torchzimtohrli._perceptual import perceptual, scale_pair
from torchzimtohrli._resonator import drive

RATE = 48_000
SAME = "same features, cost rounding only"
SOURCES = ("music", "speech", "noise", "chord", "pulses", "clicks")
CHANGES = ("noise40", "noise15", "lowpass", "sixbit", "delay", "warp", "gain", "dropout", "clip")
# This relative allowance exceeds the binary64 error in a 128-term sum of squares
# and its power, on both sides, if each pow call errs by at most 4 ulp.
_LOCAL_ROUNDING = 1e-13
_ADD_ROUNDING = 6 * 2**-53


def cost_error(a, b, other_a, other_b, trace):
    """Bound |cost(a, b) - cost(other_a, other_b)| at every cell, in cost units.

    The local cost is D^q with D the Euclidean distance and q < 1. If each side
    moves by a known distance, D moves by at most their sum. We carry the local
    bounds through the recurrence, where a minimum cannot increase the error.
    """
    ea = (a.double() - other_a.double()).norm(dim=-1)
    eb = (b.double() - other_b.double()).norm(dim=-1)
    moved = ea[:, :, None] + eb[:, None, :]
    q = 2 * _POWER
    distance = trace.deltas.nan_to_num().pow(1 / q)
    # Changed operands also round differently in the binary32 subtraction.
    moved = torch.where(moved > 0, 1.001 * (moved + 2**-24 * (2 * distance + moved)), moved)
    f = distance.pow(q)
    upper = (distance + moved).pow(q)
    local = torch.maximum(f - (distance - moved).clamp_min(0).pow(q), upper - f)
    local = local + _LOCAL_ROUNDING * upper
    rows, cols = f.shape[1:]
    error = torch.zeros_like(f)
    for k in range(2, rows + cols - 1):
        r = torch.arange(max(1, k - cols + 1), min(rows, k))
        c = k - r
        step = local[:, r, c]
        error[:, r, c] = torch.maximum(
            error[:, r - 1, c - 1] + _DISCOUNT * step,
            torch.maximum(error[:, r - 1, c], error[:, r, c - 1]) + step,
        ) + _ADD_ROUNDING * trace.costs[:, r, c]
    return error


def successor_error(error, trace):
    """Take the largest bound among the three successors of each position."""
    lane = torch.arange(error.shape[0])[:, None]
    i, j = trace.paths.unbind(-1)
    down, right = (i + 1).clamp_max(error.shape[1] - 1), (j + 1).clamp_max(error.shape[2] - 1)
    return torch.stack(
        (error[lane, down, right], error[lane, down, j], error[lane, i, right])
    ).amax(0)


def guaranteed(margins, bound):
    """Return the sufficient condition. False is inconclusive, and so is a tie."""
    return margins > 2 * bound


def route(costs, start=(0, 0)):
    """Walk one grid of Python floats with the scorer's order on ties."""
    i, j = start
    path = [(i, j)]
    while i + 1 < len(costs) and j + 1 < len(costs[0]):
        i, j = min(((i + 1, j + 1), (i + 1, j), (i, j + 1)), key=lambda p: costs[p[0]][p[1]])
        path.append((i, j))
    return path


def force_runner_up(costs, path, step):
    """Take the second-cheapest successor once, then follow the usual rule."""
    i, j = path[step]
    ranked = sorted(((i + 1, j + 1), (i + 1, j), (i, j + 1)), key=lambda p: costs[p[0]][p[1]])
    return path[: step + 1] + route(costs, ranked[1])


def score_routes(a, b, routes):
    """Score one pair of scaled features along each supplied route."""
    result = []
    for start in range(0, len(routes), 32):
        batch = routes[start : start + 32]
        paths = torch.zeros(len(batch), max(map(len, batch)), 2, dtype=torch.long)
        for lane, path in enumerate(batch):
            paths[lane, : len(path)] = torch.tensor(path)
        lengths = torch.tensor(list(map(len, batch)))
        shape = (len(batch), -1, -1)
        result += (1 - nsim(a.expand(shape), b.expand(shape), paths, lengths)).tolist()
    return result


def compare(a, b, other_a, other_b):
    """Compare two feature sets. Return per-lane records and the first trace."""
    one, two = alignment_trace(a, b), alignment_trace(other_a, other_b)
    error = cost_error(a, b, other_a, other_b, one)
    observed = (one.costs - two.costs).abs()
    if not (observed <= error).all():
        raise AssertionError("An observed cost difference exceeds its bound")
    bound = successor_error(error, one)
    records = []
    for lane, length in enumerate(one.lengths.tolist()):
        gap, allowed = one.margins[lane, : length - 1], bound[lane, : length - 1]
        certain = guaranteed(gap, allowed)
        paths = [t.paths[lane, : t.lengths[lane]].tolist() for t in (one, two)]
        first = next((k for k, pair in enumerate(zip(*paths)) if pair[0] != pair[1]), None)
        # Both walks share every position before this one, so step first - 1 chose differently.
        if first is not None and certain[first - 1]:
            raise AssertionError("A guaranteed choice changed")
        record = {
            "decisions": length - 1,
            "open": (~certain).nonzero().flatten().tolist(),
            # The Lean theorem uses one bound for the whole grid. Here we use the
            # largest difference actually observed between these two grids.
            "open_observed": int((~guaranteed(gap, observed[lane].max())).sum()),
            "bound": allowed.max().item() if length > 1 else 0.0,
            "observed": observed[lane].max().item(),
            "changed_at": first,
        }
        if first is not None:
            routes = [list(map(tuple, p)) for p in paths]
            same = score_routes(a[lane : lane + 1], b[lane : lane + 1], routes)
            record["score"], record["score_change"] = same[0], same[1] - same[0]
        records.append(record)
    return records, one


def make_source(kind, n, g):
    t = torch.arange(n, dtype=torch.float64) / RATE
    x = torch.zeros(n, dtype=torch.float64)

    def draw(low, high):
        return low + (high - low) * torch.rand((), generator=g, dtype=torch.float64).item()

    if kind in ("music", "chord"):
        length = n if kind == "chord" else RATE // 4
        for start in range(0, n, length):
            u = t[: min(length, n - start)]
            for _ in range(3):
                f = 110 * 2 ** (round(draw(0, 36)) / 12)
                for h in range(1, 7):
                    decay = torch.exp(-u * (0 if kind == "chord" else 3 * h))
                    x[start : start + len(u)] += decay * torch.sin(
                        math.tau * f * h * u + draw(0, math.tau)
                    ) / h
    elif kind == "speech":
        # Voiced segments with three moving formants, noise bursts and pauses.
        size = RATE // 10
        for index, start in enumerate(range(0, n, size)):
            u = t[: min(size, n - start)]
            if index % 5 == 4:
                continue
            fade = torch.sin(math.pi * (u + 1 / RATE) / (size / RATE))
            if index % 5 == 3:
                x[start : start + len(u)] = fade * torch.randn(len(u), generator=g).double() / 4
                continue
            f0, formants = draw(90, 220), (draw(300, 800), draw(900, 2300), draw(2400, 3400))
            for h in range(1, int(4000 / f0)):
                weight = sum(math.exp(-(((h * f0 - f) / 150) ** 2)) for f in formants)
                x[start : start + len(u)] += weight * fade * torch.sin(math.tau * f0 * h * u)
    elif kind == "noise":
        x = torch.randn(n, generator=g).double() * (1 + 0.8 * torch.sin(math.tau * draw(2, 6) * t))
    elif kind == "pulses":
        x[:: round(draw(400, 900))] = 1
    elif kind == "clicks":
        for start in range(0, n, RATE // 5):
            u = t[: min(RATE // 20, n - start)]
            x[start : start + len(u)] = torch.exp(-u * 150) * torch.sin(
                math.tau * draw(1000, 5000) * u
            )
    return (0.5 * x / x.abs().max()).float()


def make_change(x, kind, g):
    n = len(x)
    if kind.startswith("noise"):
        noise = torch.randn(n, generator=g)
        y = x + noise * x.square().mean().sqrt() * 10 ** (-int(kind[5:]) / 20)
    elif kind == "lowpass":
        spectrum = torch.fft.rfft(x.double())
        spectrum[int(4000 * n / RATE) :] = 0
        y = torch.fft.irfft(spectrum, n)
    elif kind == "sixbit":
        y = (x * 32).round() / 32
    elif kind == "delay":
        y = torch.nn.functional.pad(x[:-240], (240, 0))
    elif kind == "warp":
        at = torch.arange(n, dtype=torch.float64) * 0.995
        low = at.long()
        y = x[low] + (at - low) * (x[low + 1] - x[low])
    elif kind == "gain":
        y = x / 2
    elif kind == "dropout":
        y = x.clone()
        for start in range(n // 8, n, n // 4):
            y[start : start + 960] = 0
    else:
        y = x.clamp(-0.2, 0.2)
    return y.clamp(-1, 1).float()


def corpus(samples, seeds):
    names, a, b = [], [], []
    for seed in range(seeds):
        for s, source in enumerate(SOURCES):
            for c, change in enumerate(CHANGES):
                g = torch.Generator().manual_seed(1000 * seed + s)
                x = make_source(source, samples, g)
                names.append((source, change, seed))
                a.append(x)
                b.append(make_change(x, change, g.manual_seed(10_000 + 1000 * seed + 10 * s + c)))
    return names, torch.stack(a), torch.stack(b)


def features(a, b, coeff=None):
    """Run the scorer's stages, optionally with substituted coefficients."""
    original = _filterbank._coefficients
    try:
        if coeff is not None:
            _filterbank._coefficients = lambda device: coeff
        energy = _filterbank.frame_energy(drive(torch.cat((a, b))))
    finally:
        _filterbank._coefficients = original
    return scale_pair(*perceptual(energy, a.shape[1]).chunk(2))


def quantiles(values):
    if not values:
        return None
    x = torch.tensor(values, dtype=torch.float64)
    return {
        "n": len(values),
        **{f"p{int(100 * q)}": x.quantile(q).item() for q in (0.5, 0.9, 0.99)},
        "max": x.max().item(),
    }


def summarize(names, records):
    groups = {}
    for name, r in zip(names, records, strict=True):
        if r["open"]:
            for key in name[:2]:
                groups[key] = groups.get(key, 0) + 1
    changed = [r for r in records if r["changed_at"] is not None]
    return {
        "pairs": len(records),
        "decisions": sum(r["decisions"] for r in records),
        "inconclusive_decisions": sum(len(r["open"]) for r in records),
        "inconclusive_pairs": sum(bool(r["open"]) for r in records),
        "inconclusive_pairs_from_observed_maximum": sum(bool(r["open_observed"]) for r in records),
        "inconclusive_pairs_by_group": groups,
        "largest_bound": max(r["bound"] for r in records),
        "largest_observed_cost_difference": max(r["observed"] for r in records),
        "changed_paths": len(changed),
        "score_change": quantiles([abs(r["score_change"]) for r in changed]),
        "relative_score_change": quantiles(
            [abs(r["score_change"]) / r["score"] for r in changed if r["score"] > 0]
        ),
    }


def near_flips(a, b, trace, records, count):
    """Force the runner-up at each lane's smallest gaps and inconclusive choices.

    Each row holds the original score, the changed score and two labels.
    """
    rows = []
    for lane, length in enumerate(trace.lengths.tolist()):
        costs = trace.costs[lane].tolist()
        path = list(map(tuple, trace.paths[lane, :length].tolist()))
        closest = trace.margins[lane, : length - 1].argsort()[:count].tolist()
        steps = sorted({*closest, *records[lane]["open"]})
        routes = [path] + [force_runner_up(costs, path, k) for k in steps]
        base, *scores = score_routes(a[lane : lane + 1], b[lane : lane + 1], routes)
        rows += [
            (base, score, k in closest, k in records[lane]["open"])
            for k, score in zip(steps, scores, strict=True)
        ]
    return rows


def flip_summary(rows):
    if not rows:
        return None
    largest = max(rows, key=lambda r: abs(r[1] - r[0]))
    return {
        "score_change": quantiles([abs(r[1] - r[0]) for r in rows]),
        "relative_score_change": quantiles([abs(r[1] - r[0]) / r[0] for r in rows if r[0] > 0]),
        "largest_change_from_to": largest[:2],
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=2 * RATE)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    names, x, y = corpus(args.samples, args.seeds)
    a, b = features(x, y)
    coeff = _filterbank._coefficients(x.device)
    hz = torch.tensor(_filterbank.FREQUENCIES_HZ, dtype=torch.float32)[1:-1]
    angle = hz * (math.tau / 48000)
    single = coeff._replace(cosine=angle.cos(), negative_sine=-angle.sin())
    words = [int((getattr(single, k) != getattr(coeff, k)).sum()) for k in ("cosine", "negative_sine")]
    cosine = coeff.cosine.clone()
    cosine[21] = torch.nextafter(cosine[21], cosine.new_tensor(2.0))

    g = torch.Generator().manual_seed(7)

    def jitter(v, scale):
        return (v.double() * (1 + scale * (2 * torch.rand(v.shape, generator=g).double() - 1))).float()

    variants = {
        SAME: (a, b),
        "one cosine moved one step": features(x, y, coeff._replace(cosine=cosine)),
        "binary32 sine and cosine": features(x, y, single),
        **{f"features jittered by 2^-{k}": (jitter(a, 2.0**-k), jitter(b, 2.0**-k))
           for k in (23, 16, 12, 8)},
    }
    report = {
        "torch": torch.__version__, "samples": args.samples, "frames": a.shape[1],
        "changed_binary32_words": words, "comparisons": {},
    }
    gaps, base_scores = [], []
    for label, other in variants.items():
        records, rows = [], []
        # Limit the full diagnostic grids held in memory.
        for start in range(0, len(names), 18):
            part = slice(start, start + 18)
            group, trace = compare(a[part], b[part], other[0][part], other[1][part])
            records += group
            if label in (SAME, "binary32 sine and cosine"):
                rows += near_flips(a[part], b[part], trace, group, 5)
            if label == SAME:
                gaps += [trace.margins[k, : n - 1] for k, n in enumerate(trace.lengths.tolist())]
                base_scores += (1 - nsim(a[part], b[part], trace.paths, trace.lengths)).tolist()
        report["comparisons"][label] = summarize(names, records)
        if rows:
            report["comparisons"][label]["forced"] = {
                "closest": flip_summary([r for r in rows if r[2]]),
                "inconclusive": flip_summary([r for r in rows if r[3]]),
            }
    flat = torch.cat(gaps)
    report["scores"] = quantiles(base_scores)
    report["exact_ties"] = int((flat == 0).sum())
    report["pairs_with_exact_ties"] = sum(bool((v == 0).any()) for v in gaps)
    report["gap_quantiles"] = {
        str(q): flat.quantile(q).item() for q in (0.001, 0.01, 0.1, 0.5)
    }
    report["smallest_gap_per_pair"] = {
        str(q): torch.stack([v.min() for v in gaps]).quantile(q).item() for q in (0.0, 0.1, 0.5)
    }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
