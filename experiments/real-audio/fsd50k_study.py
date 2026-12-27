"""Run and judge the real-audio gradient protocol on the FSD50K excerpts from fsd50k.py.

    fsd50k_study.py check             planted checks of the decision rules and the search for a learning rate
    fsd50k_study.py controls DEVICE   planted checks of the descent on synthetic audio

fsd50k_modal.py calls shard(), next_rates() and report() on its workers.
"""

import contextlib
import io
import json
import math
import random
import sys
import time
from pathlib import Path

import descend
import numpy as np
import torch
from descend import ARMS, SCORERS, STEPS, damage, outcome, synthetic
from stage import CONTEXT
from study import BAND, SNR, by_family, choose, difference, interval, show

# The control arm descends the squared waveform error itself, forward and with its gradient reversed.
CONTROL, REVERSED = "waveform", "waveform reversed"
TUNED = (*ARMS, CONTROL)
RATES = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
# We try these one at a time, for an arm whose best rate is the last one we tried.
LOWER, HIGHER = (3e-7, 1e-7), (3e-2, 1e-1)
# Zimtohrli differentiates at most 960,000 samples in a call: ten clips of two seconds.
CLIPS_PER_BATCH = 10
AID, RELEASED = "2f straight-through", "2f released"
COMPARISONS = ((AID, RELEASED), *((f"{s} + spectral", "spectral") for s in SCORERS))
# Bonferroni: four comparisons could each change what we offer.
LEVEL = 1 - 0.05 / len(COMPARISONS)
WORTH = 0.3  # dB, the smallest effect worth acting on, for both measures
PARTS = {"all damage": None, "codecs": "real"}


def items(index, tuning):
    """List every (clip, damage) pair of one side of the split."""
    return [(c, d) for c in index if c["tuning"] == tuning for d in (*c["processed"], *descend.SYNTHETIC)]


def load(folder, pairs, device):
    """Return start, target and context, each [pairs, samples] in float64."""
    batch = []
    for clip, kind in pairs:
        with np.load(Path(folder) / f"{clip['clip']}.npz") as parts:
            target, context = (torch.from_numpy(parts[k]).double() for k in ("target", "context"))
            if kind in clip["processed"]:
                start = torch.from_numpy(parts[kind]).double()
            else:
                start = damage(target, int(clip["digest"][16:28], 16))[kind]
        batch.append((start.clamp(-1, 1), target, context))
    return [torch.stack(v).to(device) for v in zip(*batch, strict=True)]


def shard(folder, kind, arm, rate, pairs, steps=STEPS, device="cuda"):
    """Descend from every pair and return one row for each."""
    rows = []
    for k in range(0, len(pairs), CLIPS_PER_BATCH):
        some = pairs[k : k + CLIPS_PER_BATCH]
        start, target, context = load(folder, some, device)
        if arm == CONTROL:
            # An untouched reference must have no error at all.
            for y in target.cpu():
                if descend.snr(y, y) != math.inf or descend.band_error(y, y) != 0:
                    raise RuntimeError("the reference has an error")
        sign = -1.0 if arm == REVERSED else 1.0
        x, faults = descend.descend(CONTROL if arm == REVERSED else arm, start, target, context, rate, steps, sign)
        moves = outcome(x, start, target, context)
        for (clip, name), fault, move, a, y in zip(some, faults, moves, start.cpu(), target.cpu(), strict=True):
            rows.append({"kind": kind, "clip": clip["clip"], "original": clip["digest"], "family": clip["digest"], "arm": arm,
                         "rate": rate, "damage": name, "starting snr dB": descend.snr(a, y)} | fault | move)
    return rows


def next_rates(rows):
    """Choose each arm's rate by mean SNR gain, and list the rates still to try because a choice is at the edge."""
    chosen, more, stuck = {}, {}, {}
    for arm in TUNED:
        mine = [r for r in rows if r["arm"] == arm]
        tried = sorted({r["rate"] for r in mine})
        ((best,),) = choose(mine, (arm,), tried).values()
        chosen[arm] = best
        for edge, rest, name in ((tried[0], LOWER, "lowest"), (tried[-1], HIGHER, "highest")):
            if best == edge:
                left = [r for r in rest if r not in tried]
                if left:
                    more[arm] = left[0]
                else:
                    stuck[arm] = name
    return chosen, more, stuck


def require_apart(tuning, held_out):
    """No clip may both choose a rate and be judged."""
    if {r["original"] for r in tuning} & {r["original"] for r in held_out}:
        raise RuntimeError("a tuning clip was held out")


def held_out_arms(chosen):
    """Every arm at its own rate, the reversed control, and both 2f gradients at each other's rate."""
    runs = [*chosen.items(), (REVERSED, chosen[CONTROL]), (AID, chosen[RELEASED]), (RELEASED, chosen[AID])]
    return list(dict.fromkeys(runs))


def raises_snr(rows, arm):
    """Does the arm raise SNR by itself, on all damage and on codecs?"""
    own = {name: interval(list(by_family([r for r in rows if r["arm"] == arm], SNR, part).values()), LEVEL) for name, part in PARTS.items()}
    print(f"{arm} on its own: " + ", ".join(f"{name} SNR {show(v)} dB" for name, v in own.items()), flush=True)
    return all(low > 0 for _, low, _ in own.values())


def judge(rows, stuck):
    """Apply the rules to held-out rows in which each arm has one rate. Return a verdict for each comparison."""
    verdicts = {}
    for arm, base in COMPARISONS:
        found = {name: [difference(rows, arm, base, value, part, LEVEL) for value in (SNR, BAND)] for name, part in PARTS.items()}
        for name, (gain, error) in found.items():
            print(f"{arm} minus {base}, {name}: SNR {show(gain)} dB, band error {show(error)} dB, {LEVEL:.2%} intervals", flush=True)
        # Doing less harm than the other arm is not enough. The arm must also raise SNR itself.
        passed = raises_snr(rows, arm) and all(gain[1] > 0 and gain[0] >= WORTH for gain, _ in found.values())
        if arm == AID:
            passed &= all(error[1] <= 0 for _, error in found.values())
        else:
            passed &= all(error[2] < 0 and error[0] <= -WORTH for _, error in found.values())
            # Without the training aid itself, there is no combination of it to offer.
            passed &= AID not in arm or verdicts[AID] == "passed"
        capped = [a for a in (arm, base) if stuck.get(a) == "highest"]
        if capped:
            verdict = f"not shown, because {' and '.join(capped)} chose the highest rate"
        elif passed:
            verdict = "passed"
        elif all(gain[2] < WORTH for gain, _ in found.values()):
            verdict = "ruled out"
        else:
            verdict = "not shown"
        verdicts[arm] = verdict
        print(f"verdict: {arm} against {base}: {verdict}", flush=True)
    helps = raises_snr(rows, "spectral") and stuck.get("spectral") != "highest"
    print(f"we may recommend the spectral loss alone: {'yes' if helps else 'no'}", flush=True)
    return verdicts


def controls_hold(rows):
    """Descending the waveform error must raise SNR, and its reversed gradient must lower it."""
    ok = True
    for name, part in PARTS.items():
        up, down = (interval(list(by_family([r for r in rows if r["arm"] == arm], SNR, part).values()), LEVEL) for arm in (CONTROL, REVERSED))
        print(f"control, {name}: waveform {show(up)} dB, reversed {show(down)} dB", flush=True)
        ok &= up[1] > 0 > down[2]
    return ok


def report(rows, chosen, stuck):
    """Print every planned table. The verdicts count only if the controls hold."""
    pick = chosen | {REVERSED: chosen[CONTROL]}
    main = [r for r in rows if r["rate"] == pick[r["arm"]]]
    for arm in (*TUNED, REVERSED):
        mine = [r for r in main if r["arm"] == arm]
        better = {"2f": lambda r: r["2f change"] > 0, "zi": lambda r: r["zimtohrli change"] < 0}.get(arm[:2])
        gains = list(by_family(mine, SNR).values())
        print("arm", json.dumps({
            "arm": arm, "rate": pick[arm], "edge": stuck.get(arm), "runs": len(mine), "clips": len(gains),
            **{f"{value}, {part or 'all'}": show(interval(list(by_family(mine, value, part).values())))
               for value in (SNR, BAND, "2f change", "zimtohrli change") for part in (None, "real", "synthetic")},
            **{f"{SNR}, {kind}": show(interval([r[SNR] for r in mine if r["damage"] == kind])) for kind in dict.fromkeys(r["damage"] for r in mine)},
            "median SNR gain dB": float(np.median(gains)), "share of clips that gained SNR": float(np.mean(np.array(gains) > 0)),
            "score up while SNR down, runs": float(np.mean([better(r) and r[SNR] < 0 for r in mine])) if better else None,
            "own loss down while error up, steps": sum(r["wrong steps"] for r in mine) / max(1, sum(r["steps compared"] for r in mine)),
            "runs with a zero gradient": float(np.mean([r["zero"] > 0 for r in mine])),
            "runs with a nonfinite score or gradient": float(np.mean([r["nonfinite"] for r in mine])),
            "runs with an unscored change": float(np.mean([math.isnan(r["2f change"]) or math.isnan(r["zimtohrli change"]) for r in mine])),
            "path changes per run": float(np.mean([r["path changes"] for r in mine])) if "zimtohrli" in arm else None,
        }), flush=True)
    # Descriptive: does the aid still win when both 2f gradients take steps of one size?
    for rate in dict.fromkeys((chosen[RELEASED], chosen[AID])):
        same = [r for r in rows if r["rate"] == rate and r["arm"] in (AID, RELEASED)]
        for name, part in PARTS.items():
            print(f"{AID} minus {RELEASED}, both at {rate:g}, {name}: SNR {show(difference(same, AID, RELEASED, SNR, part))} dB, "
                  f"band error {show(difference(same, AID, RELEASED, BAND, part))} dB", flush=True)
    ok = controls_hold(main)
    verdicts = judge(main, stuck)
    if not ok:
        verdicts = dict.fromkeys(verdicts, "void, because a control failed")
    print("verdicts", json.dumps(verdicts), flush=True)
    return verdicts


def check():
    """Require each verdict to follow a planted effect."""
    kinds = ("MP3", "AAC", "Opus", *descend.SYNTHETIC)
    quiet = contextlib.redirect_stdout(io.StringIO())

    def planted(effects, clips=60, codec=None, swing=0.0):
        draw, rows = random.Random(1), []
        for clip in range(clips):
            for kind in kinds:
                for arm in (*TUNED, REVERSED):
                    gain, error = effects.get(arm, (0, 0))
                    if codec is not None and arm in codec and kind in kinds[:3]:
                        gain, error = codec[arm]
                    gain += {CONTROL: 3, REVERSED: -3}.get(arm, 0) if arm not in effects else 0
                    if arm == AID:
                        gain += swing * (-1) ** clip
                    rows.append({"original": str(clip), "family": str(clip), "arm": arm, "rate": 1e-4, "damage": kind, "zero": 0,
                                 "nonfinite": 0, "wrong steps": 1, "steps compared": 49, "path changes": 0, "2f change": 1.0,
                                 "zimtohrli change": -0.1, SNR: gain + draw.gauss(0, 0.3), BAND: error + draw.gauss(0, 0.3)})
        return rows

    chosen = dict.fromkeys(TUNED, 1e-4)
    mix, aided = "zimtohrli + spectral", f"{AID} + spectral"
    for effects, codec, stuck, expected in (
        ({}, None, {}, {}),
        ({AID: (1, 0)}, None, {}, {AID: "passed"}),
        ({AID: (0.2, 0)}, None, {}, {}),  # real, but smaller than we would act on
        ({AID: (1, 1)}, None, {}, {AID: "not shown"}),
        ({AID: (1, 0)}, {AID: (0, 0)}, {}, {AID: "not shown"}),  # synthetic damage alone is not enough
        ({AID: (0, 0)}, {AID: (0.4, 0)}, {}, {AID: "not shown"}),  # a gain on codecs alone stays an open question
        # The combination harms codec audio, only less than the spectral loss does.
        ({"spectral": (1, 0), mix: (2, -1)}, {"spectral": (-1.5, 0), mix: (-0.9, -1)}, {},
         {arm: "not shown" for arm, base in COMPARISONS if base == "spectral"}),
        ({RELEASED: (-3, 0), AID: (-1, 0)}, None, {}, {AID: "not shown"}),
        ({mix: (1, -1)}, None, {}, {mix: "passed"}),
        ({mix: (1, -0.2)}, None, {}, {mix: "not shown"}),
        ({mix: (0, -1)}, None, {}, {}),
        ({aided: (1, -1)}, None, {}, {aided: "not shown"}),
        ({AID: (1, 0), aided: (1, -1)}, None, {}, {AID: "passed", aided: "passed"}),
        ({mix: (1, -1)}, None, {mix: "highest"}, {mix: f"not shown, because {mix} chose the highest rate"}),
        ({mix: (1, -1)}, None, {mix: "lowest"}, {mix: "passed"}),
    ):
        with quiet:
            got = report(planted(effects, codec=codec), chosen, stuck)
        assert got == {arm: expected.get(arm, "ruled out") for arm, _ in COMPARISONS}, (effects, codec, stuck, got)
    for broken in ({CONTROL: (0, 0)}, {REVERSED: (1, 0)}):
        with quiet:
            got = report(planted({AID: (1, 0), **broken}), chosen, {})
        assert set(got.values()) == {"void, because a control failed"}, got

    # A gain that clears zero at 95% but not at 98.75% must not pass.
    rows = planted({AID: (0.4, 0)}, swing=1.4)
    assert difference(rows, AID, RELEASED, SNR)[1] > 0
    with quiet:
        assert report(rows, chosen, {})[AID] == "not shown"

    # We may recommend the spectral loss only if it helps on codecs too.
    for codec, answer in ((None, "yes"), ({"spectral": (-1, 0)}, "no")):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            judge(planted({"spectral": (1, 0)}, codec=codec), {})
        assert f"spectral loss alone: {answer}" in said.getvalue()

    # Each clip belongs to one side, with every kind of damage.
    index = [{"clip": str(k), "digest": str(k), "tuning": k < 2, "processed": ["MP3"]} for k in range(5)]
    sides = [items(index, side) for side in (True, False)]
    assert [sorted({c["clip"] for c, _ in side}) for side in sides] == [["0", "1"], ["2", "3", "4"]]
    assert [len(side) for side in sides] == [8, 12]
    require_apart([{"original": "a"}], [{"original": "b"}])
    try:
        require_apart([{"original": "a"}], [{"original": "a"}])
    except RuntimeError:
        pass
    else:
        raise AssertionError("accepted a tuning clip as held out")

    # The search must stop inside the range, extend past an edge, and give up at the end of the list.
    def tuned(peak, rates):
        rows = [{"original": "a", "family": "a", "damage": k, "arm": arm, "rate": r, SNR: -abs(math.log10(r / peak))}
                for k in kinds for arm in TUNED for r in rates]
        return next_rates(rows)
    assert tuned(1e-4, RATES) == (dict.fromkeys(TUNED, 1e-4), {}, {})
    assert tuned(1.0, RATES)[1:] == (dict.fromkeys(TUNED, 3e-2), {})
    assert tuned(1.0, (*RATES, *HIGHER))[1:] == ({}, dict.fromkeys(TUNED, "highest"))
    assert tuned(1e-9, RATES)[1:] == (dict.fromkeys(TUNED, 3e-7), {})
    assert tuned(1e-9, (*RATES, *LOWER))[1:] == ({}, dict.fromkeys(TUNED, "lowest"))
    runs = held_out_arms(chosen | {AID: 3e-4})
    assert len(runs) == len(TUNED) + 3 and {(AID, 1e-4), (RELEASED, 3e-4), (REVERSED, 1e-4)} <= set(runs)
    assert len(held_out_arms(chosen)) == len(TUNED) + 1
    print("rules follow planted effects", flush=True)


def controls(device):
    """Check the descent on synthetic audio, on the device and at the batch size of the study."""
    from torch2fmodel import two_f_model_details
    from torch2fmodel.experimental import two_f_model_details_straight_through

    size = 96000 if device == "cuda" else 24000
    y = torch.stack([synthetic(k, size) for k in range(CLIPS_PER_BATCH if device == "cuda" else 3)]).to(device)
    context = torch.stack([synthetic(50 + k, CONTEXT) for k in range(len(y))]).to(device)
    x = torch.stack([damage(v.cpu(), k)[descend.SYNTHETIC[k % 3]] for k, v in enumerate(y)]).to(device)

    def slope(loss):
        v = x.clone().requires_grad_()
        return torch.autograd.grad(loss(v).sum(), v)[0]

    # Both 2f arms must follow the gradients that torch2fmodel ships, and the two must differ.
    ours = {arm: slope(lambda v, a=arm: descend.scorer_loss(a, v, y, context)) for arm in (*SCORERS, "spectral")}
    for arm, shipped in ((RELEASED, two_f_model_details), (AID, two_f_model_details_straight_through)):
        public = slope(lambda v, f=shipped: -f(reference=torch.cat((context, y), -1), degraded=torch.cat((context, v), -1)).raw)
        assert torch.equal(ours[arm], public), f"{arm} differs from the shipped gradient"
    assert not torch.equal(ours[RELEASED], ours[AID])

    # Adam's first step follows the sign of the gradient. A combination must follow both of its parts, at equal norms.
    for arm in SCORERS:
        own, other = ours[arm], ours["spectral"]
        expected = own / own.norm(dim=-1, keepdim=True) + other / other.norm(dim=-1, keepdim=True)
        step = descend.descend(f"{arm} + spectral", x, y, context, 1e-4, 1)[0] - x
        agree, alone = ((step.sign() == -g.sign()).double().mean().item() for g in (expected, other))
        assert agree > 0.999 > alone, (arm, agree, alone)

    # Halving the error must raise SNR by 6 dB and lower the band error.
    for r in outcome((x + y) / 2, x, y, context):
        assert abs(r[SNR] - 20 * math.log10(2)) < 1e-6 and r[BAND] < 0, r

    # A clip must take the same path alone, in a batch and in a reversed batch.
    for arm in (*TUNED,):
        steps = 3 if device == "cpu" else 5
        together, faults = descend.descend(arm, x, y, context, 1e-4, steps)
        swapped, _ = descend.descend(arm, x.flip(0), y.flip(0), context.flip(0), 1e-4, steps)
        alone, fault = descend.descend(arm, x[1], y[1], context[1], 1e-4, steps)
        gaps = [(a - together[1]).norm().item() / (together[1] - x[1]).norm().item() for a in (alone, swapped.flip(0)[1])]
        assert max(gaps) < 0.02 and len(faults) == len(y) and fault["nonfinite"] == 0, (arm, gaps, fault)
        print(f"{arm}: alone and swapped differ from the batch by {gaps[0]:.1e} and {gaps[1]:.1e} of the movement", flush=True)

    # The waveform control must gain SNR on every clip, and its reversed gradient must lose it.
    for sign in (1.0, -1.0):
        moved, _ = descend.descend(CONTROL, x, y, context, 1e-4, 20, sign)
        gains = [r[SNR] * sign for r in outcome(moved, x, y, context)]
        assert min(gains) > 0, (sign, gains)
        print(f"waveform, sign {sign:+.0f}: SNR changes by {sign * min(gains):+.2f} dB or more", flush=True)

    # One rejected clip must not stop the others.
    original = descend.zimt

    def reject(a, b):
        if any(torch.equal(v, y[0]) for v in b):
            raise FloatingPointError("planted")
        return original(a, b)
    descend.zimt = reject
    try:
        kept, faults = descend.descend("zimtohrli", x[:2], y[:2], context[:2], 1e-4, 2)
        moves = outcome(kept, x[:2], y[:2], context[:2])
    finally:
        descend.zimt = original
    assert [f["nonfinite"] for f in faults] == [1, 0] and torch.equal(kept[0], x[0]) and not torch.equal(kept[1], x[1])
    assert math.isnan(moves[0]["zimtohrli change"]) and math.isfinite(moves[1]["zimtohrli change"])
    print(f"descent controls pass on {device}", flush=True)


def timing(folder, pairs, device="cuda"):
    """Seconds per run of each arm at the study's batch size, on synthetic clips."""
    pairs = pairs[: 2 * CLIPS_PER_BATCH]
    shard(folder, "timing", "2f released + spectral", 1e-4, pairs[:CLIPS_PER_BATCH], 2, device)
    shard(folder, "timing", "zimtohrli", 1e-4, pairs[:CLIPS_PER_BATCH], 2, device)
    out = {}
    for arm in TUNED:
        begin = time.perf_counter()
        shard(folder, "timing", arm, 1e-4, pairs, STEPS, device)
        out[arm] = (time.perf_counter() - begin) / len(pairs)
    return out


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["check"]:
            check()
        case ["controls", device]:
            controls(device)
        case _:
            sys.exit(__doc__)
